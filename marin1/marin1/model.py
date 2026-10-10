from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig
from .attention import VarlenLayout, varlen_layout, flash_attention


@dataclasses.dataclass
class CausalLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float, *, affine: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size)) if affine else None

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        normalized = value * torch.rsqrt(value.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normalized = normalized.to(value.dtype)
        return normalized if self.weight is None else normalized * self.weight.to(normalized.dtype)


class StateRMSNorm(nn.Module):
    """Non-affine RMSNorm over the complete (KV heads, head dim) state."""

    def __init__(self, eps: float) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(value.float().pow(2).mean(dim=(-2, -1), keepdim=True) + self.eps)
        return (value * scale).to(value.dtype)


def rotate_half(value: torch.Tensor) -> torch.Tensor:
    left, right = value.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        inverse = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inverse_frequency", inverse, persistent=False)
        self.float32_rotation = True

    def forward(self, query: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(query.shape[-2], device=query.device, dtype=torch.float32)
        frequencies = torch.outer(positions, self.inverse_frequency.float())
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        dtype = query.dtype
        if self.float32_rotation:
            query, key = query.float(), key.float()
        cosine = embedding.cos().to(query.dtype)[None, None, :, :]
        sine = embedding.sin().to(query.dtype)[None, None, :, :]
        return (query * cosine + rotate_half(query) * sine).to(dtype), (key * cosine + rotate_half(key) * sine).to(dtype)


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, *, vertikv: bool) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.hidden_size // config.num_heads
        kv_size = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, config.rope_theta)
        self.attention_backend = config.attention_backend
        self.vertikv = vertikv
        self.vertikv_config = config
        if vertikv:
            self.k_write_gate_proj = nn.Linear(config.hidden_size, config.num_kv_heads, bias=True)
            self.v_write_gate_proj = nn.Linear(config.hidden_size, config.num_kv_heads, bias=True)
            self.k_read_gate_proj = nn.Linear(config.hidden_size, config.num_kv_heads, bias=True)
            self.v_read_gate_proj = nn.Linear(config.hidden_size, config.num_kv_heads, bias=True)
            self.k_retention_logit = nn.Parameter(torch.zeros(()))
            self.v_retention_logit = nn.Parameter(torch.zeros(()))
            self.k_state_norm = StateRMSNorm(config.rms_norm_epsilon)
            self.v_state_norm = StateRMSNorm(config.rms_norm_epsilon)

    def reset_vertikv_parameters(self) -> None:
        if not self.vertikv:
            return
        config = self.vertikv_config
        std = config.vertikv_gate_init_std
        projections = (
            self.k_write_gate_proj,
            self.v_write_gate_proj,
            self.k_read_gate_proj,
            self.v_read_gate_proj,
        )
        for projection in projections:
            if std == 0:
                nn.init.zeros_(projection.weight)
            else:
                nn.init.trunc_normal_(projection.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
        nn.init.constant_(self.k_write_gate_proj.bias, config.vertikv_write_bias)
        nn.init.constant_(self.v_write_gate_proj.bias, config.vertikv_write_bias)
        nn.init.constant_(self.k_read_gate_proj.bias, config.vertikv_read_bias)
        nn.init.constant_(self.v_read_gate_proj.bias, config.vertikv_read_bias)
        nn.init.constant_(self.k_retention_logit, config.vertikv_retention_logit)
        nn.init.constant_(self.v_retention_logit, config.vertikv_retention_logit)

    def _project_vertikv(
        self,
        hidden: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_state: torch.Tensor,
        value_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Keep the depth recurrence in FP32; cast fused K/V back for BF16 SDPA.
        key_dtype, value_dtype = key.dtype, value.dtype
        fp32 = self.vertikv_config.vertikv_state_precision == "fp32"
        if fp32:
            key_state, value_state = key_state.float(), value_state.float()
        def gate(projection):
            logits = projection(hidden)
            return torch.sigmoid(logits.float() if fp32 else logits).unsqueeze(-1)
        k_write, v_write = gate(self.k_write_gate_proj), gate(self.v_write_gate_proj)
        k_read, v_read = gate(self.k_read_gate_proj), gate(self.v_read_gate_proj)
        k_alpha = torch.sigmoid(self.k_retention_logit.float() if fp32 else self.k_retention_logit)
        v_alpha = torch.sigmoid(self.v_retention_logit.float() if fp32 else self.v_retention_logit)
        key_state = (1.0 - k_alpha * k_write) * key_state + k_write * key
        value_state = (1.0 - v_alpha * v_write) * value_state + v_write * value
        key = (1.0 - k_read) * key + k_read * self.k_state_norm(key_state)
        value = (1.0 - v_read) * value + v_read * self.v_state_norm(value_state)
        return key.to(key_dtype), value.to(value_dtype), key_state, value_state

    def forward(
        self,
        hidden: torch.Tensor,
        key_state: torch.Tensor | None,
        value_state: torch.Tensor | None,
        attention_mask: torch.Tensor | VarlenLayout | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        batch, sequence, _ = hidden.shape
        query = self.q_proj(hidden).view(batch, sequence, self.num_heads, self.head_dim)
        key = self.k_proj(hidden).view(batch, sequence, self.num_kv_heads, self.head_dim)
        value = self.v_proj(hidden).view(batch, sequence, self.num_kv_heads, self.head_dim)
        if self.vertikv:
            if key_state is None or value_state is None:
                raise ValueError("VertiKV state is required")
            key, value, key_state, value_state = self._project_vertikv(
                hidden, key, value, key_state, value_state
            )
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        query, key = self.rope(query, key)
        if self.num_kv_heads != self.num_heads:
            repeats = self.num_heads // self.num_kv_heads
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)
        if self.attention_backend == "flash_varlen":
            if not isinstance(attention_mask, VarlenLayout):
                raise ValueError("FlashAttention requires a document layout")
            attended = flash_attention(query, key, value, attention_mask)
        else:
            attended = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, is_causal=attention_mask is None
            )
        attended = attended.transpose(1, 2).contiguous().view(batch, sequence, self.hidden_size)
        return self.o_proj(attended), key_state, value_state


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.input_norm = RMSNorm(config.hidden_size, config.rms_norm_epsilon)
        self.attention = Attention(config, vertikv=config.variant == "vertikv")
        self.post_attention_norm = RMSNorm(config.hidden_size, config.rms_norm_epsilon)
        self.mlp = MLP(config)

    def forward(
        self,
        hidden: torch.Tensor,
        key_state: torch.Tensor | None,
        value_state: torch.Tensor | None,
        attention_mask: torch.Tensor | VarlenLayout | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        attended, key_state, value_state = self.attention(
            self.input_norm(hidden), key_state, value_state, attention_mask
        )
        hidden = hidden + attended
        hidden = hidden + self.mlp(self.post_attention_norm(hidden))
        return hidden, key_state, value_state


class MarinCausalLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.aligned_compute = True
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(config) for _ in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_epsilon)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                std = 1.0 / math.sqrt(module.in_features)
                nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                std = 1.0 / module.embedding_dim
                nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
            elif isinstance(module, RMSNorm) and module.weight is not None:
                nn.init.ones_(module.weight)
        # Levanter reuses k_emb for untied embedding and output projection.
        # Preserve this initial correlation without tying the trainable weights.
        with torch.no_grad():
            self.lm_head.weight.copy_(self.embed_tokens.weight * math.sqrt(self.config.hidden_size))
        for layer in self.layers:
            layer.attention.reset_vertikv_parameters()

    def _checkpoint_layer(
        self,
        layer: DecoderLayer,
        hidden: torch.Tensor,
        key_state: torch.Tensor | None,
        value_state: torch.Tensor | None,
        attention_mask: torch.Tensor | VarlenLayout | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if self.config.variant == "baseline":
            hidden = checkpoint(
                lambda value: layer(value, None, None, attention_mask)[0], hidden, use_reentrant=False
            )
            return hidden, None, None
        if key_state is None or value_state is None:
            raise ValueError("VertiKV state is required")
        return checkpoint(
            lambda h, k, v: layer(h, k, v, attention_mask),
            hidden, key_state, value_state, use_reentrant=False,
        )

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None,
                *, segment_ids: torch.Tensor | None = None) -> CausalLMOutput:
        hidden = self.embed_tokens(input_ids)
        if self.aligned_compute and torch.is_autocast_enabled(hidden.device.type):
            hidden = hidden.to(torch.get_autocast_dtype(hidden.device.type))
        attention_mask = None
        if self.config.attention_backend == "flash_varlen":
            if segment_ids is None:
                segment_ids = torch.zeros_like(input_ids)
            attention_mask = varlen_layout(segment_ids)
        elif segment_ids is not None:
            length = input_ids.shape[1]
            causal = torch.ones((length, length), dtype=torch.bool, device=input_ids.device).tril()
            attention_mask = ((segment_ids[:, :, None] == segment_ids[:, None, :]) & causal).unsqueeze(1)
        key_state = None
        value_state = None
        if self.config.variant == "vertikv":
            state_shape = (
                input_ids.shape[0],
                input_ids.shape[1],
                self.config.num_kv_heads,
                self.config.hidden_size // self.config.num_heads,
            )
            state_dtype = torch.float32 if self.config.vertikv_state_precision == "fp32" else hidden.dtype
            key_state = hidden.new_zeros(state_shape, dtype=state_dtype)
            value_state = hidden.new_zeros(state_shape, dtype=state_dtype)
        for layer in self.layers:
            if self.training and self.config.activation_checkpointing:
                hidden, key_state, value_state = self._checkpoint_layer(
                    layer, hidden, key_state, value_state, attention_mask
                )
            else:
                hidden, key_state, value_state = layer(hidden, key_state, value_state, attention_mask)
        logits = self.lm_head(self.norm(hidden))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))
        return CausalLMOutput(logits=logits, loss=loss)


def vertikv_added_parameter_count(config: ModelConfig) -> int:
    return config.num_layers * (4 * config.num_kv_heads * (config.hidden_size + 1) + 2)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def core_parameter_count(config: ModelConfig) -> int:
    return config.num_layers * (
        config.hidden_size * config.intermediate_size * 3
        + config.hidden_size * config.hidden_size * 4
    )
