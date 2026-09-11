"""JAX/Haliax implementation of VertiKV for Marin's Llama baseline.

The implementation follows equations (1)--(6) in ``VertiKV.pdf``.  The user
refers to this model as method E/Ours; the final supplementary-code snapshot
calls the same paper model ``VertiKV`` (historical Gate-F/RWGate).

For each layer and each K/V stream, a token- and KV-head-dependent write gate
updates a fixed-width state carried through depth.  A separate read gate mixes
the current projection with a non-affine RMS-normalized view of the updated
state.  Fusion happens before RoPE and causal attention.  The raw, unnormalized
state continues to the next layer and is discarded after the forward pass.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Type, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrandom
from jaxtyping import PRNGKeyArray

import haliax as hax
import haliax.nn as hnn
from haliax import Axis, AxisSpec, NamedArray
from haliax.jax_utils import maybe_rng_split, named_call, shaped_rng_split
from haliax.nn.scan import BlockFoldable, ScanCheckpointPolicy, Stacked
from haliax.state_dict import (
    ModuleWithStateDictSerialization,
    from_state_dict as hax_from_state_dict,
    with_prefix,
)

from levanter.layers.attention import Attention, AttentionConfig, AttentionMask, dot_product_attention
from levanter.models.llama import LlamaConfig, LlamaEmbedding, LlamaMlp
from levanter.models.lm_model import LmConfig, LmHeadModel
from levanter.utils.activation import ActivationFunctionEnum


WRITE_GATE_INIT_BIAS = 0.0
READ_GATE_INIT_BIAS = -2.0
RETENTION_LOGIT_INIT = 0.0
BASELINE_VERTIKV_INIT_SEED = 0x564B56


def vertikv_added_parameter_count(config: LlamaConfig) -> int:
    """Return the exact paper Eq. (6) parameter increment."""

    return config.num_layers * (4 * config.num_kv_heads * (config.hidden_dim + 1) + 2)


def _sigmoid_named(x: NamedArray) -> NamedArray:
    return NamedArray(jax.nn.sigmoid(x.array), x.axes)


def _linear_with_bias(linear: hnn.Linear, value: float) -> hnn.Linear:
    if linear.bias is None:
        raise ValueError("VertiKV gates require biased linear projections")
    return dataclasses.replace(linear, bias=hax.full(linear.Out, value))


@LmConfig.register_subclass("vertikv_llama")
@dataclass(frozen=True)
class VertiKVLlamaConfig(LlamaConfig):
    """Llama configuration whose attention blocks carry VertiKV K/V memory."""

    gradient_checkpointing: bool | ScanCheckpointPolicy | str = True
    scan_layers: bool = True

    @property
    def model_type(self) -> Type["VertiKVLlamaLMHeadModel"]:
        return VertiKVLlamaLMHeadModel

    def total_trainable_params(self, vocab_size: int):
        return super().total_trainable_params(vocab_size) + vertikv_added_parameter_count(self)


class VertiKVAttention(eqx.Module):
    """Baseline Levanter attention plus paper-exact depth-wise K/V memory."""

    config: AttentionConfig = eqx.field(static=True)
    q_proj: hnn.Linear
    k_proj: hnn.Linear
    v_proj: hnn.Linear
    o_proj: hnn.Linear
    k_write_gate_proj: hnn.Linear
    v_write_gate_proj: hnn.Linear
    k_read_gate_proj: hnn.Linear
    v_read_gate_proj: hnn.Linear
    # Zero-axis NamedArrays prevent Levanter's generic microbatch mapper from
    # mistaking the layer-stacked logits for a batch-major raw JAX array.
    k_retention_logit: NamedArray
    v_retention_logit: NamedArray
    k_state_norm: hnn.RmsNorm
    v_state_norm: hnn.RmsNorm
    q_norm: Optional[hnn.LayerNormBase] = None
    k_norm: Optional[hnn.LayerNormBase] = None
    rot_embs: Optional[object] = eqx.field(default=None)

    @staticmethod
    def init(config: AttentionConfig, *, key) -> "VertiKVAttention":
        keys = jrandom.split(key, 8)
        q_proj = hnn.Linear.init(
            In=config.Embed,
            Out=(config.KVHeads, config.QHeadsPerGroup, config.HeadSize),
            key=keys[0],
            use_bias=config.use_bias,
            out_first=True,
        )
        k_proj = hnn.Linear.init(
            In=config.Embed,
            Out=(config.KVHeads, config.HeadSize),
            key=keys[1],
            use_bias=config.use_bias,
            out_first=True,
        )
        v_proj = hnn.Linear.init(
            In=config.Embed,
            Out=(config.KVHeads, config.HeadSize),
            key=keys[2],
            use_bias=config.use_bias,
            out_first=True,
        )
        o_proj = hnn.Linear.init(
            In=(config.Heads, config.HeadSize),
            Out=config.Embed,
            key=keys[3],
            use_bias=config.use_bias,
            out_first=True,
        )

        # Haliax Linear's baseline scale is also used by Marin's Q/K/V
        # projections.  This preserves the paper requirement that gate weights
        # start at the backbone projection scale instead of at zero.
        gate_projections = [
            hnn.Linear.init(
                In=config.Embed,
                Out=config.KVHeads,
                key=gate_key,
                use_bias=True,
                out_first=True,
            )
            for gate_key in keys[4:]
        ]
        k_write_gate_proj = _linear_with_bias(gate_projections[0], WRITE_GATE_INIT_BIAS)
        v_write_gate_proj = _linear_with_bias(gate_projections[1], WRITE_GATE_INIT_BIAS)
        k_read_gate_proj = _linear_with_bias(gate_projections[2], READ_GATE_INIT_BIAS)
        v_read_gate_proj = _linear_with_bias(gate_projections[3], READ_GATE_INIT_BIAS)

        state_axes = (config.KVHeads, config.HeadSize)
        k_state_norm = hnn.RmsNorm.init(
            state_axes, eps=1e-5, use_weight=False, use_bias=False
        )
        v_state_norm = hnn.RmsNorm.init(
            state_axes, eps=1e-5, use_weight=False, use_bias=False
        )

        q_norm = None
        k_norm = None
        if config.qk_norm is not None:
            q_norm = config.qk_norm.build(config.HeadSize)
            k_norm = config.qk_norm.build(config.HeadSize)
        rot_embs = config.rope.build(config.HeadSize) if config.rope is not None else None

        return VertiKVAttention(
            config=config,
            q_proj=q_proj,
            k_proj=k_proj,
            v_proj=v_proj,
            o_proj=o_proj,
            k_write_gate_proj=k_write_gate_proj,
            v_write_gate_proj=v_write_gate_proj,
            k_read_gate_proj=k_read_gate_proj,
            v_read_gate_proj=v_read_gate_proj,
            k_retention_logit=hax.named(jnp.asarray(RETENTION_LOGIT_INIT, dtype=jnp.float32), ()),
            v_retention_logit=hax.named(jnp.asarray(RETENTION_LOGIT_INIT, dtype=jnp.float32), ()),
            k_state_norm=k_state_norm,
            v_state_norm=v_state_norm,
            q_norm=q_norm,
            k_norm=k_norm,
            rot_embs=rot_embs,
        )

    def from_state_dict(self, state_dict, prefix: Optional[str] = None):
        """Load a plain Marin attention block and retain fresh VertiKV leaves.

        Public Marin checkpoints contain the four ordinary attention
        projections but, by definition, no VertiKV gates or retention logits.
        Loading at the attention boundary lets Haliax continue to enforce that
        every backbone projection is present while treating only the six new
        VertiKV fields as optional.
        """

        replacements = {
            name: hax_from_state_dict(getattr(self, name), state_dict, with_prefix(prefix, name))
            for name in ("q_proj", "k_proj", "v_proj", "o_proj")
        }
        for name in ("q_norm", "k_norm"):
            value = getattr(self, name)
            if value is not None:
                replacements[name] = hax_from_state_dict(value, state_dict, with_prefix(prefix, name))

        new_projection_names = (
            "k_write_gate_proj",
            "v_write_gate_proj",
            "k_read_gate_proj",
            "v_read_gate_proj",
        )
        new_field_names = (*new_projection_names, "k_retention_logit", "v_retention_logit")
        new_field_presence = {
            name: (
                with_prefix(with_prefix(prefix, name), "weight") in state_dict
                if name in new_projection_names
                else with_prefix(prefix, name) in state_dict
            )
            for name in new_field_names
        }
        if any(new_field_presence.values()) and not all(new_field_presence.values()):
            missing = sorted(name for name, present in new_field_presence.items() if not present)
            raise ValueError(f"partial VertiKV state is not allowed; missing {missing}")

        for name in new_projection_names:
            field_prefix = with_prefix(prefix, name)
            if with_prefix(field_prefix, "weight") in state_dict:
                replacements[name] = hax_from_state_dict(
                    getattr(self, name), state_dict, field_prefix
                )
        for name in ("k_retention_logit", "v_retention_logit"):
            field_prefix = with_prefix(prefix, name)
            if field_prefix in state_dict:
                replacements[name] = hax_from_state_dict(
                    getattr(self, name), state_dict, field_prefix
                )
        if not any(new_field_presence.values()):
            # HF conversion starts from an abstract eval-shape template.  Such
            # missing leaves otherwise materialize as zeros before Levanter's
            # missing-buffer patch runs.  Explicitly initialize the added
            # fields here so baseline import retains the intended nonzero gate
            # initializer.  A fixed seed makes the baseline extension fully
            # reproducible; the layer vmap still gives every layer a unique key.
            init_key = jrandom.PRNGKey(BASELINE_VERTIKV_INIT_SEED)
            if self.k_retention_logit.axes:
                Layers = self.k_retention_logit.axes[0]
                fresh = hax.vmap(VertiKVAttention.init, Layers)(
                    self.config,
                    key=shaped_rng_split(init_key, Layers.size),
                )
            else:
                fresh = VertiKVAttention.init(self.config, key=init_key)
            replacements.update({name: getattr(fresh, name) for name in new_field_names})
        return dataclasses.replace(self, **replacements)

    def _update_and_read(
        self,
        hidden: NamedArray,
        k_layer: NamedArray,
        v_layer: NamedArray,
        k_state: NamedArray,
        v_state: NamedArray,
    ) -> tuple[NamedArray, NamedArray, NamedArray, NamedArray]:
        k_write = _sigmoid_named(self.k_write_gate_proj(hidden))
        v_write = _sigmoid_named(self.v_write_gate_proj(hidden))
        k_read = _sigmoid_named(self.k_read_gate_proj(hidden))
        v_read = _sigmoid_named(self.v_read_gate_proj(hidden))
        alpha_k = _sigmoid_named(self.k_retention_logit).astype(k_write.dtype)
        alpha_v = _sigmoid_named(self.v_retention_logit).astype(v_write.dtype)

        # Eq. (5): write before read.  Head gates broadcast over head_size.
        k_state = (1.0 - k_write * alpha_k) * k_state + k_write * k_layer
        v_state = (1.0 - v_write * alpha_v) * v_state + v_write * v_layer
        k_for_read = self.k_state_norm(k_state)
        v_for_read = self.v_state_norm(v_state)
        k_fused = (1.0 - k_read) * k_layer + k_read * k_for_read
        v_fused = (1.0 - v_read) * v_layer + v_read * v_for_read
        return k_state, v_state, k_fused, v_fused

    @named_call
    def __call__(
        self,
        x: NamedArray,
        k_state: NamedArray,
        v_state: NamedArray,
        mask: Optional[NamedArray | AttentionMask],
        *,
        key=None,
        pos_ids: NamedArray | None = None,
    ) -> tuple[NamedArray, NamedArray, NamedArray]:
        key_q, key_k, key_v, key_o = maybe_rng_split(key, 4)
        q_proj = self.q_proj(x, key=key_q)
        k_layer = self.k_proj(x, key=key_k)
        v_layer = self.v_proj(x, key=key_v)
        k_state, v_state, k_fused, v_fused = self._update_and_read(
            x, k_layer, v_layer, k_state, v_state
        )

        if self.config.qk_norm is not None:
            q = self.q_norm(q_proj)  # type: ignore[misc]
            k = self.k_norm(k_fused)  # type: ignore[misc]
        else:
            q = q_proj
            k = k_fused

        q = q.rearrange((..., "kv_heads", "q_heads_per_group", "position", "head_size"))
        k = k.rearrange((..., "kv_heads", "position", "head_size"))
        v = v_fused.rearrange((..., "kv_heads", "position", "head_size"))
        if self.rot_embs is not None:
            if pos_ids is None:
                pos_ids = hax.arange(x.resolve_axis("position"), dtype=jnp.int32)
            q = self.rot_embs(q, pos_ids)  # type: ignore[operator]
            k = self.rot_embs(k, pos_ids)  # type: ignore[operator]

        k = k.rename({"position": "key_position"})
        v = v.rename({"position": "key_position"})
        attn_output = dot_product_attention(
            "position",
            "key_position",
            "head_size",
            q,
            k,
            v,
            mask,
            attention_dtype=jnp.float32 if self.config.upcast_attn else x.dtype,
            attn_backend=self.config.attn_backend,
            flash_block_size=self.config.flash_attention_block_size,
            scaling_factor=self.config.scaling_factor,
            logits_soft_cap=self.config.logits_soft_cap,
            dropout=0.0,
            inference=True,
            prng=key,
        )
        attn_output = attn_output.flatten_axes(("kv_heads", "q_heads_per_group"), "heads")
        attn_output = self.o_proj(attn_output.astype(x.dtype), key=key_o)
        return attn_output, k_state, v_state


class VertiKVLlamaDecoderLayer(eqx.Module):
    config: VertiKVLlamaConfig = eqx.field(static=True)
    self_attn: VertiKVAttention
    mlp: LlamaMlp
    input_layernorm: hnn.RmsNorm
    post_attention_layernorm: hnn.RmsNorm
    post_attn_layernorm: Optional[hnn.RmsNorm] = None
    post_mlp_layernorm: Optional[hnn.RmsNorm] = None

    @staticmethod
    def init(config: VertiKVLlamaConfig, *, key) -> "VertiKVLlamaDecoderLayer":
        k_attn, k_mlp = jrandom.split(key, 2)
        attn = VertiKVAttention.init(config.attention_config(), key=k_attn)
        mlp = LlamaMlp.init(
            config.Embed,
            config.Mlp,
            config.activation_function,
            key=k_mlp,
            use_bias=config.use_bias,
        )
        ln_1 = config.mk_LayerNorm(config.Embed)
        ln_2 = config.mk_LayerNorm(config.Embed)
        post_attn_ln = config.mk_LayerNorm(config.Embed) if config.hybrid_norm else None
        post_mlp_ln = config.mk_LayerNorm(config.Embed) if config.hybrid_norm else None
        return VertiKVLlamaDecoderLayer(config, attn, mlp, ln_1, ln_2, post_attn_ln, post_mlp_ln)

    @named_call
    def __call__(
        self,
        carry: tuple[NamedArray, NamedArray, NamedArray],
        mask: Optional[NamedArray | AttentionMask],
        *,
        key=None,
        pos_ids: NamedArray | None = None,
    ) -> tuple[NamedArray, NamedArray, NamedArray]:
        x, k_state, v_state = carry
        k_attn, k_mlp = maybe_rng_split(key, 2)
        residual = x
        hidden = self.input_layernorm(x)
        attn_output, k_state, v_state = self.self_attn(
            hidden, k_state, v_state, mask=mask, key=k_attn, pos_ids=pos_ids
        )
        if self.post_attn_layernorm is not None:
            attn_output = self.post_attn_layernorm(attn_output)
        x = residual + attn_output

        residual = x
        hidden = self.post_attention_layernorm(x)
        mlp_output = self.mlp(hidden, key=k_mlp)
        if self.post_mlp_layernorm is not None:
            mlp_output = self.post_mlp_layernorm(mlp_output)
        x = residual + mlp_output
        return x, k_state, v_state


class VertiKVLlamaTransformer(eqx.Module):
    config: VertiKVLlamaConfig = eqx.field(static=True)
    layers: BlockFoldable[VertiKVLlamaDecoderLayer]
    norm: hnn.RmsNorm

    @staticmethod
    def init(config: VertiKVLlamaConfig, *, key) -> "VertiKVLlamaTransformer":
        stack_type = Stacked
        if not config.scan_layers:
            from haliax.nn.scan import BlockSeq

            stack_type = BlockSeq
        layers = stack_type.init(
            config.Layers,
            VertiKVLlamaDecoderLayer,
            gradient_checkpointing=config.gradient_checkpointing,
        )(config, key=shaped_rng_split(key, config.num_layers))
        return VertiKVLlamaTransformer(config, layers, config.mk_LayerNorm(config.Embed))

    @named_call
    def __call__(
        self,
        x: NamedArray,
        attn_mask: Optional[NamedArray | AttentionMask],
        *,
        key,
        pos_ids: NamedArray | None = None,
    ) -> NamedArray:
        keys = maybe_rng_split(key, self.config.num_layers) if key is not None else None
        memory_axes = tuple(axis for axis in x.axes if axis.name != self.config.Embed.name) + (
            self.config.attention_config().KVHeads,
            self.config.attention_config().HeadSize,
        )
        k_state = hax.zeros(memory_axes, dtype=x.dtype)
        v_state = hax.zeros(memory_axes, dtype=x.dtype)
        x, _, _ = self.layers.fold(
            (x, k_state, v_state), mask=attn_mask, key=keys, pos_ids=pos_ids
        )
        return self.norm(x)


class VertiKVLlamaLMHeadModel(ModuleWithStateDictSerialization, LmHeadModel[VertiKVLlamaConfig]):
    transformer: VertiKVLlamaTransformer
    embeddings: LlamaEmbedding
    lm_head: Optional[hnn.Linear]

    @property
    def config(self) -> VertiKVLlamaConfig:
        return self.transformer.config

    @property
    def vocab_size(self) -> int:
        return self.Vocab.size

    @property
    def Vocab(self) -> Axis:
        return self.embeddings.Vocab

    @classmethod
    def init(cls, Vocab: Axis, config: VertiKVLlamaConfig, *, key) -> "VertiKVLlamaLMHeadModel":
        k_t, k_emb = jrandom.split(key, 2)
        transformer = VertiKVLlamaTransformer.init(config, key=k_t)
        embeddings = LlamaEmbedding.init(Vocab, config, key=k_emb)
        lm_head = None
        if not config.tie_word_embeddings:
            lm_head = hnn.Linear.init(In=config.Embed, Out=Vocab, key=k_emb, use_bias=False, out_first=True)
        return VertiKVLlamaLMHeadModel(transformer, embeddings, lm_head)

    def __call__(
        self,
        input_ids: NamedArray,
        attn_mask: Optional[Union[NamedArray, AttentionMask]] = None,
        pos_ids: NamedArray | None = None,
        *,
        key=None,
    ) -> NamedArray:
        k_t, k_head = maybe_rng_split(key, 2)
        x = self.embeddings.embed(input_ids)
        x = self.transformer(x, attn_mask=attn_mask, key=k_t, pos_ids=pos_ids)
        return self.lm_head(x, key=k_head) if self.lm_head is not None else self.embeddings.unembed(x)

    def activations(
        self,
        input_ids: NamedArray,
        attn_mask: Optional[AttentionMask | NamedArray] = None,
        *,
        key=None,
        pos_ids: NamedArray | None = None,
    ) -> NamedArray:
        x = self.embeddings.embed(input_ids)
        return self.transformer(x, attn_mask=attn_mask, key=key, pos_ids=pos_ids)

    def get_lm_head(self) -> NamedArray:
        return self.embeddings.token_embeddings.weight if self.lm_head is None else self.lm_head.weight

    def resize_vocab(self, new_size: int, key=None) -> "LmHeadModel[VertiKVLlamaConfig]":
        new_vocab = self.Vocab.resize(new_size)
        k1, k2 = maybe_rng_split(key, 2)
        new_embeddings = self.embeddings.resize_embeddings(new_size, key=k1)
        if self.lm_head is None:
            return dataclasses.replace(self, embeddings=new_embeddings)
        new_lm_matrix = hax.tree_util.resize_axis(self.lm_head.weight, self.Vocab, new_size, key=k2)
        new_lm_head = dataclasses.replace(self.lm_head, Out=new_vocab, weight=new_lm_matrix)
        return dataclasses.replace(self, embeddings=new_embeddings, lm_head=new_lm_head)

    def _state_dict_key_map(self) -> Dict[str, Optional[str]]:
        return {"transformer": "model", "embeddings": None}
