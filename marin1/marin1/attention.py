"""Document-preserving FlashAttention; never silently falls back to SDPA."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import torch


@dataclasses.dataclass(frozen=True)
class VarlenLayout:
    cu_seqlens: torch.Tensor
    max_seqlen: int


def varlen_layout(segment_ids: torch.Tensor) -> VarlenLayout:
    if segment_ids.ndim != 2 or not segment_ids.numel():
        raise ValueError("segment IDs must be a nonempty [batch, sequence] tensor")
    # Once per forward, shared by all layers and checkpoint recomputation.
    ids = segment_ids.detach().cpu()
    if torch.any(ids[:, 1:] < ids[:, :-1]):
        raise ValueError("document segment IDs must be nondecreasing within each row")
    boundary = torch.ones_like(ids, dtype=torch.bool)
    boundary[:, 1:] = ids[:, 1:] != ids[:, :-1]
    starts = torch.nonzero(boundary.reshape(-1), as_tuple=False).flatten()
    offsets = torch.cat((starts, torch.tensor([ids.numel()], dtype=starts.dtype)))
    return VarlenLayout(offsets.to(device=segment_ids.device, dtype=torch.int32),
                        int((offsets[1:] - offsets[:-1]).max()))


def flash_attention(query, key, value, layout: VarlenLayout):
    if query.device.type != "cuda" or query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("flash_varlen requires CUDA FP16/BF16 tensors")
    from flash_attn import flash_attn_varlen_func

    return packed_attention(query, key, value, layout, flash_attn_varlen_func)


def packed_attention(query, key, value, layout: VarlenLayout, operator):
    batch, heads, sequence, dimension = query.shape
    packed = [tensor.transpose(1, 2).reshape(batch * sequence, heads, dimension).contiguous()
              for tensor in (query, key, value)]
    output = operator(
        *packed, layout.cu_seqlens, layout.cu_seqlens,
        layout.max_seqlen, layout.max_seqlen,
        dropout_p=0.0, softmax_scale=dimension ** -0.5, causal=True,
    )
    return output.reshape(batch, sequence, heads, dimension).transpose(1, 2)


def validation_code_sha256() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for name in ("marin1/attention.py", "marin1/model.py", "marin1/config.py",
                 "tools/verify_flash_attention.py"):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def require_gpu_validation(path: Path | None) -> None:
    if path is None:
        raise ValueError("flash_varlen requires --flash-validation-report")
    report = json.loads(path.read_text())
    if report.get("state") != "GPU_VERIFIED" or report.get("code_sha256") != validation_code_sha256():
        raise ValueError("FlashAttention GPU validation is missing, failed, or from different code")
