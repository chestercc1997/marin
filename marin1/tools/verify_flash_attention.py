#!/usr/bin/env python3
"""CUDA kernel parity plus three synthetic 300M training steps; no experiment weights touched."""
import argparse
import dataclasses
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from marin1.attention import flash_attention, varlen_layout, validation_code_sha256
from marin1.config import ModelConfig, load_train_config
from marin1.model import MarinCausalLM
from marin1.train import optimizer_groups


def verify():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU tests cannot certify FlashAttention")
    import flash_attn
    report = dict(torch=torch.__version__, flash_attn=flash_attn.__version__,
                  gpu=torch.cuda.get_device_name(), cases=[])
    # Real 4096-token shape, uneven documents, row boundaries and single-token segments.
    segments = torch.arange(4096, device="cuda").div(257, rounding_mode="floor").expand(2, -1).clone()
    segments[:, -1] = segments[:, -2] + 1
    layout = varlen_layout(segments)
    causal = torch.ones(4096, 4096, device="cuda", dtype=torch.bool).tril()
    mask = ((segments[:, :, None] == segments[:, None, :]) & causal).unsqueeze(1)
    torch.manual_seed(7)
    tensors = [torch.randn(2, 2, 4096, 64, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(3)]
    copies = [x.detach().clone().requires_grad_() for x in tensors]
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel(SDPBackend.MATH):
        reference = torch.nn.functional.scaled_dot_product_attention(*tensors, attn_mask=mask)
    actual = flash_attention(*copies, layout)
    torch.testing.assert_close(actual, reference, atol=0.025, rtol=0.04)
    upstream = torch.randn_like(reference)
    reference.backward(upstream); actual.backward(upstream)
    for x, y in zip(tensors, copies):
        torch.testing.assert_close(x.grad, y.grad, atol=0.05, rtol=0.08)
    report['kernel_max_error'] = float((actual - reference).abs().max())
    del tensors, copies, reference, actual, upstream, mask, causal, segments
    gc.collect(); torch.cuda.empty_cache()
    for variant in ('baseline', 'vertikv'):
        for checkpointing in (False, True):
            cfg = ModelConfig(vocab_size=64, sequence_length=64, hidden_size=128,
                              intermediate_size=256, num_layers=2, num_heads=2, num_kv_heads=1,
                              variant=variant, activation_checkpointing=checkpointing)
            models = [MarinCausalLM(dataclasses.replace(cfg, attention_backend=b)).cuda().train()
                      for b in ('sdpa', 'flash_varlen')]
            models[1].load_state_dict(models[0].state_dict())
            tokens = torch.randint(0, 64, (2, 64), device='cuda')
            labels = tokens.roll(-1, dims=1); labels[:, -1] = -100
            segments = torch.arange(64, device='cuda').div(7, rounding_mode='floor').expand(2, -1)
            outputs = []
            for model in models:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    output = model(tokens, labels, segment_ids=segments)
                output.loss.backward(); outputs.append(output)
            torch.testing.assert_close(outputs[0].logits, outputs[1].logits, atol=0.04, rtol=0.06)
            torch.testing.assert_close(outputs[0].loss, outputs[1].loss, atol=0.01, rtol=0.002)
            for p, q in zip(models[0].parameters(), models[1].parameters()):
                torch.testing.assert_close(p.grad, q.grad, atol=0.01, rtol=0.08)
            report['cases'].append(dict(variant=variant, checkpointing=checkpointing,
                loss_error=float((outputs[0].loss - outputs[1].loss).abs())))
            del models, outputs, output, model, p, q
    gc.collect(); torch.cuda.empty_cache()
    config, _ = load_train_config(ROOT / 'configs/official_1x.json', model_size='300m',
        variant='baseline', mode='smoke10', micro_batch_size=1, seed=0,
        activation_checkpointing=True, attention_backend='flash_varlen')
    model = MarinCausalLM(config.model).cuda().train()
    optimizer = torch.optim.AdamW(optimizer_groups(model, config.weight_decay),
        lr=1e-4, betas=(config.beta1, config.beta2), eps=config.epsilon)
    tokens = torch.randint(0, config.model.vocab_size, (1, 4096), device='cuda')
    labels = tokens.roll(-1, dims=1); labels[:, -1] = -100
    segments = torch.arange(4096, device='cuda').div(257, rounding_mode='floor')[None, :]
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); started = time.perf_counter()
    losses = []
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(tokens, labels, segment_ids=segments).loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite 300M loss')
        optimizer.step(); losses.append(float(loss.detach()))
    torch.cuda.synchronize()
    report['synthetic_300m_smoke'] = dict(steps=3, sequence_length=4096, micro_batch_size=1,
        losses=losses, seconds=time.perf_counter()-started, peak_bytes=torch.cuda.max_memory_allocated(),
        scope='single GPU synthetic inputs, not a full-data or NCCL reproduction')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    report = dict(state='GPU_VALIDATION_FAILED', code_sha256=validation_code_sha256())
    try:
        report.update(verify()); report['state'] = 'GPU_VERIFIED'
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n'); temporary.replace(args.report)
    print(json.dumps(report, indent=2))
    return 0 if report['state'] == 'GPU_VERIFIED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
