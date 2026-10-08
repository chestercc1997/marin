import dataclasses

import pytest
import torch
import torch.nn.functional as F

from marin1.attention import varlen_layout
from marin1.model import MarinCausalLM
from test_model import tiny_config


def reference_varlen(q, k, v, cu_q, cu_k, max_q, max_k, **kwargs):
    assert kwargs == dict(dropout_p=0.0, softmax_scale=q.shape[-1] ** -0.5, causal=True)
    assert torch.equal(cu_q, cu_k)
    outputs = []
    for start, end in zip(cu_q.tolist()[:-1], cu_q.tolist()[1:]):
        pieces = [x[start:end].transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
        outputs.append(F.scaled_dot_product_attention(*pieces, is_causal=True)[0].transpose(0, 1))
    return torch.cat(outputs)


def test_layout_keeps_rows_separate_and_single_token_documents():
    layout = varlen_layout(torch.tensor([[0, 0, 1, 2], [0, 1, 1, 1]]))
    assert layout.cu_seqlens.dtype == torch.int32
    assert layout.cu_seqlens.tolist() == [0, 2, 3, 4, 5, 8]
    assert layout.max_seqlen == 3
    with pytest.raises(ValueError, match="nondecreasing"):
        varlen_layout(torch.tensor([[0, 1, 0]]))


@pytest.mark.parametrize("variant", ["baseline", "vertikv"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_packing_preserves_logits_loss_and_gradients_on_cpu(monkeypatch, variant, checkpointing):
    # CPU reference validates packing/masks/recomputation, NOT the CUDA kernel.
    import marin1.model as implementation
    def cpu_flash(q, k, v, layout):
        from marin1.attention import packed_attention
        return packed_attention(q, k, v, layout, reference_varlen)
    monkeypatch.setattr(implementation, "flash_attention", cpu_flash)
    torch.manual_seed(7)
    config = tiny_config(variant, checkpointing=checkpointing)
    plain = MarinCausalLM(config).train()
    flash = MarinCausalLM(dataclasses.replace(config, attention_backend="flash_varlen")).train()
    flash.load_state_dict(plain.state_dict())
    tokens = torch.randint(0, 32, (2, 8))
    labels = tokens.roll(-1, dims=1); labels[:, -1] = -100
    segments = torch.tensor([[0, 0, 1, 1, 1, 2, 3, 3], [0, 1, 1, 1, 2, 2, 2, 2]])
    a, b = [m(tokens, labels, segment_ids=segments) for m in (plain, flash)]
    torch.testing.assert_close(a.logits, b.logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(a.loss, b.loss, atol=2e-6, rtol=2e-5)
    a.loss.backward(); b.loss.backward()
    for p, q in zip(plain.parameters(), flash.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=3e-6, rtol=3e-5)


def test_explicit_flash_cannot_silently_fallback_on_cpu():
    from marin1.attention import flash_attention
    q = torch.randn(1, 2, 4, 8)
    with pytest.raises(ValueError, match="CUDA"):
        flash_attention(q, q, q, varlen_layout(torch.zeros(1, 4, dtype=torch.long)))


def test_failed_and_stale_reports_cannot_unlock_training(tmp_path):
    import json
    from marin1.attention import require_gpu_validation
    path = tmp_path / 'report.json'
    for record in (dict(state='GPU_VALIDATION_FAILED'),
                   dict(state='GPU_VERIFIED', code_sha256='stale')):
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match='validation'):
            require_gpu_validation(path)
    with pytest.raises(ValueError, match='requires'):
        require_gpu_validation(None)


def test_flash_checkpoint_backend_is_not_an_architecture_change(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from marin1 import eval_model
    config = tiny_config('baseline')
    monkeypatch.setattr(eval_model, 'load_train_config', lambda *a, **kw:
                        (SimpleNamespace(model=config, full_total_steps=10), {}))
    model = MarinCausalLM(config)
    path = tmp_path / 'checkpoint.pt'
    torch.save(dict(model=model.state_dict(), model_config=dataclasses.asdict(
        dataclasses.replace(config, attention_backend='flash_varlen')),
        variant='baseline', model_size='300m', step=10), path)
    restored, metadata = eval_model.load_model(path, 'cpu')
    assert restored.config.attention_backend == 'flash_varlen'
    assert metadata['partial_checkpoint'] is False
