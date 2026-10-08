"""Run in the isolated evaluation environment; no remote model/data downloads."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(importlib.util.find_spec("lm_eval") is None,
                                reason="requires the isolated evaluation dependencies")


def test_text_eval_imports_without_ngc_missing_private_torch_symbol():
    result = subprocess.run([sys.executable, '-c', '''
import torch._dynamo._trace_wrapped_higher_order_op as module
if hasattr(module, 'TransformGetItemToIndex'):
    del module.TransformGetItemToIndex
from transformers import AutoTokenizer, LlamaForCausalLM
from peft import PeftModel
from lm_eval.models.huggingface import HFLM
from marin1.eval_adapter import MarinLM
'''], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_native_baseline_agrees_with_pinned_hf_adapter():
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    from lm_eval.models.huggingface import HFLM
    from lm_eval.api.instance import Instance
    from marin1.config import ModelConfig
    from marin1.model import MarinCausalLM
    from marin1.eval_adapter import MarinLM

    tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / "evaluation/tokenizer", local_files_only=True)
    native = MarinCausalLM(ModelConfig(vocab_size=len(tokenizer), sequence_length=64, hidden_size=16,
                                      intermediate_size=32, num_layers=1, num_heads=4, num_kv_heads=4,
                                      activation_checkpointing=False)).eval()
    reference = LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                                            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
                                            max_position_embeddings=64, rms_norm_eps=1e-5, rope_theta=10000,
                                            tie_word_embeddings=False)).eval()
    mapped = {}
    for name, value in native.state_dict().items():
        target = name.replace(".attention.", ".self_attn.").replace(".input_norm.", ".input_layernorm.").replace(".post_attention_norm.", ".post_attention_layernorm.")
        if target != "lm_head.weight":
            target = "model." + target
        mapped[target] = value
    reference.load_state_dict(mapped, strict=True)
    tokens = torch.tensor([[128000, 10, 20, 30]])
    torch.testing.assert_close(native(tokens).logits, reference(tokens).logits, rtol=1e-5, atol=1e-6)
    hf = HFLM(pretrained=reference, tokenizer=tokenizer, batch_size=2, max_length=64, device="cpu")
    ours = MarinLM(native, tokenizer, batch_size=2, precision="fp32", tokenization="hf")
    pairs = [("The answer is", " blue"), ("Hello ", "world"), ("", "Testing"),
             ("hello " * 90, "two tokens")]
    requests = [Instance(request_type="loglikelihood", doc={}, arguments=pair, idx=i) for i, pair in enumerate(pairs)]
    expected = hf.loglikelihood(requests)
    actual = ours.loglikelihood(requests)
    for (a, ag), (b, bg) in zip(actual, expected):
        assert a == pytest.approx(b, abs=1e-4)
        assert ag == bg
