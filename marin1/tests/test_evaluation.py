from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from marin1.eval_model import NativeScorer, load_model
from marin1.eval_paloma import evaluate_tokens
from marin1.evaluate import primary_score
from marin1.efficiency import summarize
from marin1.model import MarinCausalLM
from test_model import tiny_config


class Tokenizer:
    eos_token_id = 0
    bos_token_id = 1

    def encode(self, text, add_special_tokens=True):
        ids = [ord(c) % 29 + 2 for c in text]
        return ([1] if add_special_tokens else []) + ids


@pytest.mark.parametrize("variant", ["baseline", "vertikv"])
def test_scoring_matches_direct_teacher_forcing_and_batching(variant):
    torch.manual_seed(7)
    model = MarinCausalLM(tiny_config(variant)).eval()
    scorer = NativeScorer(model, Tokenizer(), batch_size=2, precision="fp32")
    pairs = [([1, 2], [3, 4]), ([5], [6]), ([1, 3, 4, 5, 6, 7, 8, 9], [10, 11])]
    results = scorer.score_tokens(pairs)
    for (prefix, suffix), (score, greedy) in zip(pairs, results):
        combined = (prefix + suffix)[-9:]
        logits = model(torch.tensor([combined[:-1]])).logits[0, -len(suffix):].float()
        expected = -F.cross_entropy(logits, torch.tensor(suffix), reduction="sum").item()
        assert score == pytest.approx(expected, abs=1e-5)
        assert greedy == bool((logits.argmax(-1) == torch.tensor(suffix)).all())


def test_protocol_tokenization_and_empty_context():
    model = MarinCausalLM(tiny_config("baseline"))
    tok = Tokenizer()
    hf = NativeScorer(model, tok, tokenization="hf")
    old = NativeScorer(model, tok, tokenization="levanter")
    assert hf.encode_pair("a ", "b") == (tok.encode("a", False), tok.encode(" b", False))
    assert old.encode_pair("a ", "b") == (tok.encode("a "), tok.encode("b", False))
    assert hf.encode_pair("", "a")[0] == [1]
    assert old.encode_pair("", "a")[0] == [1]
    assert hf.score_tokens([([1], [])]) == [(0.0, True)]
    with pytest.raises(ValueError, match="continuation"):
        hf.score_tokens([([1], [2] * 9)])


@pytest.mark.parametrize("variant", ["baseline", "vertikv"])
def test_eos_attention_boundary_isolates_documents(variant):
    model = MarinCausalLM(tiny_config(variant)).eval()
    tokens = torch.tensor([[1, 2, 0, 3, 4, 0]])
    segments = torch.tensor([[0, 0, 0, 1, 1, 1]])
    packed = model(tokens, segment_ids=segments).logits[:, 3:]
    alone = model(tokens[:, 3:]).logits
    torch.testing.assert_close(packed, alone, atol=1e-6, rtol=1e-5)


def test_paloma_masks_last_token_and_discards_tail():
    model = MarinCausalLM(tiny_config("baseline")).eval()
    for parameter in model.parameters():
        parameter.data.zero_()
    result = evaluate_tokens(model, np.arange(19, dtype=np.uint32), eos_token_id=0, batch_size=2, precision="fp32")
    assert result["sequence_count"] == 2
    assert result["scored_tokens"] == 14
    assert result["discarded_tail_tokens"] == 3
    assert result["paloma_c4_en_loss"] == pytest.approx(math.log(32))


def test_checkpoint_roundtrip_and_partial_guard(tmp_path):
    model = MarinCausalLM(tiny_config("vertikv")).eval()
    path = tmp_path / "checkpoint.pt"
    torch.save({"step": 10, "model_size": "130m", "variant": "vertikv",
                "model_config": dataclasses.asdict(model.config), "model": model.state_dict()}, path)
    with pytest.raises(ValueError, match="final checkpoint"):
        load_model(path, "cpu")
    restored, metadata = load_model(path, "cpu", allow_partial=True)
    tokens = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(restored(tokens).logits, model(tokens).logits)
    assert metadata["partial_checkpoint"]


def test_efficiency_excludes_warmup_and_checkpoint_from_steady_rate():
    records = [{"tokens": 100, "train_seconds": 2, "checkpoint_seconds": 0},
               {"tokens": 100, "train_seconds": 1, "checkpoint_seconds": 7}]
    report = summarize(records, world_size=2, startup_seconds=3, loop_seconds=10, warmup_steps=1)
    assert report["loop_tokens_per_second"] == 20
    assert report["steady_tokens_per_second"] == 100
    assert report["steady_tokens_per_second_per_gpu"] == 50
    assert report["checkpoint_seconds"] == 7


def test_historical_protocol_metric_selection():
    import os
    configured = os.environ.get("MARIN1_HISTORICAL_RESULTS")
    if not configured:
        pytest.skip("set MARIN1_HISTORICAL_RESULTS for optional historical comparisons")
    protocol = json.loads((Path(__file__).resolve().parents[1] / "configs/evaluation.json").read_text())
    results = Path(configured)
    if not results.is_dir():
        pytest.skip("historical reference checkout is optional")
    summary = json.loads((results / "summary.json").read_text())
    expected = {item["family"]: item["score"] for item in summary["families"]}
    for spec in protocol["suites"]["v100_10"]["tasks"]:
        raw = json.loads((results / spec["task"] / "lm_eval_harness_results.json").read_text())
        assert primary_score(raw, spec) == pytest.approx(expected[spec["task"]])
