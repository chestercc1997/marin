from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from marin1.config import load_train_config
from marin1.train import learning_rate, load_checkpoint, resolve_resume


ROOT = Path(__file__).resolve().parents[1]


def test_smoke_keeps_full_warmup_schedule() -> None:
    smoke, _ = load_train_config(
        ROOT / "configs/official_1x.json",
        model_size="130m",
        variant="vertikv",
        mode="smoke10",
        micro_batch_size=1,
        seed=6198,
        activation_checkpointing=True,
    )
    assert smoke.total_steps == 10
    assert smoke.full_total_steps == 5120
    assert smoke.warmup_steps == 2000
    assert learning_rate(smoke, 0) == 0
    assert learning_rate(smoke, 1) == pytest.approx(0.008 / 2000)


def test_external_resume_is_rejected(tmp_path: Path) -> None:
    run_base = tmp_path / "runs"
    run_root = run_base / "vertikv/full/130m"
    external = tmp_path / "historical/step-10"
    external.mkdir(parents=True)
    with pytest.raises(ValueError, match="MARIN1_RUN_ROOT"):
        resolve_resume(
            str(external),
            run_root=run_root,
            run_base=run_base,
            variant="vertikv",
            model_size="130m",
            mode="full",
        )


def test_checkpoint_restores_cuda_rng_from_cpu_byte_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    cpu_rng_state = torch.get_rng_state()

    class LoadedCudaRngState:
        def cpu(self) -> torch.Tensor:
            return cpu_rng_state

    payload = {
        "step": 10,
        "model_size": "130m",
        "variant": "vertikv",
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng_state": cpu_rng_state,
        "cuda_rng_state": [LoadedCudaRngState()],
    }
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: payload)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    restored_states = []

    def set_cuda_rng_states(states: list[torch.Tensor]) -> None:
        assert all(isinstance(state, torch.Tensor) and state.device.type == "cpu" for state in states)
        restored_states.extend(states)

    monkeypatch.setattr(torch.cuda, "set_rng_state_all", set_cuda_rng_states)
    config = SimpleNamespace(model_size="130m", model=SimpleNamespace(variant="vertikv"))
    step = load_checkpoint(tmp_path, model=model, optimizer=optimizer, config=config, device=torch.device("cpu"))
    assert step == 10
    assert len(restored_states) == 1
    assert restored_states[0].dtype == torch.uint8
