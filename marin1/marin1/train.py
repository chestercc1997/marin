from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import dataclasses
import json
import math
import os
import random
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import distributed as runtime
from .config import TrainConfig, load_train_config
from .data import WeightedTokenDataset
from .data_gate import validate_data_gate
from .efficiency import summarize
from .model import MarinCausalLM, core_parameter_count, count_parameters, vertikv_added_parameter_count


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = PROJECT_ROOT / "configs/official_1x.json"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Distinct writers may initialize identical suite contracts on different
    # nodes. Never share a temporary filename, even when advisory locks exist.
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.partial")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_or_validate_run_contract(path: Path, value: dict) -> dict:
    if not path.is_file():
        atomic_json(path, value)
        return value
    existing = json.loads(path.read_text())
    mutable = {"created_at_utc", "initialization", "resume_from"}
    expected_invariants = {key: item for key, item in value.items() if key not in mutable}
    actual_invariants = {key: item for key, item in existing.items() if key not in mutable}
    if actual_invariants != expected_invariants:
        raise RuntimeError(f"refusing to reuse run root with a different contract: {path}")
    return existing


def initialize_distributed() -> tuple[int, int, int, torch.device]:
    return runtime.initialize()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def optimizer_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2 or name.endswith("bias") or name.endswith("retention_logit") or name.endswith("embed_tokens.weight"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def learning_rate(config: TrainConfig, completed_steps: int) -> float:
    if completed_steps < config.warmup_steps:
        return config.learning_rate * completed_steps / config.warmup_steps
    progress = (completed_steps - config.warmup_steps) / max(
        1, config.full_total_steps - config.warmup_steps
    )
    return config.learning_rate * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def checkpoint_directory(run_root: Path, step: int) -> Path:
    return run_root / "checkpoints" / f"step-{step}"


def latest_checkpoint(run_root: Path) -> Path | None:
    candidates: list[tuple[int, Path]] = []
    for path in (run_root / "checkpoints").glob("step-*/checkpoint.pt"):
        try:
            step = int(path.parent.name.removeprefix("step-"))
        except ValueError:
            continue
        candidates.append((step, path.parent))
    return max(candidates, default=(0, None))[1]


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def resolve_resume(
    value: str,
    *,
    run_root: Path,
    run_base: Path,
    variant: str,
    model_size: str,
    mode: str,
) -> Path | None:
    if value == "none":
        return None
    current = latest_checkpoint(run_root)
    if value == "auto" and current is not None:
        return current
    smoke10 = run_base / variant / "smoke10" / model_size / "checkpoints" / "step-10"
    if value == "auto":
        if mode == "smoke100" and (smoke10 / "checkpoint.pt").is_file():
            return smoke10
        return None
    resolved = Path(value).expanduser().resolve()
    if not is_relative_to(resolved, run_base):
        raise ValueError(f"resume checkpoint must be under MARIN1_RUN_ROOT: {resolved}")
    if mode == "smoke100" and resolved == smoke10.resolve():
        return resolved
    if not is_relative_to(resolved, run_root):
        raise ValueError("only same-run interruption recovery is allowed")
    return resolved


def save_checkpoint(
    run_root: Path,
    *,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    identity: dict | None = None,
    rank_rng_states: list | None = None,
) -> Path:
    directory = checkpoint_directory(run_root, step)
    temporary = directory.with_name(directory.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    base_model = model.module if isinstance(model, DistributedDataParallel) else model
    torch.save(
        {
            "schema_version": 1,
            "identity": identity,
            "rank_rng_states": rank_rng_states,
            "step": step,
            "model_size": config.model_size,
            "variant": config.model.variant,
            "model_config": dataclasses.asdict(config.model),
            "model": base_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        temporary / "checkpoint.pt",
    )
    atomic_json(
        temporary / "metadata.json",
        {
            "schema_version": 1,
            "step": step,
            "model_size": config.model_size,
            "variant": config.model.variant,
            "created_at_utc": utc_now(),
        },
    )
    if directory.exists():
        shutil.rmtree(directory)
    os.replace(temporary, directory)
    return directory


def load_checkpoint(
    directory: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    device: torch.device,
    identity: dict | None = None,
) -> int:
    payload = torch.load(directory / "checkpoint.pt", map_location=device, weights_only=False)
    if payload.get("model_size") != config.model_size or payload.get("variant") != config.model.variant:
        raise ValueError("checkpoint model contract does not match this run")
    if identity is not None and payload.get("identity") != identity:
        raise ValueError("checkpoint topology or experiment identity differs from current run")
    base_model = model.module if isinstance(model, DistributedDataParallel) else model
    base_model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    rank_states = payload.get("rank_rng_states")
    state = payload
    if rank_states is not None:
        rank = int(os.environ.get("RANK", "0"))
        if len(rank_states) != int(os.environ.get("WORLD_SIZE", "1")):
            raise ValueError("checkpoint RNG rank count differs from current world size")
        state = rank_states[rank]
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
    torch.set_rng_state(state["torch_rng_state"].cpu())
    if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda_rng_state"]])
    return int(payload["step"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("baseline", "vertikv"), required=True)
    parser.add_argument("--model-size", choices=("130m", "300m", "520m", "1.2b"), required=True)
    parser.add_argument("--mode", choices=("preflight", "smoke10", "smoke100", "full"), required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True, help="Stable experiment name shared by all stages and nodes")
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sampling-plan", type=Path)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--attention-backend", choices=("sdpa", "flash_varlen"), default="sdpa")
    parser.add_argument("--flash-validation-report", type=Path)
    parser.add_argument("--resume", default="auto", help="auto, none, or an allowed checkpoint directory")
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--milestone-plan", type=Path, help="collective early C4/core13 calibration plan")
    parser.add_argument("--no-activation-checkpointing", action="store_true")
    parser.add_argument("--direct-full", action="store_true", help="Validate startup and train full without prior smoke runs")
    args = parser.parse_args()
    if args.direct_full and args.mode != "full":
        parser.error("--direct-full requires --mode full")
    return args


def microbatch_partition(step, micro_step, rank, world_size, micro_batch_size, global_batch_size):
    """Cover each global sample once, with zero-weight DDP forwards for empty ranks."""
    offset = (micro_step * world_size + rank) * micro_batch_size
    count = max(0, min(micro_batch_size, global_batch_size - offset))
    base = step * global_batch_size
    ids = [base + offset + i for i in range(count)] if count else [base]
    # DDP averages gradients across ranks; undo that average before normalizing
    # by the true global sample count. Dummy samples contribute no gradient.
    return ids, world_size * count / global_batch_size


def main() -> int:
    try:
        return training_main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def training_main() -> int:
    invocation_started = time.perf_counter()
    args = parse_args()
    if args.run_id is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_id):
            raise ValueError("run-id must be 1-80 letters, digits, underscores or hyphens, starting with a letter or digit")
    rank, world_size, local_rank, device = initialize_distributed()
    is_primary = rank == 0
    config, mixture_weights = load_train_config(
        args.contract,
        model_size=args.model_size,
        variant=args.variant,
        mode="full" if args.mode == "preflight" else args.mode,
        micro_batch_size=args.micro_batch_size,
        seed=args.seed,
        activation_checkpointing=not args.no_activation_checkpointing,
        attention_backend=args.attention_backend,
    )
    runtime.checked("data readiness", lambda: validate_data_gate(
        args.contract, args.data_manifest, args.sampling_plan or PROJECT_ROOT / f"configs/sampling/seed-{config.seed}.json"))
    if args.attention_backend == "flash_varlen":
        from .attention import require_gpu_validation
        runtime.checked("FlashAttention validation gate", lambda: require_gpu_validation(args.flash_validation_report))
        if args.precision != "bf16" or device.type != "cuda":
            raise ValueError("validated FlashAttention training requires CUDA BF16")
    if args.micro_batch_size < 1:
        raise ValueError("micro batch size must be positive")
    denominator = world_size * args.micro_batch_size
    accumulation_steps = math.ceil(config.global_batch_size / denominator)
    ident = runtime.checked("experiment identity", lambda: runtime.identity(args, config, world_size, device))
    if args.attention_backend != "sdpa":
        ident["attention_backend"] = args.attention_backend
    ident["stage_policy"] = "direct_full" if args.direct_full else "staged"
    if args.milestone_plan:
        ident['milestone_plan_sha256'] = __import__('hashlib').sha256(args.milestone_plan.read_bytes()).hexdigest()
    if any(item != ident for item in runtime.gather(ident)):
        raise ValueError("nodes disagree on experiment identity")
    run_base = args.run_root.expanduser().resolve() / args.run_id / f"{ident['nnodes']}n{ident['gpus_per_node']}g"
    run_root = run_base / args.variant / args.mode / args.model_size
    runtime.checked("output directory", lambda: run_root.mkdir(parents=True, exist_ok=True))
    set_seed(config.seed)
    dataset = runtime.checked("training data", lambda: WeightedTokenDataset(
        args.data_manifest.resolve(), sequence_length=config.model.sequence_length,
        vocab_size=config.model.vocab_size, weights=mixture_weights, seed=config.seed,
        sampling_plan=args.sampling_plan,
    ))
    dataset.plan.location(config.full_total_steps * config.global_batch_size - 1)
    ident["training_protocol"] = "levanter_aligned_v1"
    ident["sampling_plan_sha256"] = dataset.plan.sha256
    if any(item != ident for item in runtime.gather(ident)):
        raise ValueError("nodes disagree on training protocol or sampling plan")
    if args.mode == "preflight" or args.direct_full:
        runtime.preflight(args, config, dataset, run_base, ident, rank, world_size, local_rank, device, atomic_json)
        if args.mode == "preflight":
            return 0
    gate = run_base / args.variant / "preflight" / args.model_size / "READY.json"
    runtime.checked("preflight gate", lambda: runtime.validate_gate(gate, ident))
    resume_path = runtime.checked("resume selection", lambda: resolve_resume(
        args.resume, run_root=run_root, run_base=run_base, variant=args.variant,
        model_size=args.model_size, mode=args.mode,
    ))
    if len(set(runtime.gather(str(resume_path)))) != 1:
        raise ValueError("ranks see different checkpoint inventories")
    if args.resume == "none" and latest_checkpoint(run_root) is not None:
        raise ValueError("refusing fresh initialization over existing checkpoints; choose a new run-id")
    if args.mode == "smoke100":
        if resume_path is None:
            raise ValueError("smoke100 requires the matching smoke10 step-10 checkpoint")
        gate = run_base / args.variant / "smoke10" / args.model_size / "SUCCESS.json"
        runtime.checked("smoke10 gate", lambda: runtime.validate_gate(gate, ident, step=10))
    if args.mode == "full" and not args.direct_full:
        gate = run_base / args.variant / "smoke100" / args.model_size / "SUCCESS.json"
        runtime.checked("smoke100 gate", lambda: runtime.validate_gate(gate, ident, step=100))

    monitor = None
    if args.milestone_plan:
        from .milestones import MilestoneMonitor, preserved_evaluation
        monitor = MilestoneMonitor(args.milestone_plan, run_root, args, ident)
        with preserved_evaluation():
            runtime.checked('early evaluation readiness', monitor.prepare)

    model = MarinCausalLM(config.model).to(device)
    optimizer = torch.optim.AdamW(
        optimizer_groups(model, config.weight_decay),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        eps=config.epsilon,
        # Avoid a full parameter-sized foreach temporary at the 1.2B scale.
        foreach=False if config.model_size == "1.2b" else None,
    )
    completed_steps = 0
    if resume_path is not None:
        completed_steps = runtime.checked("checkpoint restore", lambda: load_checkpoint(
            resume_path, model=model, optimizer=optimizer, config=config, device=device, identity=ident
        ))
        if len(set(runtime.gather(completed_steps))) != 1:
            raise ValueError("ranks restored different checkpoint steps")
    if completed_steps >= config.total_steps:
        raise ValueError(
            f"checkpoint step {completed_steps} already reached target step {config.total_steps}"
        )
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None, output_device=device.index if device.type == "cuda" else None,
                                        gradient_as_bucket_view=config.model_size == "1.2b")

    runtime.checked("run contract", lambda: write_or_validate_run_contract(
            run_root / "RUN_CONTRACT.json",
            {
                "schema_version": 1,
                "created_at_utc": utc_now(),
                "framework": "pytorch",
                "distributed_backend": ("nccl" if device.type == "cuda" else "gloo") if world_size > 1 else "none",
                "single_node_only": ident["nnodes"] == 1,
                "identity": ident,
                "nnodes": ident["nnodes"],
                "gpus_per_node": ident["gpus_per_node"],
                "variant": args.variant,
                "model_size": args.model_size,
                "mode": args.mode,
                "stage_policy": ident["stage_policy"],
                "world_size": world_size,
                "global_batch_size": config.global_batch_size,
                "micro_batch_size": args.micro_batch_size,
                "gradient_accumulation_steps": accumulation_steps,
                "gradient_weighting": "world_size * real_local_samples / global_batch_size",
                "last_microstep_real_samples": config.global_batch_size - (accumulation_steps - 1) * denominator,
                "save_interval": args.save_interval,
                "log_interval": args.log_interval,
                "initialization": "same_run_resume" if resume_path else "random_from_model_config",
                "resume_from": str(resume_path) if resume_path else None,
                "historical_or_external_checkpoint_allowed": False,
                "data_manifest": str(args.data_manifest.resolve()),
                "total_steps": config.total_steps,
                "full_schedule_steps": config.full_total_steps,
                "warmup_steps": config.warmup_steps,
                "max_grad_norm": config.max_grad_norm,
                "optimizer_foreach": False if config.model_size == "1.2b" else None,
                "ddp_gradient_as_bucket_view": config.model_size == "1.2b",
                "precision": args.precision,
                "parameters": count_parameters(model.module if isinstance(model, DistributedDataParallel) else model),
                "core_parameters": core_parameter_count(config.model),
                "vertikv_added_parameters": (
                    vertikv_added_parameter_count(config.model) if args.variant == "vertikv" else 0
                ),
            },
        ) if is_primary else None)

    metrics_path = run_root / "metrics.jsonl"
    # A crash after checkpoint save but before evaluation must retry the same
    # milestone before any later optimizer update; the saved RNG is restored.
    if monitor is not None and completed_steps:
        monitor.after_update(completed_steps, model)
    session_id = uuid.uuid4().hex
    performance_records = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    loop_started = time.perf_counter()
    startup_seconds = loop_started - invocation_started
    optimizer.zero_grad(set_to_none=True)
    autocast_enabled = args.precision == "bf16" and device.type == "cuda"
    for step in range(completed_steps, config.total_steps):
        step_started = time.perf_counter()
        lr = learning_rate(config, step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        accumulated_loss = torch.zeros((), device=device)
        for micro_step in range(accumulation_steps):
            sample_ids, weight = microbatch_partition(step, micro_step, rank, world_size,
                args.micro_batch_size, config.global_batch_size)
            input_ids, labels, segment_ids = dataset.training_batch(sample_ids, device)
            synchronize = micro_step == accumulation_steps - 1
            sync_context = (
                contextlib.nullcontext()
                if synchronize or not isinstance(model, DistributedDataParallel)
                else model.no_sync()
            )
            with sync_context:
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=autocast_enabled,
                ):
                    output = model(input_ids, labels, segment_ids=segment_ids)
                    if output.loss is None:
                        raise RuntimeError("model did not return a training loss")
                    loss = output.loss * weight
                loss.backward()
            accumulated_loss += output.loss.detach() * weight
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        completed = step + 1
        mean_loss = accumulated_loss
        if world_size > 1:
            dist.all_reduce(mean_loss, op=dist.ReduceOp.SUM)
            mean_loss /= world_size
        from .milestones import validate_finite_update
        validate_finite_update(mean_loss, grad_norm, completed)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss_value = float(mean_loss.cpu())
        # mean_loss.cpu() above waits for CUDA and the DDP loss reduction.
        train_seconds = time.perf_counter() - step_started
        if is_primary and (completed % args.log_interval == 0 or completed == config.total_steps):
            record = {
                "time_utc": utc_now(),
                "step": completed,
                "total_steps": config.total_steps,
                "loss": loss_value,
                "learning_rate": lr,
                "grad_norm": float(grad_norm.detach().float().cpu()),
                "train_seconds": train_seconds,
                "tokens_per_second": config.global_batch_size * config.model.sequence_length / train_seconds,
            }
            with metrics_path.open("a") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            print(json.dumps(record, sort_keys=True), flush=True)
        should_save = (completed % args.save_interval == 0 or completed == config.total_steps
                       or (monitor is not None and monitor.requires_checkpoint(completed)))
        save_started = time.perf_counter()
        if should_save:
            rank_states = runtime.gather({
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state(),
            })
            runtime.checked("checkpoint save", lambda: save_checkpoint(
                run_root, step=completed, model=model, optimizer=optimizer, config=config,
                identity=ident, rank_rng_states=rank_states,
            ) if is_primary else None)
            runtime.barrier()
        checkpoint_seconds = time.perf_counter() - save_started if should_save else 0.0
        evaluation_started = time.perf_counter()
        if monitor is not None:
            # Release the final training output tensors before inference. The
            # optimizer and model stay in memory; no extra model is allocated.
            del output, loss, input_ids, labels, segment_ids
            monitor.after_update(completed, model)
        if is_primary:
            performance = {
                "session_id": session_id, "step": completed,
                "tokens": config.global_batch_size * config.model.sequence_length,
                "train_seconds": train_seconds,
                "checkpoint_seconds": checkpoint_seconds,
                "milestone_evaluation_seconds": time.perf_counter() - evaluation_started if monitor is not None else 0.0,
            }
            performance_records.append(performance)
            with (run_root / "efficiency.jsonl").open("a") as stream:
                stream.write(json.dumps(performance, sort_keys=True) + "\n")

    loop_seconds = time.perf_counter() - loop_started
    memory = torch.tensor([
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
    ], dtype=torch.int64, device=device)
    if world_size > 1:
        dist.all_reduce(memory, op=dist.ReduceOp.MAX)
    if is_primary:
        efficiency = summarize(performance_records, world_size=world_size,
                               startup_seconds=startup_seconds, loop_seconds=loop_seconds)
        efficiency.update({
            "session_id": session_id, "start_step": completed_steps + 1,
            "end_step": config.total_steps, "peak_allocated_bytes_max_rank": int(memory[0]),
            "peak_reserved_bytes_max_rank": int(memory[1]),
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "precision": args.precision, "variant": args.variant, "model_size": args.model_size,
            "milestone_evaluation_seconds": sum(r.get('milestone_evaluation_seconds', 0.) for r in performance_records),
            "nnodes": ident["nnodes"], "gpus_per_node": ident["gpus_per_node"],
            "timing": "rank0 wall time through synchronized loss; checkpoint save and barrier measured separately",
        })
        atomic_json(run_root / "efficiency_sessions" / f"{session_id}.json", efficiency)
        atomic_json(run_root / "EFFICIENCY.json", efficiency)
        atomic_json(
            run_root / "SUCCESS.json",
            {
                "schema_version": 1,
                "state": "TRAINING_RETURNED_SUCCESS",
                "identity": ident,
                "completed_at_utc": utc_now(),
                "variant": args.variant,
                "model_size": args.model_size,
                "mode": args.mode,
                "step": completed_steps if config.total_steps == 0 else config.total_steps,
                "checkpoint": str(checkpoint_directory(run_root, config.total_steps)),
            },
        )
    if world_size > 1:
        dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
