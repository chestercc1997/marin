#!/usr/bin/env python3
"""Audit and summarize the completed VertiKV 300M training/evaluation run."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path, checkpoint_path

import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
from pathlib import Path


MARIN = repo_path('')
METHOD = checkpoint_path('official_1x_v100_bf16/vertikv_ours')
ANALYSIS = MARIN / "training/analysis/downstream_crosscheck/vertikv_300m_incremental"
TRAIN_LOG = METHOD / "logs/300m_all-32gpu_full.log"
PAPER = METHOD / "eval_paper/300m_step11520"
CORE = METHOD / "eval_marin_core/300m_step11520"
PALOMA = ANALYSIS / "results/vertikv_300m_paloma_c4_en.json"
COMPUTE = ANALYSIS / "results/training_compute_audit.json"
BASELINE_WEIGHTS = Path(
    str(checkpoint_path('baselines/OptimizerStudy/adamw_300m_1/model.safetensors'))
)
BASELINE_WEIGHTS_SHA256 = "66ddabb5396bd2db4874b078bd4494253b5da633d9d628f77f77a6fa73344101"
BASELINE_REVISION = "56acfe1d5d42c406b3822b6616188e57685b6e1d"
FULL_STEPS = 11520
TRAINING_TOKENS = 6039797760
WORLD_SIZE = 32
PAPER_FAMILIES = {
    "piqa", "hellaswag", "winogrande", "openbookqa", "sciq",
    "arc_easy", "commonsense_qa", "social_iqa", "mmlu", "arithmetic",
}
CORE_TASKS = {
    "marin_agieval_lsat_ar_3shot", "marin_arc_easy_10shot",
    "marin_arc_challenge_10shot", "marin_boolq_10shot",
    "marin_commonsense_qa_10shot", "marin_copa_0shot",
    "marin_hellaswag_0shot", "marin_hellaswag_10shot",
    "marin_lambada_openai_0shot", "marin_openbookqa_0shot",
    "marin_piqa_10shot", "marin_wsc273_0shot", "marin_winogrande_0shot",
}
FIGURE_STEMS = (
    "01_official_task_scores_plus_candidate",
    "02_score_minus_official_plus_candidate",
    "03_loss_scaling_plus_candidate",
    "04_downstream_crosscheck_plus_candidate",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_json(path: Path) -> dict:
    require(path.is_file() and path.stat().st_size > 0, f"required JSON is missing: {path}")
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_iso(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def audit_stage(stage: str, step: int) -> dict:
    root = METHOD / f"300m/{stage}"
    metadata = load_json(root / f"step-{step}/metadata.json")
    require(metadata.get("step") == step, f"{stage} checkpoint step mismatch: {metadata}")
    require(metadata.get("is_temporary") is False, f"{stage} checkpoint is temporary: {metadata}")
    contract = load_json(root / "RUN_CONTRACT.json")
    expected_execution = step
    require(contract.get("model") == "300m", f"{stage} model contract mismatch")
    require(contract.get("architecture") == "vertikv_ours", f"{stage} architecture mismatch")
    require(contract.get("precision") == "bf16", f"{stage} precision mismatch")
    require(contract.get("attention_backend") == "vanilla", f"{stage} attention mismatch")
    require(contract.get("execution_steps") == expected_execution, f"{stage} execution step mismatch")
    require(contract.get("optimizer_schedule_train_steps") == FULL_STEPS, f"{stage} schedule mismatch")
    require(contract.get("official_optimizer_warmup_steps") == 2000, f"{stage} warmup mismatch")
    require(contract.get("global_batch_sequences") == 128, f"{stage} global batch mismatch")
    require(contract.get("gradient_accumulation_steps") == 4, f"{stage} accumulation mismatch")
    require(contract.get("baseline_checkpoint_revision") == BASELINE_REVISION, f"{stage} revision mismatch")
    require(
        contract.get("baseline_checkpoint_weights_sha256") == BASELINE_WEIGHTS_SHA256,
        f"{stage} baseline weight hash mismatch",
    )
    return {"checkpoint_metadata": metadata, "run_contract": contract}


def audit_full_log() -> dict:
    require(TRAIN_LOG.is_file(), f"full training log is missing: {TRAIN_LOG}")
    lines = TRAIN_LOG.read_text(errors="replace").splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith("started_at_utc=")]
    require(starts, "full log has no start marker")
    # A recovered run can finish in a short, loss-free final attempt.  Locate
    # the beginning of the checkpoint lineage that ultimately completed: the
    # most recent loss-bearing attempt that did not itself resume a checkpoint.
    # This excludes abandoned fresh starts while retaining all later resumed
    # attempts and their loss observations.
    attempt_ranges = [
        (start, starts[index + 1] if index + 1 < len(starts) else len(lines))
        for index, start in enumerate(starts)
    ]
    fresh_loss_starts = []
    for start, end in attempt_ranges:
        attempt = lines[start:end]
        has_loss = any(re.search(r"postfix:loss=[0-9.eE+-]+", line) for line in attempt)
        resumed = any("Resuming training from step " in line for line in attempt)
        if has_loss and not resumed:
            fresh_loss_starts.append(start)
    require(fresh_loss_starts, "full log has no fresh loss-bearing training attempt")
    lineage_start = fresh_loss_starts[-1]
    segment = lines[lineage_start:]
    start_match = re.fullmatch(
        r"started_at_utc=(\S+)(?: guardian_attempt=\d+)?",
        segment[0],
    )
    require(start_match is not None, f"invalid full log start marker: {segment[0]}")
    started = start_match.group(1)
    terminals = [line for line in segment if line.startswith("finished_at_utc=")]
    require(terminals, "full log has no terminal marker")
    terminal = terminals[-1]
    match = re.fullmatch(
        r"finished_at_utc=(\S+) exit_status=(\d+)(?: guardian_attempt=\d+)?",
        terminal,
    )
    require(match is not None and match.group(2) == "0", f"full log failed: {terminal}")
    finished = match.group(1)
    wall_seconds = (parse_iso(finished) - parse_iso(started)).total_seconds()
    require(wall_seconds > 0, f"invalid full wall duration: {wall_seconds}")
    losses = [
        float(value)
        for line in segment
        for value in re.findall(r"postfix:loss=([0-9.eE+-]+)", line)
    ]
    require(losses and all(math.isfinite(value) for value in losses), "full log has no finite loss")
    require(max(losses) <= 20 and losses[-1] <= 12, "full loss violates numerical gate")
    return {
        "started_at_utc": started,
        "finished_at_utc": finished,
        "wall_seconds_including_gates_compile_and_checkpoint": wall_seconds,
        "wall_hours_including_gates_compile_and_checkpoint": wall_seconds / 3600,
        "aggregate_gpu_hours": wall_seconds * WORLD_SIZE / 3600,
        "end_to_end_tokens_per_second": TRAINING_TOKENS / wall_seconds,
        "logged_loss_observation_count": len(losses),
        "first_logged_loss": losses[0],
        "final_logged_loss": losses[-1],
        "minimum_logged_loss": min(losses),
        "maximum_logged_loss": max(losses),
        "checkpoint_lineage_attempt_count": sum(start >= lineage_start for start in starts),
    }


def finite_scores(rows: list[dict], key: str) -> None:
    require(rows, "score list is empty")
    require(
        all(isinstance(row.get(key), (int, float)) and math.isfinite(row[key]) for row in rows),
        f"non-finite {key} in score list",
    )


def audit_evaluations() -> dict:
    paper = load_json(PAPER / "summary.json")
    require((PAPER / "COMPLETE").is_file(), "paper evaluation COMPLETE marker is missing")
    require(paper.get("state") == "COMPLETE", "paper evaluation is not complete")
    require(paper.get("family_count") == 10, "paper family count mismatch")
    paper_rows = paper.get("families", [])
    require({row.get("family") for row in paper_rows} == PAPER_FAMILIES, "paper family set mismatch")
    finite_scores(paper_rows, "score")

    core = load_json(CORE / "summary.json")
    require((CORE / "COMPLETE").is_file(), "CORE evaluation COMPLETE marker is missing")
    require(core.get("state") == "COMPLETE", "CORE evaluation is not complete")
    require(core.get("task_count") == 13, "CORE task count mismatch")
    core_rows = core.get("tasks", [])
    require({row.get("task") for row in core_rows} == CORE_TASKS, "CORE task set mismatch")
    finite_scores(core_rows, "score")

    paloma = load_json(PALOMA)
    require(paloma.get("state") == "COMPLETE", "Paloma evaluation is not full/complete")
    require(paloma.get("model") == "300m" and paloma.get("checkpoint_step") == FULL_STEPS, "Paloma checkpoint mismatch")
    paloma_loss = paloma.get("paloma_c4_en_loss")
    require(isinstance(paloma_loss, (int, float)) and 0 < paloma_loss < 20, "Paloma loss is invalid")
    return {"paper": paper, "core": core, "paloma": paloma}


def audit_figures_and_compute() -> dict:
    compute = load_json(COMPUTE)
    require(compute.get("baseline_300m", {}).get("training_tokens") == TRAINING_TOKENS, "compute token mismatch")
    coordinate = compute.get("plot_coordinate", {})
    require(
        math.isclose(coordinate.get("compute_pflop_days", 0), 0.2273859656651815, rel_tol=0, abs_tol=1e-15),
        "VertiKV compute coordinate mismatch",
    )
    figures = []
    for stem in FIGURE_STEMS:
        for suffix in ("png", "pdf"):
            path = ANALYSIS / f"figures/{stem}.{suffix}"
            require(path.is_file() and path.stat().st_size > 10_000, f"figure is missing/empty: {path}")
            figures.append({"path": str(path), "bytes": path.stat().st_size})
    metadata = load_json(ANALYSIS / "figures/run_metadata.json")
    require(metadata.get("candidate_label") == "VertiKV 300M", "figure candidate label mismatch")
    require(metadata.get("candidate_scale_millions") == 300, "figure candidate scale mismatch")
    require(
        metadata.get("candidate_paloma_c4_en_loss") is not None,
        "figure Paloma loss is absent",
    )
    scores_path = ANALYSIS / "figures/candidate_incremental_values.csv"
    require(scores_path.is_file(), "candidate incremental score CSV is missing")
    with scores_path.open(newline="") as stream:
        score_rows = list(csv.DictReader(stream))
    require(len(score_rows) == 10, "candidate shared-task score count mismatch")
    return {"compute": compute, "figure_metadata": metadata, "figures": figures}


def write_outputs(audit: dict) -> None:
    destination = ANALYSIS / "results/completion_audit.json"
    temporary = destination.with_suffix(".json.partial")
    temporary.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, destination)

    training = audit["training"]
    evaluations = audit["evaluations"]
    figures = audit["figures_and_compute"]
    candidate_macro = figures["figure_metadata"]["candidate_shared10_macro_percent"]
    baseline_macro = 48.91
    paloma_loss = evaluations["paloma"]["paloma_c4_en_loss"]
    baseline_paloma = 3.2560
    delta_macro = candidate_macro - baseline_macro
    delta_paloma = paloma_loss - baseline_paloma
    report = f"""# VertiKV 300M experiment summary

- Configuration: Marin 300M AdamW 1x contract, 6,039,797,760 tokens, BF16, vanilla attention, 4 nodes / 32×V100, 11,520 steps.
- Training: final logged loss `{training['final_logged_loss']:.4f}`; end-to-end wall time `{training['wall_hours_including_gates_compile_and_checkpoint']:.2f} h` (includes gates, compilation and final checkpoint), throughput `{training['end_to_end_tokens_per_second']:.0f} tokens/s`.
- Downstream: shared 10-task macro `{candidate_macro:.2f}%`, versus baseline reproduction `{baseline_macro:.2f}%` (`{delta_macro:+.2f}` percentage points); all 10 paper families and all 13 Marin CORE entries completed.
- Paloma C4-en: loss `{paloma_loss:.4f}`, versus baseline reproduction `{baseline_paloma:.4f}` (`{delta_paloma:+.4f}`, lower is better).
- Compute proxy: `0.2273859657` PFLOP-days versus baseline `0.2265000000`, a `+0.3912%` parameter-token increase at identical token count. This is a plot proxy, not measured V100 hardware FLOPs.

Conclusion: VertiKV 300M should be judged from the paired downstream and Paloma deltas above; the method adds only 0.39% to the same-token parameter-based compute proxy. Wall-clock efficiency is reported separately because the V100 topology and kernels are not directly comparable to the earlier H800 baseline run.
"""
    report_path = ANALYSIS / "SUMMARY.md"
    report_temporary = report_path.with_suffix(".md.partial")
    report_temporary.write_text(report)
    os.replace(report_temporary, report_path)


def main() -> None:
    require(BASELINE_WEIGHTS.is_file(), f"baseline weights are missing: {BASELINE_WEIGHTS}")
    require(BASELINE_WEIGHTS.stat().st_size == 1_996_197_056, "baseline weights size mismatch")
    require(sha256(BASELINE_WEIGHTS) == BASELINE_WEIGHTS_SHA256, "baseline weights SHA-256 mismatch")
    stages = {
        "smoke10": audit_stage("smoke10", 10),
        "smoke100": audit_stage("smoke100", 100),
        "full": audit_stage("full", FULL_STEPS),
    }
    audit = {
        "schema_version": 1,
        "state": "COMPLETE",
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "baseline_asset": {
            "path": str(BASELINE_WEIGHTS),
            "revision": BASELINE_REVISION,
            "sha256": BASELINE_WEIGHTS_SHA256,
            "size_bytes": BASELINE_WEIGHTS.stat().st_size,
        },
        "stages": stages,
        "training": audit_full_log(),
        "evaluations": audit_evaluations(),
        "figures_and_compute": audit_figures_and_compute(),
    }
    write_outputs(audit)
    print(json.dumps({
        "state": "COMPLETE",
        "audit": str(ANALYSIS / "results/completion_audit.json"),
        "summary": str(ANALYSIS / "SUMMARY.md"),
    }, indent=2))


if __name__ == "__main__":
    main()
