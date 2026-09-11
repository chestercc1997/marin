#!/usr/bin/env python3
"""GPU-free contract tests for the VertiKV 130M/300M/520M launcher."""

from __future__ import annotations

import argparse
import json
import tempfile
import sys
import unittest
from unittest import mock
from pathlib import Path


TOOL_DIR = Path(__file__).resolve().parent
ROOT = TOOL_DIR.parents[1]
sys.path.insert(0, str(TOOL_DIR))
sys.path.insert(0, str(ROOT))

import run_vertikv_ours_v100_ray32 as launcher  # noqa: E402


class VertiKVLauncherContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest, cls.validation = launcher.core._load_and_validate_manifest(
            launcher.core.DEFAULT_MANIFEST, allow_example=False
        )

    def _args(self, model: str, stage: str = "smoke10", scope: str = "k39-1gpu"):
        return argparse.Namespace(
            model=model,
            manifest=launcher.core.DEFAULT_MANIFEST,
            stage=stage,
            scope=scope,
            precision="fp16",
            attention_backend="vanilla",
            flash_block_size=512,
            ray_address="auto",
            placement_timeout=300,
            checkpoint_wait_seconds=3600,
            first_step_timeout_seconds=900,
            execute=False,
            confirm_full_run=False,
            direct_32gpu=scope == "all-32gpu",
            collective_mib=256,
            collective_warmup=2,
            collective_iterations=5,
            checkpoint_probe_mib=16,
            allow_example=False,
        )

    def test_method_contract_matches_paper_formula_and_scales(self) -> None:
        contract = json.loads((ROOT / launcher.METHOD_CONTRACT_REL).read_text())
        self.assertEqual(contract["user_name"], "method E / Ours")
        self.assertEqual(contract["architecture"]["ordering"], "write before read")
        self.assertEqual(contract["marin_scales"]["130m"]["added_parameters"], 525376)
        self.assertEqual(contract["marin_scales"]["300m"]["added_parameters"], 1181248)
        self.assertEqual(contract["marin_scales"]["520m"]["added_parameters"], 2099264)

    def test_model_specific_paths_and_full_steps(self) -> None:
        for model, steps in (("130m", 5120), ("300m", 11520), ("520m", 10240)):
            with self.subTest(model=model):
                launcher._install_model_bindings(ROOT, model)
                args = self._args(model, stage="full", scope="all-32gpu")
                plan = launcher.core._plan(self.manifest, self.validation, args)
                self.assertEqual(plan["model"], model)
                self.assertEqual(plan["architecture"], launcher.ARCHITECTURE)
                self.assertEqual(plan["steps"], steps)
                self.assertEqual(plan["world_size"], 32)
                self.assertEqual(
                    plan["global_batch_sequences"], 256 if model == "520m" else 128
                )
                self.assertEqual(
                    plan["gradient_accumulation_steps"], 8 if model == "520m" else 4
                )
                self.assertEqual(plan["worker_plugin"]["kwargs"]["model"], model)
                expected_runtime_env = (
                    {"XLA_PYTHON_CLIENT_ALLOCATOR": launcher.GPU_ALLOCATOR_520M}
                    if model == "520m"
                    else {}
                )
                self.assertEqual(
                    plan["worker_plugin"]["runtime_env_vars"], expected_runtime_env
                )
                self.assertIn(f"/vertikv_ours/{model}/full", plan["checkpoint_path"])

    def test_520m_allocator_is_plugin_scoped_and_baseline_plan_is_unchanged(self) -> None:
        launcher._install_model_bindings(ROOT, "520m")
        args = self._args("520m", stage="full", scope="all-32gpu")
        plan = launcher.core._plan(self.manifest, self.validation, args)
        plugin_env = launcher.core._worker_plugin_runtime_environment(plan["worker_plugin"])
        self.assertEqual(
            plugin_env, {"XLA_PYTHON_CLIENT_ALLOCATOR": "cuda_async"}
        )

        baseline_plan = launcher._ORIGINAL_PLAN(self.manifest, self.validation, args)
        self.assertNotIn("worker_plugin", baseline_plan)
        self.assertEqual(
            launcher.core._worker_plugin_runtime_environment(
                baseline_plan.get("worker_plugin")
            ),
            {},
        )

    def test_worker_probe_binds_520m_allocator_expectation(self) -> None:
        rank_spec = self.validation["rank_map"][0]
        with mock.patch.object(
            launcher, "_probe_worker_with_method", return_value={"state": "READY"}
        ) as probe:
            result = launcher.worker_probe(
                rank_spec,
                self.manifest,
                require_training_paths=True,
                model="520m",
            )
        self.assertEqual(result, {"state": "READY"})
        self.assertEqual(probe.call_args.kwargs["expected_gpu_allocator"], "cuda_async")

    def test_training_gate_binds_sources_and_new_authorization(self) -> None:
        # Supply a local shape/weight fixture instead of depending on the
        # original machine's downloaded 130M checkpoint. Only the weight hash
        # is mocked; the method, authorization and source files remain real.
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory)
            (baseline / 'config.json').write_text(json.dumps({
                'hidden_size': 512, 'num_hidden_layers': 32,
                'num_attention_heads': 8, 'num_key_value_heads': 8,
            }))
            weights = baseline / 'model.safetensors'
            with weights.open('wb') as stream:
                stream.truncate(100_000_000)
            original_hash = launcher.core._sha256_file
            record = dict(launcher.BASELINE_CHECKPOINTS['130m'], path=str(baseline))
            with mock.patch.object(launcher, '_ORIGINAL_REQUIRE_TRAINING_GATES',
                                   return_value={'baseline': 'ready'}), \
                    mock.patch.dict(launcher.BASELINE_CHECKPOINTS, {'130m': record}), \
                    mock.patch.object(launcher.core, '_sha256_file', side_effect=lambda path:
                                      record['weights_sha256'] if path == weights else original_hash(path)):
                hashes = launcher._require_training_gates_for_model(ROOT, model="130m")
        self.assertEqual(hashes["baseline"], "ready")
        self.assertEqual(set(hashes["vertikv_source_sha256"]), {str(p) for p in launcher.METHOD_SOURCE_RELS})
        self.assertIn("vertikv_method_contract_sha256", hashes)

    def test_expected_contract_separates_model_identity(self) -> None:
        launcher._install_model_bindings(ROOT, "300m")
        args = self._args("300m")
        plan = launcher.core._plan(self.manifest, self.validation, args)
        expected = launcher.core._expected_training_run_contract(
            self.manifest, self.validation, plan, args, {"test": "hash"}
        )
        self.assertEqual(expected["model"], "300m")
        self.assertEqual(expected["run_id"], "vertikv-ours-300m-v100-k39-1gpu-smoke10")
        self.assertEqual(expected["initialization"], "random_from_marin_baseline_model_config")
        self.assertFalse(expected["backbone_frozen"])
        self.assertEqual(expected["backbone_peak_learning_rate"], 0.008)
        self.assertEqual(expected["optimizer_reference_peak_learning_rate"], 0.008)
        self.assertEqual(expected["trainable_parameter_scope"], "all_model_parameters")
        self.assertEqual(expected["effective_optimizer_warmup_steps"], 2000)
        self.assertEqual(expected["optimizer_schedule_train_steps"], 11520)
        self.assertEqual(expected["baseline_checkpoint_repo"], "OptimizerStudy/adamw_300m_1")
        self.assertEqual(
            expected["baseline_checkpoint_revision"],
            "56acfe1d5d42c406b3822b6616188e57685b6e1d",
        )
        self.assertEqual(
            expected["baseline_checkpoint_weights_sha256"],
            "66ddabb5396bd2db4874b078bd4494253b5da633d9d628f77f77a6fa73344101",
        )
        self.assertEqual(expected["gate_projection_peak_learning_rate"], 0.008)
        self.assertEqual(expected["retention_logit_peak_learning_rate"], 0.008)
        self.assertEqual(expected["gate_projection_lr_multiplier"], 1.0)
        self.assertEqual(expected["retention_logit_lr_multiplier"], 1.0)
        self.assertFalse(expected["direct_32gpu"])

        args.stage = "full"
        args.scope = "all-32gpu"
        args.direct_32gpu = True
        plan = launcher.core._plan(self.manifest, self.validation, args)
        expected = launcher.core._expected_training_run_contract(
            self.manifest, self.validation, plan, args, {"test": "hash"}
        )
        self.assertIsNone(expected["checkpoint_save_interval_minutes"])
        self.assertEqual(expected["checkpoint_keep_every_steps"], 500)
        self.assertEqual(launcher.core._checkpoint_every("full"), 500)
        self.assertIsNone(launcher._method_checkpoint_save_interval("full"))
        self.assertEqual(
            launcher._method_checkpoint_save_interval("smoke100"),
            launcher.dt.timedelta(minutes=15),
        )

        args.model = "520m"
        launcher._install_model_bindings(ROOT, "520m")
        plan = launcher.core._plan(self.manifest, self.validation, args)
        expected = launcher.core._expected_training_run_contract(
            self.manifest, self.validation, plan, args, {"test": "hash"}
        )
        self.assertEqual(expected["gpu_allocator"], "cuda_async")
        self.assertEqual(expected["parallelism"], {"data": 32, "fsdp": None, "tensor": 1})

    def test_direct_32gpu_keeps_only_32gpu_training_predecessors(self) -> None:
        launcher._install_model_bindings(ROOT, "130m")
        args = self._args("130m", stage="smoke10", scope="all-32gpu")
        with mock.patch.object(launcher.core, "_require_private_network_evidence", return_value=[]), mock.patch.object(
            launcher.core, "_latest_nontraining_evidence", return_value={"kind": "infra"}
        ), mock.patch.object(launcher.core, "_completed_training_evidence") as completed:
            evidence = launcher._require_stage_dependencies_for_model(
                self.manifest, self.validation, args
            )
        self.assertEqual(len(evidence), 3)
        completed.assert_not_called()

        args.stage = "full"
        with mock.patch.object(launcher.core, "_require_private_network_evidence", return_value=[]), mock.patch.object(
            launcher.core, "_latest_nontraining_evidence", return_value={"kind": "infra"}
        ), mock.patch.object(
            launcher.core, "_completed_training_evidence", side_effect=lambda *a: {"stage": a[3]}
        ) as completed:
            evidence = launcher._require_stage_dependencies_for_model(
                self.manifest, self.validation, args
            )
        self.assertEqual([item["stage"] for item in evidence[-2:]], ["smoke10", "smoke100"])
        self.assertEqual(completed.call_count, 2)

    def test_loss_gate_ignores_late_first_step_watchdog_diagnostics(self) -> None:
        log_text = "\n".join(
            (
                "Progress on:train 4.00it/100it postfix:loss=12.1",
                "Progress on:train 100it/100it postfix:loss=6.71",
                "MARIN_FIRST_STEP rank=0 event=completed state_step=1 loss=12.213804",
            )
        )
        self.assertEqual(launcher._training_progress_loss_values(log_text), [12.1, 6.71])


if __name__ == "__main__":
    unittest.main(verbosity=2)
