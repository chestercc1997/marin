#!/usr/bin/env python3
"""Local, GPU-free contract tests for the staged 32xV100 launcher."""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path


TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parents[1]
sys.path.insert(0, str(TOOL_DIR))

import run_official_1x_v100_ray32 as launcher  # noqa: E402
import refresh_training_data_gate as data_gate  # noqa: E402
import render_v100_infra_rollout as infra_rollout  # noqa: E402
import render_v100_network_commands as network_commands  # noqa: E402
import verify_v100_runtime_tree as runtime_verifier  # noqa: E402
import verify_v100_tokenized_replica as replica_verifier  # noqa: E402
from validate_v100_32gpu_cluster import EXPECTED_SLOTS, validate_manifest  # noqa: E402


EXAMPLE = REPO_ROOT / "training/configs/V100_32GPU_CLUSTER.example.json"


def _arguments(scope: str = "all-32gpu", stage: str = "smoke10") -> argparse.Namespace:
    return argparse.Namespace(
        manifest=EXAMPLE,
        execute=False,
        scope=scope,
        stage=stage,
        precision="fp16",
        attention_backend="jax_flash",
        flash_block_size=512,
        collective_mib=256,
        collective_warmup=2,
        collective_iterations=5,
        checkpoint_probe_mib=8,
    )


class TopologyAndPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = launcher.resolve_cluster_paths(json.loads(EXAMPLE.read_text()))
        cls.validation = validate_manifest(cls.manifest, allow_placeholders=True)

    def test_fixed_four_node_topology(self) -> None:
        self.assertEqual(self.validation["state"], "EXAMPLE_READY")
        allocation = {
            alias: sum(entry["alias"] == alias for entry in self.validation["rank_map"])
            for alias in EXPECTED_SLOTS
        }
        self.assertEqual(allocation, EXPECTED_SLOTS)
        self.assertEqual(len(self.validation["rank_map"]), 32)

    def test_training_authorization_matches_four_node_topology(self) -> None:
        authorization = json.loads((REPO_ROOT / launcher.AUTHORIZATION_REL).read_text())
        self.assertTrue(authorization["training_authorized"])
        self.assertFalse(authorization["model_evaluation_authorized"])
        self.assertEqual(authorization["scope"]["models"], ["130m"])
        self.assertEqual(authorization["scope"]["gpu_count"], 32)
        self.assertEqual(authorization["scope"]["node_gpu_allocation"], EXPECTED_SLOTS)

    def test_strict_validation_rejects_driver_placeholder(self) -> None:
        strict = validate_manifest(self.manifest, allow_placeholders=False)
        self.assertEqual(strict["state"], "ERROR")
        self.assertIn("environment.nvidia_driver_version is still a placeholder", strict["failures"])

    def test_duplicate_hostnames_require_explicit_flag(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["allow_duplicate_hostnames"] = False
        result = validate_manifest(manifest, allow_placeholders=True)
        self.assertEqual(result["state"], "ERROR")
        self.assertTrue(any(failure.startswith("duplicate hostname:") for failure in result["failures"]))

    def test_strict_manifest_requires_and_accepts_exact_runtime_driver(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["environment"]["nvidia_driver_version"] = "550.163.01"
        ready = validate_manifest(manifest, allow_placeholders=False)
        self.assertEqual(ready["state"], "READY", ready["failures"])
        manifest["environment"]["nvidia_driver_version"] = "550"
        failed = validate_manifest(manifest, allow_placeholders=False)
        self.assertIn(
            "environment.nvidia_driver_version must pin an exact x.y.z runtime version",
            failed["failures"],
        )

    def test_scope_batches_and_dense_process_ranks(self) -> None:
        expected = {
            "k39-1gpu": (1, 4),
            "k39-8gpu": (8, 32),
            "k39-k42-2gpu": (2, 8),
            "k39-k42-16gpu": (16, 64),
            "all-32gpu": (32, 128),
        }
        for scope, (world_size, batch) in expected.items():
            with self.subTest(scope=scope):
                plan = launcher._plan(self.manifest, self.validation, _arguments(scope))
                self.assertEqual(plan["world_size"], world_size)
                self.assertEqual(plan["global_batch_sequences"], batch)
                self.assertEqual(plan["gradient_accumulation_steps"], 4)
                self.assertEqual([bundle["rank"] for bundle in plan["bundles"]], list(range(world_size)))

    def test_smoke_warmup_is_bounded_but_full_run_keeps_official_value(self) -> None:
        self.assertEqual(launcher._effective_optimizer_warmup_steps(10, 2000), 5)
        self.assertEqual(launcher._effective_optimizer_warmup_steps(100, 2000), 50)
        self.assertEqual(launcher._effective_optimizer_warmup_steps(5120, 2000), 2000)
        with self.assertRaisesRegex(ValueError, "at least 2 steps"):
            launcher._effective_optimizer_warmup_steps(1, 2000)

    def test_strict_bf16_probe_keeps_official_warmup(self) -> None:
        args = _arguments(stage="strict100")
        args.precision = "bf16"
        plan = launcher._plan(self.manifest, self.validation, args)
        contract = launcher._expected_training_run_contract(
            self.manifest,
            self.validation,
            plan,
            args,
            {"data_gate_sha256": "a" * 64},
        )
        self.assertEqual(plan["steps"], 100)
        self.assertEqual(plan["precision"], "bf16")
        self.assertEqual(contract["execution_steps"], 100)
        self.assertEqual(contract["optimizer_schedule_steps"], 5120)
        self.assertEqual(contract["effective_optimizer_warmup_steps"], 2000)
        self.assertEqual(contract["checkpoint_every_steps"], 100)

    def test_strict1280_bf16_prefix_keeps_official_schedule(self) -> None:
        args = _arguments(stage="strict1280")
        args.precision = "bf16"
        plan = launcher._plan(self.manifest, self.validation, args)
        contract = launcher._expected_training_run_contract(
            self.manifest,
            self.validation,
            plan,
            args,
            {"data_gate_sha256": "a" * 64},
        )
        self.assertEqual(plan["steps"], 1280)
        self.assertEqual(plan["precision"], "bf16")
        self.assertEqual(contract["execution_steps"], 1280)
        self.assertEqual(contract["optimizer_schedule_steps"], 5120)
        self.assertEqual(contract["effective_optimizer_warmup_steps"], 2000)
        self.assertEqual(contract["checkpoint_every_steps"], 256)

    def test_fixed_schedule_optimizer_ignores_short_execution_horizon(self) -> None:
        class Delegate:
            def build(self, steps):
                return ("built", steps)

        optimizer = launcher._FixedScheduleOptimizerConfig(Delegate(), schedule_steps=5120)
        self.assertEqual(optimizer.build(100), ("built", 5120))


class OfflineTrainingEnvironmentTests(unittest.TestCase):
    def test_worker_configures_jax_environment_before_plugin_import(self) -> None:
        source = Path(launcher.__file__).read_text()
        worker_init = source.index("class V100Worker:")
        configure = source.index(
            "_configure_worker_environment(rank_spec, cluster_manifest)", worker_init
        )
        plugin_import = source.index("importlib.import_module(module_name)", worker_init)
        self.assertLess(configure, plugin_import)

    def test_worker_forces_hugging_face_offline(self) -> None:
        manifest = launcher.resolve_cluster_paths(json.loads(EXAMPLE.read_text()))
        rank_spec = {"rank": 0, "global_rank": 0}
        keys = (
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_DATASETS_OFFLINE",
            "JAX_COMPILATION_CACHE_DIR",
        )
        previous = {key: os.environ.get(key) for key in keys}
        try:
            launcher._configure_worker_environment(rank_spec, manifest)
            offline_keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
            self.assertEqual(
                {key: os.environ.get(key) for key in offline_keys},
                {key: "1" for key in offline_keys},
            )
            self.assertEqual(os.environ.get("JAX_PLATFORMS"), "cuda,cpu")
            cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR")
            self.assertIsNotNone(cache_dir)
            self.assertTrue(cache_dir.endswith("/v100-jax-0.5.2/global-rank-00"))
            launcher._configure_worker_environment({"rank": 1, "global_rank": 17}, manifest)
            self.assertTrue(
                os.environ["JAX_COMPILATION_CACHE_DIR"].endswith(
                    "/v100-jax-0.5.2/global-rank-17"
                )
            )
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_launcher_pins_model_converter_to_local_tokenizer(self) -> None:
        source = Path(launcher.__file__).read_text()
        self.assertIn("reference_checkpoint=None", source)
        self.assertIn("tokenizer=str(tokenizer)", source)

    def test_training_attempt_cache_is_isolated_by_launch_and_rank(self) -> None:
        manifest = launcher.resolve_cluster_paths(json.loads(EXAMPLE.read_text()))
        path = launcher._configure_training_attempt_environment(
            {"rank": 3, "global_rank": 17},
            manifest,
            {"launch_id": "smoke100-1234-5678"},
        )
        self.assertTrue(
            str(path).endswith(
                "/v100-jax-0.5.2/launches/smoke100-1234-5678/global-rank-17"
            )
        )
        self.assertEqual(os.environ["JAX_COMPILATION_CACHE_DIR"], str(path))
        self.assertEqual(os.environ["JAX_TRACEBACK_FILTERING"], "off")
        with self.assertRaisesRegex(RuntimeError, "invalid training launch ID"):
            launcher._configure_training_attempt_environment(
                {"rank": 0, "global_rank": 0}, manifest, {"launch_id": "../escape"}
            )

    def test_ray_runtime_environment_is_unique_before_jax_import(self) -> None:
        manifest = launcher.resolve_cluster_paths(json.loads(EXAMPLE.read_text()))
        rank0 = launcher._worker_runtime_environment(
            {"rank": 0, "global_rank": 0}, manifest, "full-1234-5678"
        )
        rank1 = launcher._worker_runtime_environment(
            {"rank": 1, "global_rank": 1}, manifest, "full-1234-5678"
        )
        self.assertNotEqual(
            rank0["JAX_COMPILATION_CACHE_DIR"], rank1["JAX_COMPILATION_CACHE_DIR"]
        )
        self.assertIn("/launches/full-1234-5678/global-rank-00", rank0["JAX_COMPILATION_CACHE_DIR"])
        self.assertEqual(rank0["JAX_PLATFORMS"], "cuda,cpu")
        self.assertEqual(rank0["XLA_PYTHON_CLIENT_MEM_FRACTION"], "0.98")
        self.assertEqual(rank0["NCCL_SOCKET_IFNAME"], "eth0")


class ResumeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = launcher.resolve_cluster_paths(json.loads(EXAMPLE.read_text()))
        cls.validation = validate_manifest(cls.manifest, allow_placeholders=True)
        cls.args = _arguments()
        cls.plan = launcher._plan(cls.manifest, cls.validation, cls.args)
        cls.contract = launcher._expected_training_run_contract(
            cls.manifest,
            cls.validation,
            cls.plan,
            cls.args,
            {"data_gate_sha256": "a" * 64},
        )

    @staticmethod
    def _write_checkpoint(root: Path, step: int) -> None:
        path = root / f"step-{step}"
        path.mkdir(parents=True)
        (path / "metadata.json").write_text(
            json.dumps(
                {
                    "step": step,
                    "timestamp": f"2026-08-20T00:00:{step % 60:02d}",
                    "is_temporary": False,
                }
            )
            + "\n"
        )

    def test_run_contract_create_match_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            created = launcher._ensure_training_run_contract(root, self.contract)
            self.assertEqual(created["state"], "CREATED")
            matched = launcher._ensure_training_run_contract(root, self.contract)
            self.assertEqual(matched["state"], "MATCHED_EXISTING")
            changed = copy.deepcopy(self.contract)
            changed["flash_block_size"] = 1024
            with self.assertRaisesRegex(RuntimeError, "training run contract mismatch"):
                launcher._ensure_training_run_contract(root, changed)

    def test_checkpoint_hook_waits_for_async_commit(self) -> None:
        events = []

        class Delegate:
            _last_save_step = 0

            def on_step(self, info, force=False):
                events.append(("on_step", info.step, force))
                self._last_save_step = info.step

            def wait_until_finished(self):
                events.append(("wait",))

        hook = launcher._WaitAfterCheckpointHook(Delegate())
        info = type("Info", (), {"state": "state-at-10", "next_step": 10})()
        hook.on_step(info, force=False)
        hook.on_step(info, force=True)
        self.assertEqual(
            events,
            [("on_step", 10, False), ("wait",), ("on_step", 10, False), ("wait",)],
        )

    def test_checkpoint_hook_force_saves_configured_final_step(self) -> None:
        events = []

        class Delegate:
            _last_save_step = 0

            def on_step(self, info, force=False):
                events.append(("on_step", info.step, force))
                self._last_save_step = info.step

            def wait_until_finished(self):
                events.append(("wait",))

        hook = launcher._WaitAfterCheckpointHook(Delegate(), final_step=10)
        info = type("Info", (), {"state": "state-at-10", "next_step": 10})()
        # This models Levanter's LambdaCallback, which drops Trainer.train's
        # force flag and invokes the bound checkpoint method without it.
        hook.on_step(info)
        self.assertEqual(events, [("on_step", 10, True), ("wait",)])

    def test_checkpoint_steps_are_sorted_numerically(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_checkpoint(root, 10)
            self._write_checkpoint(root, 2)
            progress = launcher._checkpoint_progress(root, 10)
            self.assertEqual(progress["steps"], [2, 10])
            self.assertEqual(progress["latest_step"], 10)
            self.assertEqual(progress["final"]["metadata"]["step"], 10)
            self.assertEqual(launcher._resume_checkpoint_path(root, progress), str(root / "step-10"))

    def test_empty_checkpoint_progress_explicitly_starts_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            progress = launcher._checkpoint_progress(root, 10)
            self.assertIsNone(launcher._resume_checkpoint_path(root, progress))

    def test_incomplete_and_beyond_target_checkpoints_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "step-3").mkdir()
            with self.assertRaisesRegex(RuntimeError, "incomplete checkpoint"):
                launcher._checkpoint_progress(root, 10)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_checkpoint(root, 11)
            with self.assertRaisesRegex(RuntimeError, "exceeds target"):
                launcher._checkpoint_progress(root, 10)

    def test_malformed_checkpoint_metadata_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "step-3"
            path.mkdir()
            (path / "metadata.json").write_text(json.dumps({"step": 3}) + "\n")
            with self.assertRaisesRegex(RuntimeError, "timestamp missing"):
                launcher._checkpoint_progress(root, 10)

    def test_smoke100_predecessor_must_match_training_identity(self) -> None:
        successor = copy.deepcopy(self.contract)
        successor["stage"] = "smoke100"
        successor["steps"] = 100
        successor["run_id"] = "official-1x-130m-v100-all-32gpu-smoke100"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "RUN_CONTRACT.json").write_text(json.dumps(self.contract) + "\n")
            launcher._verify_predecessor_run_contract(root, successor)
            successor["global_batch_sequences"] = 64
            with self.assertRaisesRegex(RuntimeError, "predecessor contract mismatch"):
                launcher._verify_predecessor_run_contract(root, successor)


class StageDependencyTests(unittest.TestCase):
    def test_collective_requires_latest_matching_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = launcher.resolve_cluster_paths(json.loads(EXAMPLE.read_text()))
            manifest["storage"]["marin_root"] = str(root)
            validation = validate_manifest(manifest, allow_placeholders=True)
            args = _arguments(scope="k39-1gpu", stage="collective")
            with self.assertRaisesRegex(RuntimeError, "missing k39-1gpu/preflight"):
                launcher._require_stage_dependencies(manifest, validation, args)

            provenance = root / "provenance/training"
            provenance.mkdir(parents=True)
            ready_path = provenance / "V100_K39_1GPU_PREFLIGHT_100.json"
            ready_path.write_text(
                json.dumps(
                    {
                        "state": "PREFLIGHT_READY",
                        "stage": "preflight",
                        "scope": "k39-1gpu",
                        "manifest_sha256": validation["manifest_sha256"],
                        "world_size": 1,
                        "probes": [{"state": "READY"}],
                        "completed_at_utc": "2026-08-20T00:00:00+00:00",
                    }
                )
                + "\n"
            )
            evidence = launcher._require_stage_dependencies(manifest, validation, args)
            self.assertEqual([(entry["scope"], entry["stage"]) for entry in evidence], [("k39-1gpu", "preflight")])

            failed_path = provenance / "V100_K39_1GPU_PREFLIGHT_101.json"
            failed_path.write_text(
                json.dumps(
                    {
                        "state": "ERROR",
                        "stage": "preflight",
                        "scope": "k39-1gpu",
                        "manifest_sha256": validation["manifest_sha256"],
                        "world_size": 1,
                        "probes": [],
                    }
                )
                + "\n"
            )
            with self.assertRaisesRegex(RuntimeError, "latest state='ERROR'"):
                launcher._require_stage_dependencies(manifest, validation, args)

    def test_multigpu_collective_evidence_has_performance_floor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = launcher.resolve_cluster_paths(json.loads(EXAMPLE.read_text()))
            validation = validate_manifest(manifest, allow_placeholders=True)
            provenance = root / "provenance/training"
            provenance.mkdir(parents=True)
            path = provenance / "V100_K39_K42_2GPU_COLLECTIVE_100.json"
            record = {
                "state": "COLLECTIVE_READY",
                "stage": "collective",
                "scope": "k39-k42-2gpu",
                "manifest_sha256": validation["manifest_sha256"],
                "world_size": 2,
                "probes": [{"state": "READY"}, {"state": "READY"}],
                "collective": {
                    "rank_results": [{"state": "READY"}, {"state": "READY"}],
                    "conservative_ring_bus_bandwidth_gbps": 3.9,
                },
                "completed_at_utc": "2026-08-20T00:00:00+00:00",
            }
            path.write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(RuntimeError, "expected >=4.0"):
                launcher._latest_nontraining_evidence(
                    root, validation, "k39-k42-2gpu", "collective"
                )
            record["collective"]["conservative_ring_bus_bandwidth_gbps"] = 4.0
            path.write_text(json.dumps(record) + "\n")
            accepted = launcher._latest_nontraining_evidence(
                root, validation, "k39-k42-2gpu", "collective"
            )
            self.assertEqual(accepted["state"], "COLLECTIVE_READY")


class NetworkEvidenceTests(unittest.TestCase):
    def test_network_matrix_is_strictly_sequential_non_ssh_checks(self) -> None:
        manifest = launcher.resolve_cluster_paths(json.loads(EXAMPLE.read_text()))
        validation = validate_manifest(manifest, allow_placeholders=True)
        matrix = network_commands.build_matrix(EXAMPLE, manifest, validation)
        expected_checks = 2 * (len(manifest["nodes"]) - 1)
        self.assertEqual(matrix["state"], "COMMANDS_RENDERED_NOT_EXECUTED")
        self.assertTrue(matrix["strictly_sequential"])
        self.assertFalse(matrix["connection_fanout"])
        self.assertEqual(len(matrix["checks"]), expected_checks)
        self.assertEqual(
            [entry["sequence"] for entry in matrix["checks"]],
            list(range(1, expected_checks + 1)),
        )
        self.assertTrue(all("ssh " not in entry["then_run_on_k39"] for entry in matrix["checks"]))

    def test_cross_node_gate_accepts_functional_forward_and_reverse_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = launcher.resolve_cluster_paths(json.loads(EXAMPLE.read_text()))
            manifest["storage"]["marin_root"] = str(root)
            validation = validate_manifest(manifest, allow_placeholders=True)
            evidence_root = root / launcher.NETWORK_EVIDENCE_REL
            evidence_root.mkdir(parents=True)
            for direction in ("forward", "reverse"):
                record = {
                    "schema_version": 1,
                    "state": "READY_FOR_EFFICIENT_32GPU_CANDIDATE",
                    "manifest_sha256": validation["manifest_sha256"],
                    "source": {"alias": "zju-k39", "private_ip": "192.0.2.10"},
                    "target": {"alias": "zju-k42", "private_ip": "192.0.2.11"},
                    "interface": "eth0",
                    "mtu": 1450,
                    "direction": direction,
                    "summary": {"receiver_gbps": 21.5},
                    "ping": {"median_ms": 0.6},
                    "completed_at_utc": "2026-08-20T00:00:00+00:00",
                }
                (evidence_root / f"zju-k39__zju-k42__{direction}.json").write_text(
                    json.dumps(record) + "\n"
                )
            evidence = launcher._require_private_network_evidence(
                manifest, validation, "k39-k42-2gpu"
            )
            self.assertEqual([entry["direction"] for entry in evidence], ["forward", "reverse"])

            reverse_path = evidence_root / "zju-k39__zju-k42__reverse.json"
            reverse = json.loads(reverse_path.read_text())
            reverse["state"] = "CONDITIONAL_NETWORK_LIKELY_SCALING_LIMIT"
            reverse["summary"]["receiver_gbps"] = 12.0
            reverse_path.write_text(json.dumps(reverse) + "\n")
            evidence = launcher._require_private_network_evidence(
                manifest, validation, "k39-k42-2gpu"
            )
            self.assertEqual(evidence[1]["qualification"], "functional_scaling_limited")

            reverse["summary"]["receiver_gbps"] = 7.9
            reverse_path.write_text(json.dumps(reverse) + "\n")
            with self.assertRaisesRegex(RuntimeError, "expected >=8.0"):
                launcher._require_private_network_evidence(manifest, validation, "k39-k42-2gpu")


class DataGateTests(unittest.TestCase):
    def test_stale_tokenization_json_without_cache_fails_closed(self) -> None:
        component = {
            "output": "data/tokenized/official_1p2b_1x_subset_v1/dclm_baseline-0206f1",
            "ledger_present": True,
            "token_count_ready": True,
            "cache_file_count": 10,
            "cache_regular_file_bytes": 100,
        }
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(
                data_gate.tokenized_component_is_materialized(
                    Path(directory), "dclm_baseline", component
                )
            )

    def test_materialized_tokenization_component_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = (
                root
                / "data/tokenized/official_1p2b_1x_subset_v1/dclm_baseline-0206f1"
            )
            ledger = output / "train/shard_ledger.json"
            ledger.parent.mkdir(parents=True)
            ledger.write_text("{}\n")
            component = {
                "output": str(output),
                "ledger_present": True,
                "token_count_ready": True,
                "cache_file_count": 10,
                "cache_regular_file_bytes": 100,
            }
            self.assertTrue(
                data_gate.tokenized_component_is_materialized(
                    root, "dclm_baseline", component
                )
            )


class InfrastructureRolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = launcher.resolve_cluster_paths(json.loads(EXAMPLE.read_text()))
        cls.validation = validate_manifest(cls.manifest, allow_placeholders=True)
        cls.rollout = infra_rollout.build_rollout(
            cls.manifest,
            cls.validation,
            driver_version="550.163.01-0ubuntu0.22.04.2",
            nfs_version="1:2.6.1-1ubuntu1.2",
            anonymous_id=29999,
        )

    def test_rollout_is_sequential_and_never_claims_execution(self) -> None:
        self.assertEqual(self.rollout["state"], "COMMANDS_RENDERED_NOT_EXECUTED")
        self.assertTrue(self.rollout["authorization_required_before_each_mutation_phase"])
        self.assertEqual(
            [node["alias"] for node in self.rollout["driver_rollout_order"]],
            list(EXPECTED_SLOTS),
        )
        self.assertFalse(self.rollout["network_policy"]["host_firewall_changes_rendered"])
        self.assertFalse(self.rollout["network_policy"]["public_exposure_allowed"])

    def test_driver_version_and_running_kernel_are_pinned(self) -> None:
        commands = self.rollout["driver_rollout_order"][0][
            "mutation_requires_driver_phase_approval"
        ]
        self.assertIn("apt-get update", commands)
        self.assertTrue(any("Candidate:" in command for command in commands))
        install = next(command for command in commands if command.startswith("apt-get install"))
        self.assertIn("linux-headers-$(uname -r)", install)
        self.assertIn("nvidia-driver-550-server=550.163.01-0ubuntu0.22.04.2", install)
        reviewed = self.rollout["driver_rollout_order"][0]["reviewed_file_content"]
        self.assertEqual(
            reviewed["/etc/modprobe.d/marin-v100-disable-nouveau.conf"],
            "blacklist nouveau\noptions nouveau modeset=0\n",
        )

    def test_exact_runtime_driver_is_derived_from_package(self) -> None:
        self.assertEqual(
            self.rollout["package_contract"]["driver"],
            {
                "package": "nvidia-driver-550-server",
                "package_version": "550.163.01-0ubuntu0.22.04.2",
                "runtime_version": "550.163.01",
            },
        )

    def test_nfs_export_is_exact_ip_scoped_and_squashed(self) -> None:
        export = self.rollout["checkpoint_nfs"]["server"]["reviewed_file_content"][
            "/etc/exports.d/marin-checkpoints.exports"
        ]
        for node in self.manifest["nodes"]:
            self.assertIn(str(node["private_ip"]), export)
        self.assertNotIn(self.manifest["network"]["training_cidr"], export)
        self.assertEqual(export.count("all_squash"), len(self.manifest["nodes"]))
        self.assertEqual(export.count("anonuid=29999"), len(self.manifest["nodes"]))

    def test_environment_status_commands_are_alias_scoped(self) -> None:
        for node in self.rollout["environment_rollout_order"]:
            alias = node["alias"]
            self.assertEqual(
                node["preflight_read_only"],
                [
                    f"{shlex.quote(str(TOOL_DIR / 'bootstrap_v100_environment.sh'))} "
                    f"--node-alias {alias} --expected-driver-version 550.163.01 --plan"
                ],
            )
            self.assertEqual(
                node["mutation_requires_environment_phase_approval"],
                [
                    f"{shlex.quote(str(TOOL_DIR / 'bootstrap_v100_environment.sh'))} "
                    f"--node-alias {alias} --expected-driver-version 550.163.01 --execute"
                ],
            )

    def test_unresolved_package_versions_require_example_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "driver version"):
            infra_rollout._validate_version(
                infra_rollout.DRIVER_PLACEHOLDER,
                infra_rollout.DRIVER_VERSION_RE,
                "driver version",
                False,
            )


class TokenizedReplicaTests(unittest.TestCase):
    def test_replica_status_is_alias_bound_and_hash_checked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            root = temporary / "cache"
            for index, component in enumerate(replica_verifier.COMPONENTS):
                component_root = root / component / "train"
                component_root.mkdir(parents=True)
                (component_root / "data.bin").write_bytes(bytes([index]) * (index + 1))
            manifest = temporary / "manifest.json"
            status = temporary / "status.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(replica_verifier._create(root, manifest), 0)
                self.assertEqual(
                    replica_verifier._verify(root, manifest, status, "zju-k42"),
                    0,
                )
            record = json.loads(status.read_text())
            self.assertEqual(record["state"], "READY")
            self.assertEqual(record["alias"], "zju-k42")
            self.assertEqual(record["file_count"], 3)

            unsafe_manifest = temporary / "unsafe-manifest.json"
            unsafe = json.loads(manifest.read_text())
            unsafe["files"].append({**unsafe["files"][0], "path": "../escape.bin"})
            unsafe["file_count"] += 1
            unsafe["total_bytes"] += unsafe["files"][-1]["size"]
            unsafe_manifest.write_text(json.dumps(unsafe) + "\n")
            unsafe_result = replica_verifier.verify(root, unsafe_manifest)
            self.assertEqual(unsafe_result["state"], "ERROR")
            self.assertTrue(any("unsafe file path" in failure for failure in unsafe_result["failures"]))

            target = root / replica_verifier.COMPONENTS[0] / "train/data.bin"
            target.write_bytes(b"corrupt")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    replica_verifier._verify(root, manifest, status, "zju-k42"),
                    2,
                )
            failed = json.loads(status.read_text())
            self.assertEqual(failed["state"], "ERROR")
            self.assertTrue(any("mismatches" in failure for failure in failed["failures"]))


class RuntimeTreeTests(unittest.TestCase):
    def test_runtime_tree_manifest_detects_byte_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            root = temporary / "runtime"
            root.mkdir()
            (root / "PINNED_COMMIT").write_text("a" * 40 + "\n")
            target = root / "module.py"
            target.write_text("VALUE = 1\n")
            manifest = temporary / "manifest.json"
            record = runtime_verifier.build_record(root)
            record["created_at_utc"] = "2026-08-20T00:00:00+00:00"
            runtime_verifier.atomic_json(manifest, record)

            ready = runtime_verifier.verify(root, manifest)
            self.assertEqual(ready["state"], "READY")
            self.assertEqual(ready["tree_sha256"], record["tree_sha256"])

            target.write_text("VALUE = 2\n")
            failed = runtime_verifier.verify(root, manifest)
            self.assertEqual(failed["state"], "ERROR")
            self.assertIn("runtime manifest mismatch: files", failed["failures"])

    def test_probe_aggregation_requires_one_verifier_per_node(self) -> None:
        rank_map = [
            {
                "rank": 0,
                "global_rank": 0,
                "alias": "zju-k39",
                "local_slot": 0,
            }
        ]
        result = {
            **rank_map[0],
            "state": "READY",
            "gpu": {"uuid": "GPU-0"},
            "runtime_tree_manifest_sha256": "b" * 64,
            "runtime_pinned_commit": "a" * 40,
            "runtime_tree_verified": True,
            "training_paths_required": False,
            "failures": [],
        }
        launcher._validate_probe_results([result], rank_map)
        result["runtime_tree_verified"] = False
        with self.assertRaisesRegex(RuntimeError, "runtime-tree verifier"):
            launcher._validate_probe_results([result], rank_map)


class AttentionGateTests(unittest.TestCase):
    def _write_record(self, root: Path, selected: str) -> None:
        path = root / launcher.ATTENTION_GATE_REL
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "state": "READY",
                    "alias": "zju-k39",
                    "shape": {"batch": 1, "sequence": 4096, "heads": 8, "head_dimension": 64},
                    "training_mode": True,
                    "dtype": "float16",
                    "operation": "causal attention forward+backward",
                    "source_commit": "a" * 40,
                    "runtime_tree_manifest_sha256": "b" * 64,
                    "python": "3.12.13",
                    "jax": "0.5.2",
                    "gpu": {
                        "name": "Tesla V100-PCIE-32GB",
                        "compute_capability": "7.0",
                        "driver": "550.163.01",
                    },
                    "results": {
                        "vanilla": {
                            "loss": 1.0,
                            "loss_abs_difference_from_vanilla": 0.0,
                            "finite_loss_and_gradients": True,
                            "median_seconds": 2.0 if selected == "jax_flash_512" else 1.0,
                        },
                        "jax_flash_256": {
                            "loss": 1.0,
                            "loss_abs_difference_from_vanilla": 0.0,
                            "finite_loss_and_gradients": False,
                            "median_seconds": 1.5,
                        },
                        "jax_flash_512": {
                            "loss": 1.0,
                            "loss_abs_difference_from_vanilla": 0.0,
                            "finite_loss_and_gradients": True,
                            "median_seconds": 1.0 if selected == "jax_flash_512" else 2.0,
                        },
                        "jax_flash_1024": {
                            "loss": 1.0,
                            "loss_abs_difference_from_vanilla": 0.0,
                            "finite_loss_and_gradients": False,
                            "median_seconds": 1.25,
                        },
                    },
                    "acceptable_backends": ["vanilla", "jax_flash_512"],
                    "selected_backend": selected,
                }
            )
            + "\n"
        )

    def test_auto_uses_measured_fastest_backend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_record(root, "jax_flash_512")
            backend, block, evidence = launcher._resolve_attention_gate(
                root,
                {
                    "source_commit": "a" * 40,
                    "runtime_tree_manifest_sha256": "b" * 64,
                    "python_version": "3.12.13",
                    "packages": {"jax": "0.5.2"},
                    "nvidia_driver_version": "550.163.01",
                },
                "auto",
                256,
            )
            self.assertEqual((backend, block), ("jax_flash", 512))
            self.assertEqual(evidence["attention_effective_backend"], "jax_flash_512")

    def test_unbenchmarked_flash_block_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_record(root, "vanilla")
            with self.assertRaisesRegex(RuntimeError, "did not pass the benchmark"):
                launcher._resolve_attention_gate(
                    root,
                    {
                        "source_commit": "a" * 40,
                        "runtime_tree_manifest_sha256": "b" * 64,
                        "python_version": "3.12.13",
                        "packages": {"jax": "0.5.2"},
                        "nvidia_driver_version": "550.163.01",
                    },
                    "jax_flash",
                    1024,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
