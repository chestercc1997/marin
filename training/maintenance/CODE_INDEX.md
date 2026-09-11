# 本地代码分类索引

由 `python3 workspace.py check` 自动生成。分类不代表授权直接运行；训练入口仍需遵守既有合同与 gate。

## 01_model_and_optimizer

- [vertikv_marin/__init__.py](../../vertikv_marin/__init__.py) — syntax PASS
- [vertikv_marin/model.py](../../vertikv_marin/model.py) — syntax PASS
- [vertikv_marin/optimizer.py](../../vertikv_marin/optimizer.py) — syntax PASS

## 02_workspace_maintenance

- [marin_paths.py](../../marin_paths.py) — syntax PASS
- [training/maintenance/inventory.py](../../training/maintenance/inventory.py) — syntax PASS
- [workspace.py](../../workspace.py) — syntax PASS

## 03_tests

- [training/tests/test_calibrated_finalize.py](../../training/tests/test_calibrated_finalize.py) — syntax PASS
- [training/tests/test_portable_workspace.py](../../training/tests/test_portable_workspace.py) — syntax PASS
- [training/tests/test_scaling_reference.py](../../training/tests/test_scaling_reference.py) — syntax PASS
- [training/tests/test_training_trajectory.py](../../training/tests/test_training_trajectory.py) — syntax PASS
- [training/tests/test_vertikv_marin.py](../../training/tests/test_vertikv_marin.py) — syntax PASS
- [training/tools/test_recover_incomplete_checkpoint.py](../../training/tools/test_recover_incomplete_checkpoint.py) — syntax PASS
- [training/tools/test_v100_32gpu_contracts.py](../../training/tools/test_v100_32gpu_contracts.py) — syntax PASS
- [training/tools/test_vertikv_v100_contracts.py](../../training/tools/test_vertikv_v100_contracts.py) — syntax PASS

## 04_analysis_current

- [training/analysis/vertikv_scaling_audit/artifact_paths.py](../../training/analysis/vertikv_scaling_audit/artifact_paths.py) — syntax PASS
- [training/analysis/vertikv_scaling_audit/audit_exponent_reference.py](../../training/analysis/vertikv_scaling_audit/audit_exponent_reference.py) — syntax PASS
- [training/analysis/vertikv_scaling_audit/audit_sampling.py](../../training/analysis/vertikv_scaling_audit/audit_sampling.py) — syntax PASS
- [training/analysis/vertikv_scaling_audit/audit_training_trajectory.py](../../training/analysis/vertikv_scaling_audit/audit_training_trajectory.py) — syntax PASS
- [training/analysis/vertikv_scaling_audit/fetch_public_evidence.py](../../training/analysis/vertikv_scaling_audit/fetch_public_evidence.py) — syntax PASS
- [training/analysis/vertikv_scaling_audit/rebuild_scaling.py](../../training/analysis/vertikv_scaling_audit/rebuild_scaling.py) — syntax PASS
- [training/analysis/vertikv_scaling_audit/render_report.py](../../training/analysis/vertikv_scaling_audit/render_report.py) — syntax PASS
- [training/analysis/vertikv_scaling_audit/verify_scaling.py](../../training/analysis/vertikv_scaling_audit/verify_scaling.py) — syntax PASS

## 05_analysis_historical

- [training/analysis/downstream_crosscheck/vertikv_130m_incremental/build_four_figures.py](../../training/analysis/downstream_crosscheck/vertikv_130m_incremental/build_four_figures.py) — syntax PASS
- [training/analysis/downstream_crosscheck/vertikv_130m_incremental/eval_vertikv_paloma_c4_en.py](../../training/analysis/downstream_crosscheck/vertikv_130m_incremental/eval_vertikv_paloma_c4_en.py) — syntax PASS
- [training/analysis/downstream_crosscheck/vertikv_130m_incremental/rebuild.sh](../../training/analysis/downstream_crosscheck/vertikv_130m_incremental/rebuild.sh) — syntax PASS
- [training/analysis/downstream_crosscheck/vertikv_130m_incremental/tokenize_paloma_c4_en.py](../../training/analysis/downstream_crosscheck/vertikv_130m_incremental/tokenize_paloma_c4_en.py) — syntax PASS
- [training/analysis/downstream_crosscheck/vertikv_300m_incremental/build_four_figures.py](../../training/analysis/downstream_crosscheck/vertikv_300m_incremental/build_four_figures.py) — syntax PASS
- [training/analysis/downstream_crosscheck/vertikv_300m_incremental/rebuild.sh](../../training/analysis/downstream_crosscheck/vertikv_300m_incremental/rebuild.sh) — syntax PASS

## 06_data_preparation

- [training/tools/audit_official_raw_input_scope.py](../../training/tools/audit_official_raw_input_scope.py) — syntax PASS
- [training/tools/download_current_training_subset.sh](../../training/tools/download_current_training_subset.sh) — syntax PASS
- [training/tools/download_official_hf_dataset.py](../../training/tools/download_official_hf_dataset.py) — syntax PASS
- [training/tools/download_pinned_hf_tree.py](../../training/tools/download_pinned_hf_tree.py) — syntax PASS
- [training/tools/materialize_exact_hf_snapshot_view.py](../../training/tools/materialize_exact_hf_snapshot_view.py) — syntax PASS
- [training/tools/plan_official_1p2b_subset.py](../../training/tools/plan_official_1p2b_subset.py) — syntax PASS
- [training/tools/refresh_training_data_gate.py](../../training/tools/refresh_training_data_gate.py) — syntax PASS
- [training/tools/resume_official_data_download.sh](../../training/tools/resume_official_data_download.sh) — syntax PASS
- [training/tools/run_native_paloma_tokenization.py](../../training/tools/run_native_paloma_tokenization.py) — syntax PASS
- [training/tools/run_native_tokenization.py](../../training/tools/run_native_tokenization.py) — syntax PASS
- [training/tools/run_paloma_official_download.sh](../../training/tools/run_paloma_official_download.sh) — syntax PASS
- [training/tools/verify_llama31_tokenizer_equivalence.py](../../training/tools/verify_llama31_tokenizer_equivalence.py) — syntax PASS
- [training/tools/verify_native_paloma_tokenization.py](../../training/tools/verify_native_paloma_tokenization.py) — syntax PASS
- [training/tools/verify_native_tokenization.py](../../training/tools/verify_native_tokenization.py) — syntax PASS
- [training/tools/verify_official_1p2b_subset.py](../../training/tools/verify_official_1p2b_subset.py) — syntax PASS
- [training/tools/verify_official_subset_pipeline.py](../../training/tools/verify_official_subset_pipeline.py) — syntax PASS
- [training/tools/verify_v100_tokenized_replica.py](../../training/tools/verify_v100_tokenized_replica.py) — syntax PASS

## 07_evaluation_and_reporting

- [training/tools/aggregate_vertikv_downstream.py](../../training/tools/aggregate_vertikv_downstream.py) — syntax PASS
- [training/tools/aggregate_vertikv_marin_core.py](../../training/tools/aggregate_vertikv_marin_core.py) — syntax PASS
- [training/tools/eval_vertikv_paloma_c4_en.py](../../training/tools/eval_vertikv_paloma_c4_en.py) — syntax PASS
- [training/tools/finalize_vertikv_300m_experiment.py](../../training/tools/finalize_vertikv_300m_experiment.py) — syntax PASS
- [training/tools/finalize_vertikv_520m_evaluation.py](../../training/tools/finalize_vertikv_520m_evaluation.py) — syntax PASS
- [training/tools/run_vertikv_downstream.sh](../../training/tools/run_vertikv_downstream.sh) — syntax PASS
- [training/tools/run_vertikv_downstream_family.py](../../training/tools/run_vertikv_downstream_family.py) — syntax PASS
- [training/tools/run_vertikv_downstream_ray.py](../../training/tools/run_vertikv_downstream_ray.py) — syntax PASS
- [training/tools/run_vertikv_marin_core.sh](../../training/tools/run_vertikv_marin_core.sh) — syntax PASS
- [training/tools/run_vertikv_marin_core_ray.py](../../training/tools/run_vertikv_marin_core_ray.py) — syntax PASS
- [training/tools/sequence_vertikv_300m_evaluation.sh](../../training/tools/sequence_vertikv_300m_evaluation.sh) — syntax PASS
- [training/tools/sequence_vertikv_520m_evaluation.sh](../../training/tools/sequence_vertikv_520m_evaluation.sh) — syntax PASS

## 08_training_entrypoints_preserve_paths

- [training/tools/audit_training_entrypoint_selection.py](../../training/tools/audit_training_entrypoint_selection.py) — syntax PASS
- [training/tools/bootstrap_vertikv_520m_bf16.sh](../../training/tools/bootstrap_vertikv_520m_bf16.sh) — syntax PASS
- [training/tools/run_baseline_stage.sh](../../training/tools/run_baseline_stage.sh) — syntax PASS
- [training/tools/run_official_1x_gpu4_train.py](../../training/tools/run_official_1x_gpu4_train.py) — syntax PASS
- [training/tools/run_official_1x_gpu8_train.py](../../training/tools/run_official_1x_gpu8_train.py) — syntax PASS
- [training/tools/run_v100_32gpu_training_sequence.sh](../../training/tools/run_v100_32gpu_training_sequence.sh) — syntax PASS
- [training/tools/run_vertikv_ours_v100_ray32.py](../../training/tools/run_vertikv_ours_v100_ray32.py) — syntax PASS
- [training/tools/run_vertikv_stage.sh](../../training/tools/run_vertikv_stage.sh) — syntax PASS
- [training/tools/run_vertikv_training_pipeline.sh](../../training/tools/run_vertikv_training_pipeline.sh) — syntax PASS
- [training/tools/sequence_vertikv_130m_bf16.sh](../../training/tools/sequence_vertikv_130m_bf16.sh) — syntax PASS
- [training/tools/sequence_vertikv_300m_bf16.sh](../../training/tools/sequence_vertikv_300m_bf16.sh) — syntax PASS
- [training/tools/sequence_vertikv_520m_bf16.sh](../../training/tools/sequence_vertikv_520m_bf16.sh) — syntax PASS

## 09_provenance_and_acceptance

- [training/tools/audit_environment_lock_isolation.py](../../training/tools/audit_environment_lock_isolation.py) — syntax PASS
- [training/tools/audit_installed_environment_isolation.py](../../training/tools/audit_installed_environment_isolation.py) — syntax PASS
- [training/tools/audit_local_execution_chain.py](../../training/tools/audit_local_execution_chain.py) — syntax PASS
- [training/tools/audit_optimizer_baseline_selection.py](../../training/tools/audit_optimizer_baseline_selection.py) — syntax PASS
- [training/tools/audit_v100_4node_over_ssh.sh](../../training/tools/audit_v100_4node_over_ssh.sh) — syntax PASS
- [training/tools/audit_v100_multihost_node.sh](../../training/tools/audit_v100_multihost_node.sh) — syntax PASS
- [training/tools/render_v100_acceptance_commands.py](../../training/tools/render_v100_acceptance_commands.py) — syntax PASS
- [training/tools/render_v100_infra_rollout.py](../../training/tools/render_v100_infra_rollout.py) — syntax PASS
- [training/tools/render_v100_network_commands.py](../../training/tools/render_v100_network_commands.py) — syntax PASS
- [training/tools/render_v100_ray_commands.py](../../training/tools/render_v100_ray_commands.py) — syntax PASS
- [training/tools/verify_official_1x_contracts.py](../../training/tools/verify_official_1x_contracts.py) — syntax PASS
- [training/tools/verify_v100_runtime_tree.py](../../training/tools/verify_v100_runtime_tree.py) — syntax PASS

## 10_infrastructure_and_legacy_adapters

- [training/tools/benchmark_v100_attention.py](../../training/tools/benchmark_v100_attention.py) — syntax PASS
- [training/tools/benchmark_v100_private_link.py](../../training/tools/benchmark_v100_private_link.py) — syntax PASS
- [training/tools/bootstrap_current_environment.sh](../../training/tools/bootstrap_current_environment.sh) — syntax PASS
- [training/tools/bootstrap_v100_environment.sh](../../training/tools/bootstrap_v100_environment.sh) — syntax PASS
- [training/tools/cluster_value.py](../../training/tools/cluster_value.py) — syntax PASS
- [training/tools/generate_gpu4_run_contracts.py](../../training/tools/generate_gpu4_run_contracts.py) — syntax PASS
- [training/tools/launch_vertikv_130m_bf16_full_when_ray_ready.sh](../../training/tools/launch_vertikv_130m_bf16_full_when_ray_ready.sh) — syntax PASS
- [training/tools/launch_vertikv_130m_bf16_when_ray_ready.sh](../../training/tools/launch_vertikv_130m_bf16_when_ray_ready.sh) — syntax PASS
- [training/tools/recover_incomplete_checkpoint.py](../../training/tools/recover_incomplete_checkpoint.py) — syntax PASS
- [training/tools/recover_v100_ray32_from_k53.sh](../../training/tools/recover_v100_ray32_from_k53.sh) — syntax PASS
- [training/tools/refresh_gated_hf_effective_snapshots.py](../../training/tools/refresh_gated_hf_effective_snapshots.py) — syntax PASS
- [training/tools/restart_v100_ray_cluster_via_ray.py](../../training/tools/restart_v100_ray_cluster_via_ray.py) — syntax PASS
- [training/tools/run_marin_130_300_520_pipeline.sh](../../training/tools/run_marin_130_300_520_pipeline.sh) — syntax PASS
- [training/tools/run_marin_300_520_4gpu_resume.sh](../../training/tools/run_marin_300_520_4gpu_resume.sh) — syntax PASS
- [training/tools/run_marin_300_520_8gpu_resume.sh](../../training/tools/run_marin_300_520_8gpu_resume.sh) — syntax PASS
- [training/tools/run_official_1x_v100_ray32.py](../../training/tools/run_official_1x_v100_ray32.py) — syntax PASS
- [training/tools/run_v100_32gpu_acceptance_sequence.sh](../../training/tools/run_v100_32gpu_acceptance_sequence.sh) — syntax PASS
- [training/tools/run_v100_network_matrix_over_ssh.sh](../../training/tools/run_v100_network_matrix_over_ssh.sh) — syntax PASS
- [training/tools/setup_v100_checkpoint_nfs.sh](../../training/tools/setup_v100_checkpoint_nfs.sh) — syntax PASS
- [training/tools/start_fixed_v100_ray_node.sh](../../training/tools/start_fixed_v100_ray_node.sh) — syntax PASS
- [training/tools/start_vertikv_pipeline_via_ray.py](../../training/tools/start_vertikv_pipeline_via_ray.py) — syntax PASS
- [training/tools/stop_baseline_at_checkpoint.sh](../../training/tools/stop_baseline_at_checkpoint.sh) — syntax PASS
- [training/tools/sync_vertikv_sources_via_ray.py](../../training/tools/sync_vertikv_sources_via_ray.py) — syntax PASS
- [training/tools/validate_v100_32gpu_cluster.py](../../training/tools/validate_v100_32gpu_cluster.py) — syntax PASS
- [training/tools/vertikv_k39_tmux_via_ray.py](../../training/tools/vertikv_k39_tmux_via_ray.py) — syntax PASS
- [training/tools/watch_ray_head_and_start_local_node.sh](../../training/tools/watch_ray_head_and_start_local_node.sh) — syntax PASS
- [training/tools/workspace_paths.sh](../../training/tools/workspace_paths.sh) — syntax PASS

## 保护的官方快照

以下目录保留原位置与内容；依赖环境和数据不作为可清理的业务代码。

- `code/lm-eval-0ba88df`：275 Python / 4 shell 文件。
- `code/marin-97cfef3590679c41908f5b9432d853b0228aac8c`：501 Python / 5 shell 文件。
- `code/marin-97cfef3590679c41908f5b9432d853b0228aac8c-runtime`：501 Python / 5 shell 文件。
