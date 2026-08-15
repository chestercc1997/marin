# Current-version cleanup record (2026-08-15)

The retained tree is scoped to the current 130M/300M/520M AdamW 1x training,
final-checkpoint evaluation, official cross-check, plotting, and reproduction
path. Confirmed obsolete material was moved—not irreversibly deleted—to a
timestamped quarantine in the user Trash area outside the repository.

Cleanup summary: 145 explicit obsolete targets plus generated Python caches
were removed from the active tree. The active directory changed from roughly
349 MB to 148 MB; about 203 MB is retained in the recoverable quarantine.

Quarantined categories:

- later/current-main Marin snapshots and the unused community lm-eval source;
- abandoned GPU3-6 launch contracts and staging copy;
- pre-fix scripts, failed preflight logs, smoke output, and stale result backup;
- stopped full-DCLM recovery/watch machinery superseded by the locked subset;
- community-only benchmark logs/manifests/tools not used by the paper 10-task run;
- old HLO/profiling logs, Python bytecode, transfer-time empty skeletons, and the
  now-stale transfer hash manifest.

Retained evidence includes the immutable pinned source/runtime overlay, paper
lm-eval harness, exact subset contract and tree metadata, successful training
and resume logs, stage markers, final Paloma and 30 downstream result JSONs,
official comparisons, plots, and current launch/evaluation tools.
