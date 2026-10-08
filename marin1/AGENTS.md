# Marin1 workflow

This directory is the isolated native PyTorch Marin/VertiKV workflow.

For validation or downstream inference on multiple GPUs, follow
`docs/EVALUATION.md`.
Use one shared dynamic queue across available GPUs; split MMLU by its 57 subjects,
preserve full sample counts and weighted aggregation, and verify actual utilization.
Do not infer sufficient GPU use merely from having launched all workers.

Follow the user's latest experiment order/allocation. Protect immutable deployments
and training identities; new scorer code requires a new evaluation subtree.
Use `PIPELINE_SUCCESS.json` for complete validation/downstream completion.
