# Marin benchmark protocol for 130M, 300M, and 520M base models

## Suite A: optimizer-paper comparable (primary)

Appendix B.4 of arXiv `2509.02046v2` reports the following ten downstream
rows in every small-model evaluation table. Shot counts are taken from Marin
commit `97cfef3590679c41908f5b9432d853b0228aac8c` and task definitions from
the locked lm-eval commit `0ba88dfebbe0eeaf8f3a005b81b3371208e9b74c`.

| Task | Shot | Primary metric |
|---|---:|---|
| `lambada_openai` | 0 | accuracy |
| `openbookqa` | 0 | normalized accuracy |
| `winogrande` | 0 | accuracy |
| `piqa` | 10 | normalized accuracy |
| `boolq` | 10 | accuracy |
| `wsc273` | 0 | accuracy |
| `hellaswag` | 0 | normalized accuracy |
| `arc_challenge` | 10 | normalized accuracy |
| `arc_easy` | 10 | normalized accuracy |
| `copa` | 0 | accuracy |

Also report Paloma C4/EN validation bits-per-byte or loss separately. It is the
paper's main optimization proxy and is not averaged into downstream accuracy.

`commonsense_qa` is not a row in the optimizer-paper evaluation tables. It is
part of Marin's community `CORE_TASKS` and therefore belongs in Suite B only.

The paper-era task definitions do not pin every Hugging Face dataset commit.
Consequently, a task object being ready under the locked harness is not by
itself proof of an exact historical dataset revision. Exact-revision claims are
allowed only where Marin source supplies a revision and the isolated snapshot
manifest verifies it; removed or gated revisions stay explicitly unresolved.

## Suite B: current Marin core (community default)

Current Marin `CORE_TASKS` contains 13 settings over 12 unique datasets:

- 0-shot: `copa`, `hellaswag`, `lambada_openai`, `openbookqa`, `wsc273`,
  `winogrande`
- 3-shot: `agieval_lsat_ar`
- 10-shot: `arc_easy`, `arc_challenge`, `boolq`, `commonsense_qa`,
  `hellaswag`, `piqa`

The 0-shot and 10-shot HellaSwag scores are distinct settings and must not be
collapsed.

## Suite C: extended base-model reporting

Run only as a separate table after Suites A and B:

- MMLU 0-shot and 5-shot
- MMLU-Pro 5-shot
- BBH 3-shot and GPQA 0-shot
- Optional generation: BBH-CoT 3-shot, GSM8K-CoT 8-shot, NaturalQuestions
  0-shot, and TriviaQA 0-shot

Do not merge these results with Suite A's paper-comparable average. Generation
tasks and instruction-model leaderboards answer different questions from the
small pretrained-base optimizer comparison.

## Reproducibility keys

Every result must record model hash, source checkpoint, code commit, harness
commit, task name, dataset revision, split, shot count, prompt/template,
metric/filter, random seeds, batch size, dtype, and raw result JSON path.
