# Examples

| Example | Use | Data boundary |
| --- | --- | --- |
| [Toy task pack](toy-task-pack/README.md) | Learn content-defined setup, scoring, guards and selection | Portable synthetic fixtures; no models, API calls or functional-correctness claim |
| [Intake provider](intake.local.example.toml) | Configure the conversational CLI assistant | Template only; store actual configuration in an ignored workspace |
| [Interpreter provider](interpreter.local.example.toml) | Configure optional result commentary | Separate purpose and fresh context; no credentials in source |
| [Qwen repair experiment handoff](qwen-adapter-repair/README.md) | Start a new bounded weight-editing experiment using the prior repair as an example | Descriptors reference separately supplied local evidence; raw data is not included in a public package |
| `qwen-coding-regression/`, `activation/`, `interventions/`, `edits/` | Existing Qwen workflow and recorded numerical programs | Architecture/experiment-specific examples, not universal defaults |

Keep new experiment content separate from engine code. Task and split manifests
bind exact hashes; fixture validation is required before scoring. Do not put real
holdout content or private model/provider material in an example directory.

- [Paired-context execution](paired-execution/README.md): pinned prompts, named splits, dual scoring, runner controls and campaign budgets.
