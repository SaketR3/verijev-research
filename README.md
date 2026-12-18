# VeriJev

Models, costs, prompts, data splits, and code for *VeriJev: An Eligibility Verifier for Automated Systematic Reviews*.

| Folder | Contents |
|---|---|
| [`prompts/`](prompts/) | Every LLM prompt, and the format of every Jev query |
| [`splits/`](splits/) | `splits.csv`: calibration/test role and gold label for all 1,388 decisions (568 calibration, 820 test). `reviews_by_split.csv`: the same, by review |
| [`scripts/`](scripts/) | The VeriJev code: forms, Jev queries, calibration, and evaluation |

## Models

| Model | Exact ID | Role |
|---|---|---|
| Jev 1.14.0 (TypeSafe) | `jev-1.14.0` | The verifier: every Jev query |
| Claude Haiku 5.5 | `claude-haiku-5-5` | The reviewer being checked (its stated confidence is baseline B1); drafts the criteria forms |
| GPT-5.6 Luna | `gpt-5.6-luna` | Drafts the checklist forms; baselines B2 (second LLM) and B3 (sighted judge); label audit |

## Costs

### Prices used (USD per million tokens)

| Model | Input | Output |
|---|---|---|
| Jev 1.14.0 | $0.042 | free |
| Claude Haiku 5.5 | $0.10 | $0.50 |
| GPT-5.6 Luna | $0.20 | $1.20 |

### Running VeriJev: $0.00077 per decision

Averages over the 820 test decisions. This excludes the reviewer and the one-time drafting of each review's forms.

| Jev call | Mean input tokens | Cost | Median latency |
|---|---|---|---|
| Holistic (whole paper) | 4,685 | $0.00020 | 0.36 s |
| Checklist (whole paper) | 4,811 | $0.00020 | 0.25 s |
| Scaffolded (whole paper + checklist answers) | 5,068 | $0.00021 | 0.27 s |
| Cited quotes only | 1,830 | $0.00008 | 0.34 s |
| Rationale only | 1,906 | $0.00008 | 0.25 s |
| **Total** | **18,300** | **$0.00077** | |

### Total project spend: $17.16

All logged API calls, including repeated runs and experiments that are not in the paper.

| Run | Model | Cost |
|---|---|---|
| **Stage 1: reviewer, baselines, holistic Jev** | | **$10.74** |
| Reviewer (and baseline B1) | Claude Haiku 5.5 | $1.35 |
| Criteria forms | Claude Haiku 5.5 | $0.05 |
| Baseline B2, second LLM | GPT-5.6 Luna | $1.08 |
| Baseline B3, sighted judge | GPT-5.6 Luna | $1.16 |
| Label audit | GPT-5.6 Luna | $0.15 |
| Holistic and cited-quote queries | Jev | $0.33 |
| Self-consistency baseline (not in the paper) | Claude Haiku 5.5 | $5.29 |
| Returning flags to the reviewer (earlier version) | Claude Haiku 5.5, Jev | $0.69 |
| Other Jev experiments | Jev | $0.63 |
| **Stage 2: VeriJev** | | **$6.42** |
| Checklist forms | GPT-5.6 Luna | $1.15 |
| Checklist queries | Jev | $1.49 |
| Scaffolded queries | Jev | $0.76 |
| Rationale queries | Jev | $0.22 |
| Ablation: criteria form by a different drafter | GPT-5.6 Luna, Jev | $0.92 |
| Ablation: reworded criteria form | GPT-5.6 Luna, Jev | $0.38 |
| Other Jev experiments | Jev | $1.51 |
