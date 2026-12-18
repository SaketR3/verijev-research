# Jev queries

Jev (`jev-1.14.0`, TypeSafe) is called through `https://api.typesafe.ai/v1/systemone` with a JSON body:

```json
{"model": "jev-1.14.0", "state": { ... }, "questions": { ... }}
```

It returns, for every question, a probability for every option.

## Questions

**Criteria form** (drafted by prompt 02). Built by `t10_questions()` in [`scripts/run_lanes.py`](../scripts/run_lanes.py):

```json
{
  "c1": {
    "type": "choice",
    "instructions": "<criterion as a question>",
    "criteria": { "met": "...", "not_met": "...", "not_reported": "..." }
  },
  "...": "one entry per criterion",
  "final": {
    "type": "choice",
    "instructions": "<whole-decision question restating all criteria>",
    "criteria": { "include": "...", "exclude": "..." }
  }
}
```

**Checklist form** (drafted by prompt 03). Built by `jev_questions()` in [`scripts/compile_forms.py`](../scripts/compile_forms.py). It has one yes/no question per factual question:

```json
{
  "c1q1": {
    "type": "choice",
    "instructions": "<factual question>",
    "criteria": {
      "yes": "...",
      "no": "...",
      "not_reported": "The text does not give enough information to answer."
    }
  }
}
```

## The queries VeriJev makes per decision

| #   | Query          | State                                                                                   | Questions      | Lane (cache file)                                   |
| --- | -------------- | --------------------------------------------------------------------------------------- | -------------- | --------------------------------------------------- |
| 1   | Holistic       | `{"candidate_study": <parse B>}`                                                        | criteria form  | `stage1_data_and_baselines/results/raw/jev_c.jsonl` |
| 2a  | Checklist pass | `{"candidate_study": <parse B>}`                                                        | checklist form | `stage2_verijev/results/raw/jev_comp.jsonl`         |
| 2b  | Scaffolded     | `{"candidate_study": <parse B>, "checklist_findings": <query 2a answers>}`              | criteria form  | `stage2_verijev/results/raw/jev_scaf.jsonl`         |
| 3   | Cited evidence | `{"cited_evidence": "Excerpt 1: ...\nExcerpt 2: ..."}` (located quotes only)            | criteria form  | `stage1_data_and_baselines/results/raw/jev_s.jsonl` |
| 4   | Rationale      | `{"stated_reasoning": "Statement 1: ...\nStatement 2: ..."}` (rationale sentences only) | criteria form  | `stage2_verijev/results/raw/jev_hol_r.jsonl`        |

**Checklist findings** (state field of query 2b) is one line per checklist question, with Jev's most likely answer and its probability. For example:

```
- Were participants assigned to intervention groups by a random allocation method? -> no (0.91)
- Do the participants have a rheumatic or musculoskeletal disease or condition? -> yes (1.00)
```

**Quote location** (query 3): a cited quote is kept if its normalised text appears in parse B or, for quotes of at least eight words, if at least 80% of its five-word sequences appear. This is `locate()` in [`scripts/run_lanes.py`](../scripts/run_lanes.py).

**What no query contains:** the reviewer's decision, its criterion judgements, criterion names chosen by the reviewer, or its confidence.
