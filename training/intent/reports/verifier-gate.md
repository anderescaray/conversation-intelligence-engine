# Evaluation gate for the LLM intent verifier

Decides whether `INTENT_VERIFIER_ENABLED` may be turned on. The verifier (T10, #53) re-checks
intents whose calibrated confidence is below τ and may only choose among the classifier's top-5
candidates, or answer NONE. This report measures it against the classifier alone on the
Banking77 cases below τ, with a decision rule committed before any paid call.

Reproduce (needs the `ml` group, the cached champion, the pinned data and, for a real run,
`ANTHROPIC_API_KEY`):

```bash
uv run --group ml python -m training.intent.verifier_gate --split validation --dry-run
uv run --group ml python -m training.intent.verifier_gate --split validation --max-cost-usd 0.40
```

Config and criterion: [`../verifier_gate.yaml`](../verifier_gate.yaml). Raw JSON (ids, labels,
outcomes, costs; never the texts) goes to `outputs/` (gitignored).

## Setup

- **Exactly the production configuration**: `LLMIntentVerifier` on the production `LLMClient`
  (`anthropic:claude-haiku-4-5`, the `Settings` defaults, priced in `PRICES`), prompt
  `intent_verifier/v1`, taxonomy descriptions v3, the champion's top-5 (`VERIFIER_TOP_K`). The
  script checks all of it against the YAML before running, and a unit test checks the YAML
  against what `build_pipeline` plugs in with the flag on.
- Classifier: `intent-classifier@champion` = v1, T = 0.9649, τ = 0.861. Confidence and
  candidates come from the operator's own `pick_intent`.
- Cases: the validation (150) and test (383) utterances below τ, the same populations as
  [`verifier-candidates.md`](verifier-candidates.md). Each is a one-turn customer conversation
  marked as redacted, id `b77-<split>-<row>` (`row` is the example's row in its official file),
  so the verifier's candidate shuffle is reproducible.
- The decision is taken on **validation** (the split T03 used for T and τ). Test is run once,
  afterwards, and only reported.

## Pre-registered criterion

Committed in ec491d9, before any paid call. Scoring per case: **fix** = classifier wrong,
verifier right; **break** = classifier right and verifier wrong or NONE; NONE when the classifier
was wrong is **neutral**; anything else is no change. A failed call keeps the classifier's label.

All must hold on validation:

| Condition | Required |
|---|---|
| net = fixes − breaks | ≥ 8 |
| exact two-sided McNemar p on (fixes, breaks) | < 0.05 |
| rejected (NONE) share of the cases | ≤ 10 % |
| failed calls | 0 |

A run cut short by the cost fuse is INCONCLUSIVE, never PASS.

## Before the run: ceiling and prediction

From the classifier's outputs alone (no API), validation:

| | Value |
|---|---|
| Cases below τ | 150: classifier right 91, wrong 59 |
| Wrong cases, true label at rank 2 / 3 / 4 / not in top-5 | 30 / 15 / 4 / 10 |
| **Fix ceiling** (wrong, true label in top-5) | **49** |
| Classifier confidence, median (right / wrong) | 0.72 / 0.64 |

The most frequent confusions are near-synonym pairs whose boundary is an annotation convention
more than a meaning (`pending_transfer` vs `transfer_not_received_by_recipient`,
`declined_transfer` vs `failed_transfer`, `top_up_by_bank_transfer_charge` vs
`transfer_fee_charged`). A reader with one sentence per candidate has little to separate them.

Prediction, written in the body of the commit that adds this section, before the run:

| | Predicted | Range |
|---|---|---|
| Fixes | 25 | 20-30 |
| Breaks | 18 | 12-22 |
| Rejected | 12 (8 %) | 6-18 |
| Net / McNemar p | +7 / 0.36 | |
| Verdict | **FAIL** (p, and probably net) | |

## Results

Pending: validation run (phase 4), then test once (phase 5).
