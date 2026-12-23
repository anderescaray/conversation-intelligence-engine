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

### Validation (n = 1 002, 150 below τ): **FAIL**, the flag stays off

One run, at commit `f550b7c`, concurrency 4, fuse 0.40 USD; complete (150 of 150 evaluated, fuse
not tripped).

| | Verifier right | Verifier wrong | NONE | Failed |
|---|---|---|---|---|
| **Classifier right (91)** | 53 (no change) | 27 (break) | 11 (break) | 0 |
| **Classifier wrong (59)** | 21 (fix) | 30 (no change) | 8 (neutral) | 0 |

| | Value |
|---|---|
| Fixes / breaks / neutral NONE / no change | 21 / 38 / 8 / 83 |
| Net (fixes − breaks) | **−17** |
| Exact two-sided McNemar p | 0.036 |
| Outcomes confirmed / overridden / rejected / failed | 67 / 64 / 19 / 0 |
| recall@5 of the cases / fix ceiling | 93.3 % / 49 |
| Accuracy below τ: classifier / hybrid | 60.7 % / **49.3 %** |
| Accuracy on all 1 002: classifier / hybrid | 91.6 % / **89.9 %** |
| Cost: billed / per case | 0.239 USD / 0.0016 USD |
| Verifier latency p50 / p95 | 1 229 ms / 1 585 ms |

| Condition | Observed | Required | Result |
|---|---|---|---|
| net = fixes − breaks | −17 (21 − 38) | ≥ 8 | **FAIL** |
| exact two-sided McNemar p | 0.036 | < 0.05 | PASS |
| rejected share | 12.7 % (19/150) | ≤ 10 % | **FAIL** |
| failed | 0 | ≤ 0 | PASS |

**The verifier makes the product worse.** The p condition passes, but in the wrong direction:
breaks outnumber fixes significantly. The two-sided test is not directional; the net condition is
what catches it. A future criterion could use a one-sided test, decided by the human before
another run.

Cost check: the billed total read from `convintel_llm_cost_usd_total` equals the sum of the
results' `cost_usd` (0.239 USD), with no unpriced result. That is about twice the estimate in
`verifier-candidates.md` (k = 5, utterance scenario: 0.307 USD for 383 cases, 0.0008 per case).
The run did not record tokens per case, so the gap is not broken down.

### Where it goes wrong (labels and ids only, from the raw JSON)

- **It does not trust the top-1 enough.** It confirms the classifier in 45 % of cases, while the
  classifier is right in 61 %. 27 of the 91 right cases are moved to another candidate. The
  chosen label was at rank 2, 3, 4 or 5 in 13, 8, 3 and 3 of them, so it is not just rank 2.
- **The moves are near-synonym pairs**, the same confusions the classifier has:
  `direct_debit_payment_not_recognised` → `card_payment_not_recognised`,
  `Refund_not_showing_up` → `request_refund`, `wrong_exchange_rate_for_cash_withdrawal` →
  `exchange_rate`. One description sentence per label does not carry Banking77's annotation
  conventions; the fine-tuned classifier learned them from 9 000 examples.
- **Confidence does not separate the breaks.** Among the right cases the classifier's median
  confidence is 0.73 for those broken and 0.71 for those kept: no cheaper τ fixes this.
- **Fixes are mostly rank 2** (15 of 21; 5 at rank 3, 1 at rank 4). 21 of a ceiling of 49.
- **NONE is used too often** (19, over the 10 % limit), and 11 of those are on cases the
  classifier had right. It answered NONE on 5 of the 10 cases whose label is not among the
  candidates, the only cases where NONE is correct.

### Prediction versus observed

| | Predicted (range) | Observed |
|---|---|---|
| Fixes | 25 (20-30) | 21, inside |
| Breaks | 18 (12-22) | **38**, far outside |
| Rejected | 12 (6-18) | 19, just outside |
| Net / p | +7 / 0.36 | −17 / 0.036 |
| Verdict | FAIL | FAIL, for a different reason |

The verdict was right, the mechanism was not. I underestimated how often the verifier moves a
right top-1 to another candidate: I assumed about 15 % of the right cases, the run shows 30 %
moved plus 12 % NONE.

### Test

**Not run, by the human's decision.** The 383 test cases below τ stay untouched for a future
verifier version: they have not been seen by any verifier, so the next gate can still report on
them once. `INTENT_VERIFIER_ENABLED` stays off. This gate's pre-registered criterion is not
changed after the fact.

## Lessons for the next gate

- **Pre-register a one-sided test, or require the direction explicitly.** Here the two-sided
  McNemar condition passed (p = 0.036) because the verifier was significantly *worse*
  (21 fixes, 38 breaks). Only the net condition blocked it. The next gate should test
  H1: fixes > breaks, or require fixes > breaks next to p.
- **Size the fuse from measured cost.** The estimate before the run was about half the real
  cost: about 0.0008-0.0010 USD per call (0.15 USD for 150 cases, from the token assumptions in
  `verifier-candidates.md`). The run billed **0.239 USD, 0.00159 USD per call** with
  `claude-haiku-4-5`, `intent_verifier/v1`, top-5 and one-sentence inputs. Whole conversations
  will cost more per call. The fuse held with margin only because it was set at 0.40.

## Hypotheses for a v2 verifier

None implemented. Each one is a new verifier version (a new prompt version where it applies)
and needs its own pre-registered gate, on validation first, with test kept for the final report.

1. **Show the classifier's top-1 or its probabilities.** This revisits the current design
   decision that the verifier never sees which candidate the classifier preferred, nor its
   probabilities (`src/convintel/pipeline/README.md`). The cost is anchoring, which the shuffle
   was meant to avoid.
2. **Few-shot Banking77 examples per candidate.** A few train utterances per label would carry
   the annotation conventions that one description sentence misses.
3. **Override only when the top-1 is clearly wrong.** Ask whether the top-1 fits, and pick
   another candidate only when the text contradicts it, instead of an open choice among five.
4. **A larger model** than `claude-haiku-4-5`, priced in `PRICES` before any run.
5. **Full conversations from the golden set (#35)** instead of single utterances, together with
   τ re-tuned at conversation level.

## Limitations

- **Single sentences, not conversations.** Each case is one Banking77 utterance. In production the
  verifier reads a whole redacted conversation, with more context and a different below-τ
  population (see [`verifier-candidates.md`](verifier-candidates.md#single-utterances-versus-whole-conversations)).
  The result says the verifier is harmful on single utterances. It does not show that it would be
  harmful on conversations.
- **Banking77 labels are annotation conventions.** Many breaks are pairs where an outside reader
  could argue either way. That favours the fine-tuned classifier by construction, but it is also
  the label set the product serves.
- **No Presidio.** Cases are marked `redacted=True` without running the redactor (Banking77 has
  no real PII). Production would redact first, which can change some utterances (amounts,
  dates).
- **Small sample.** 150 cases, 59 discordant pairs. The size of the harm is uncertain, but its
  direction is not (p = 0.036).
- **One model, one prompt.** `claude-haiku-4-5`, `intent_verifier/v1`, descriptions v3, at
  temperature 0. A different prompt (for example one that defers to the top-1 unless the text
  clearly contradicts it) would be a new prompt version and a new pre-registered gate.
- **Re-measure on the golden set (#35).** The decision should be repeated at conversation level
  on the T06 golden set, together with τ, before the verifier is considered again.
