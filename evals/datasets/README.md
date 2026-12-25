# T06: synthetic evaluation conversations

## Status and scope

The target for `golden-v1` is **150 conversations in English: 100 chat and 50 voice**, covering
the 77 Banking77 intents. There are 73 intents with two examples and four with one; every intent
appears at least once in chat. There is no full intent × channel coverage.

The artifacts in `data/synthetic/candidates/` are **candidates**, not a golden set.
`golden-v1` is exported only when all 150 samples meet the quotas, pass the judge and have a
current human approval. The reviewer is **Ander**, not the coding agent or another LLM. The pilot and the
human review are explicit gates: generating the rest requires the user's OK.

This delivery is evaluation only. It does not implement synthetic train/dev splits or training;
T03 trains on the real Banking77. Nor does it implement the T11 eval runner/CI gate.

## Label-first generation

Generator **3.4.0 / schema 3** uses `prompts/synthetic/v5.yaml` and `prompts/synthetic_judge/v4.yaml`, which
share labeling guide v2 (section "Generator 3.4"); the judge is `claude-sonnet-5-5`, which passes
gate v3 (26/26 twice), and the generator is still Haiku.
Generator **3.3.0 / schema 3** used scenario plan v4 with taxonomy v2, `prompts/synthetic/v4.yaml`
and `prompts/synthetic_judge/v3.yaml`, which share labeling guide v1 (section "Generator 3.3").
Generator **3.2.0** used **scenario plan v4** (below), `prompts/synthetic/v3.yaml`
(per-turn structured output against a skeleton built by code) and the blind judge
`prompts/synthetic_judge/v2.yaml`. Neither 3.1 nor 3.2 changes prompts, so the judge's control
gate remains valid. Generator 3.1.0 used plan v3 and 3.0.0 used plan v2.
The prompts `synthetic/v1`, `synthetic/v2`, `synthetic_judge/v1` and the pilots v1, v1.1 and v2 are
historical and immutable. The reader preserves their original fields and hashes, but they are not eligible
for review or golden. There is no implicit label conversion.

**Scenario IDs.** The prefix identifies the **scenario plan**, not the generator version
(which is recorded in `run.json` and in `provenance`). The generator 3.0.0 pilots use plan v2 and
keep `synth-v2-<seed>-<index>`, so that they can be compared on the same scenarios. Plan v3 changes
labels and PII, so its samples use `synth-v3-<seed>-<index>`: the same index is not the same
scenario in both plans. Plan v4 (generator 3.2) uses `synth-v4-<seed>-<index>`.
`scenarios.legacy_scenarios(seed)` reproduces plan v2 and `scenarios(seed, plan=3)` plan v3; the
tests check that they match the stored candidates of each pilot.

`scripts.synth.scenarios` builds the whole plan of 150 scenarios before calling the LLM.
Each intent has a short definition, written in code in `INTENT_DESCRIPTIONS`, stored
with the sample and sent to the generator and the judge. They are reviewable operational definitions, not
utterances or supposedly official Banking77 definitions.

### Scenario plans v3 (generator 3.1) and v4 (generator 3.2): plausibility per intent

`scripts/synth/plausibility.py` explicitly classifies the 77 intents (a test requires exact
coverage) by **kind** and **PII family**. Sampling happens only within these rules, so the
generator never receives a contradictory target; `ScenarioV3` validates them again.

| Kind (intents) | Escalation | Start | End if resolved | End if unresolved |
| --- | --- | --- | --- | --- |
| info (22): product or policy questions | never | v3: neutral:positive 4:1 · **v4: neutral** | v3: positive:neutral 1:1 · **v4: positive** | v3: neutral:negative 3:2 · **v4: does not exist** |
| problem (37): something has failed | yes | negative:neutral 3:1 | positive:neutral 4:1 | negative:neutral 7:3 |
| request (18): the customer asks for an action | yes | neutral:negative:positive 6:3:1 | positive:neutral 3:1 | negative:neutral 1:1 |

Escalations always start negative and, if they are not resolved, end negative. The three
unresolved neutral→positive cases are assigned to info/request in v3 and only to request in v4, never
with escalation.

**Plan v4.** The 3.1 pilot showed that informational questions failed in every attempt when
the target was an unresolved question, a positive start or a neutral end after the answer. In v4,
informational questions start neutral, **are always resolved** and end positive.
To keep `resolved` at 75/75, the 75 unresolved ones fall on problem/request. With seed 42
(`data/synthetic/plans/plan-v4-seed42.json`): 42 info resolved; problem 20 resolved and 52
unresolved; request 13 and 23. **Limitation:** golden-v1 contains no informational questions that are unresolved
or that have a positive start or a neutral end, and problems are skewed towards unresolved (72%).
Resolution or sentiment metrics conditioned on the intent kind inherit that bias.

| PII family | Types allowed in addition to identity (name, phone, email) |
| --- | --- |
| card (33): card, ATM, card payments and card refunds | `CREDIT_CARD` |
| bank (12): transfers, receiving money, direct debits | `IBAN_CODE`, `ACCOUNT_NUMBER` |
| topup (3): pending, failed or reverted top-up | `CREDIT_CARD`, `IBAN_CODE` |
| account (11): details, closure, verification, deposits | `ACCOUNT_NUMBER`; also `IBAN_CODE` in `terminate_account` and `verify_source_of_funds` |
| general (18): product and policy | — |

The types of each scenario are chosen with a deterministic greedy algorithm that balances counts, starting
with the scenarios that have the fewest options. The exact quotas are kept: 100 chat / 50 voice, coverage
73×2 + 4×1 with every intent in chat, `resolved` 75/75, 30 escalations (20 chat / 10 voice, only
problem/request), 30 controls without PII, 240 full values and 30 `last_four` confirmations. Sentiment
has no exact quota: it is sampled with these weights.

Distribution of the 150 with seed 42 (`plan-v3-seed42.json`; plan v4 has the same totals per type):

| PII type | Plan v2 | Plan v3 |
| --- | ---: | ---: |
| `EMAIL_ADDRESS` | 54 | 45 |
| `CREDIT_CARD` | 53 | 45 |
| `PERSON` | 34 | 45 |
| `PHONE_NUMBER` | 33 | 45 |
| `ACCOUNT_NUMBER` | 34 | 34 |
| `IBAN_CODE` | 32 | **26** |

IBAN drops because it is plausible in only 17 intents. `last_four` confirmations: card 13,
phone 7, IBAN 5, account 5 in v3, and card 10, phone 8, account 8, IBAN 4 in v4. Intent
kinds in the plan: problem 72, info 42, request 36.

```bash
uv run python -m scripts.synth.scenarios --seed 42 --output data/synthetic/plans/plan-v4-seed42.json
```

### Replacement and survivorship bias

If a slot exhausts its three attempts, it is **rerolled within its stratum** up to twice
(`scenario.reroll`, `Attempt.reroll`). Intent, channel, `resolved`, escalation,
start/end, PII types and positions, and `last_four` are kept. Persona, verbosity,
noise, number of turns and PII values are drawn again, with `sample_seed = H(seed, index, reroll)`. The quotas are
preserved exactly. If two rerolls do not succeed, the slot stays in `unfilled_indices`, with a
nonzero exit code; labels, intent and channel are **never** changed to fill it. A systematic
failure in a stratum points to a wrong plausibility rule: the plan is corrected with a
new version. The 120 s per sample cover the whole slot, rerolls included, with a maximum of 9 attempts.

Since 3.2, if the three base attempts (`reroll=0`) are judge rejections that share at least one
failed field, the slot is **not rerolled**. It stays unfilled and `report.json` records it in
`systematic_failures` (ID → common fields). In the 3.1 pilot, rerolling those cases cost 27
attempts without rescuing any.

Rerolls can favour "easy" attributes. That is why `report.json` publishes `rerolled_ids`,
`admitted_free_attributes` and `rejections_by_stratum`: attempts, rejections, rate, scenarios and exhausted
slots by channel, intent kind, PII family, `resolved`, escalation, start→end, with or without
PII, turns and reroll.

`--max-cost-usd` (no limit by default) stops the run before the next attempt when the
invocation's spend reaches the limit, or when there is unknown paid cost. It saves the ledger and
report (`stopped_reason=max_cost`) and is resumed with `--resume`. It can overshoot by at most the
cost of one attempt.

### Sampling rules v2 (historical plan, generators 2.0 and 3.0)

- Sentiment: `start_sentiment` and `end_sentiment` of the **customer's first and last turn**.
  Values: `negative`, `neutral`, `positive`. No labels are assigned to intermediate turns.
  The T02 `SentimentOutput` contract is not modified; these are dataset labels.
- `resolved`: 75 true and 75 false, shuffled by seed; emotions are conditioned
  on resolution and escalation instead of being sampled independently.
- `escalation_requested`: 30 explicit requests by the customer, not risk or a handover that
  took place. All start negative. If they remain unresolved, they end negative.
- Without escalation, the start is sampled with weights negative:neutral:positive = 5:4:1.
- With resolution, the end is sampled with weights positive:neutral = 4:1.
- With neither resolution nor escalation, the end uses weights negative:neutral = 7:3, except for **three
  of the 75 unresolved cases (4%)**: they start neutral and end positive because of the help
  received, without claiming that the problem is resolved. They never belong to escalations.
- Three or four customer turns (6 or 8 in total), alternating with the agent. The schema
  requires the exact number; the validator also enforces limits of 6–10 turns.
- 30 controls without PII; the others have two full values. Each token has a turn and
  speaker fixed by code and must appear **exactly once** in that position.
- All full PII belongs to the customer, in turns 0 and 2. In 30 scenarios a partial
  confirmation by the agent is added in the turn after the original value: only its last
  four digits, computed by code and linked to the source through `source_token`.
- Personas: a customer new to mobile banking, experienced or busy; short/medium verbosity;
  light noise or none. Noise is not applied after PII is inserted.

All LLM access goes through `LLMClient.structured()`. The model writes turns; it does not decide or
replace labels. None of the prompts contains Banking77 utterances. A judge
failure causes rejection/regeneration with the **same scenario**, never a label adjustment.

### Per-turn skeleton (v3)

`schema.skeleton(scenario)` fixes in code, for each turn, `turn_index`, `speaker`, the exact
placeholders it must contain (possibly none) and short hints: PII type,
last-four-digits confirmation and the sentiment of the customer's first/last turn. The model
returns a list `{turn_index, speaker, text}` of exact length. `validation.skeleton_errors`
checks length, index, speaker and that each turn contains **exactly** its placeholders, once
each, and no others. On a mismatch, **one** repair call is made: the code
sends the specific errors and the previous answer as data in a `<repair>` block; the versioned
prompt says how to use it. If it still fails: `skeleton_mismatch`. The other causes
(repetition, unowned PII, lexical escalation, judge) are rejected without repair. The repair uses
up the same sample deadline.

### Commands

From the root, with Ollama and `qwen3:8b` already available:

```bash
uv sync
uv run python -m scripts.synth.generate --n 10
```

Default: Ollama provider, model `qwen3:8b`, seed 42, a new destination ignored by Git
`data/generated/synthetic/run-<timestamp>` and up to three attempts per scenario within a
**total budget of 120 s per sample**: generation, client repairs/retries,
validation, PII insertion and judge share the same deadline. It is not restarted per attempt.
When it expires, `sample_timeout` is recorded, that sample is skipped and the run continues with the next one.
`--timeout` can lower it, not exceed 120. Resuming does not retry expired samples.
The initial loading of models/NER and the ledger's persistence are not part of that budget.

`reasoning` is disabled in Ollama for both generation and judge, through models
created by `convintel.llm.build_chat_model` and injected into `LLMClient`. The adapter sends it
as `think=false`; there is no direct SDK and no `Settings` change. Generation uses temperature
0.35 and the judge 0, in separate clients. The judge is independent of the generator:
`--judge-provider/--judge-model/--judge-model-revision` (by default, the same as the generator).
`run.json` and `report.json` record `model_id` and `judge_model_id`.
The CLI output contains IDs, accounting, causes and typed verdicts, never dialogues or PII.

To also record the model's known digest and scan names with the local model:

```bash
uv sync --group ml
uv run --group ml python -m scripts.synth.generate --n 10 --seed 42 \
  --model-revision 500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41 \
  --judge-provider anthropic --judge-model claude-haiku-4-5 \
  --ner-model en_core_web_lg --output data/synthetic/candidates/pilot-v3-qwen
```

The digest above identifies the model installed during T06, not every model with that
same tag. Verify it in Ollama before reusing it. If `--model-revision` is omitted, it stays
`unresolved`, not an invented hash. `model_id` is always recorded.

`--resume` accepts only the same seed, generator, prompt, model, lockfile and scan level;
it skips existing candidates and does not reset the budget of exhausted attempts. `--n` can be
raised up to 150 **only after the OK to the pilot**. Other directories are not overwritten.
Use a single writer process per directory; the JSONL files are synced after every record.
A corrupt line makes the read fail explicitly; it is neither ignored nor approved.

Anthropic is optional: `--provider anthropic --model claude-haiku-4-5`, with the existing key
in `Settings`. There is no paid fallback and no direct SDK. `config.py` and its defaults are not modified.
`--trace` enables the existing Phoenix setup. The CLI hides OpenInference inputs and outputs
before instrumenting, including invalid drafts. `synthetic.*` spans and shared
latency/error/token/cost metrics are emitted without text or review notes.

## Format and provenance

In each candidate directory:

| File | Contents |
| --- | --- |
| `run.json` | Immutable identity and configuration of the run. |
| `candidates.jsonl` | Authoritative ledger: `Sample(conversation, labels)`; preserves replacements. |
| `conversations.jsonl` | View of the current candidates; each line validates as `Conversation`. |
| `labels.jsonl` | `Annotation` linked by ID: scenario, PII, status and provenance. |
| `attempts.jsonl` | Automatically accepted/rejected attempts, latencies, tokens and causes. |
| `report.json` | Actual distributions, rejections, costs and pending quotas. |
| `review.jsonl` | Append-only human ledger, created only when reviewing. |

`accepted` means **validators and judge passed**, never human approval.
The report stores `human_approved` at the time it is generated; the current source for review is `review.jsonl`.
Distributions are computed only over admitted candidates. Rejections are not published
as samples: they keep their cause, phase, accounting and, if the judge answered, its verdict.

Each sample contains the global and per-sample seed, intent definition, PII positions,
generator/schema version, model and revision, prompt/hash, `uv.lock` hash, temperature,
configured reasoning, attempt, tokens, cost and latency. IDs and the synthetic start do not depend
on the clock. `labels.judge` stores model/revision, prompt/hash, temperature, `reasoning`, usage,
latency, hash of the masked input, the five observations with evidence indices,
`mismatched_labels` and `evidence_errors`. `provenance.repaired` indicates whether there was a repair.

`report.json` distinguishes the mutually exclusive categories `validator`, `judge`, `timeout`, `llm` and their
rates over all attempts. The detailed causes and `judge_failed_labels` make it possible to separate
intent, resolution, escalation and sentiment failures; the latter can overlap in
the same rejection. `sample_elapsed_s` adds up the attempts of each ID, rejections included, and
`timed_out_ids` identifies omissions. The token counters include both calls and
reported repairs; a timeout may have unreported usage.

Each attempt stores `generation_usage` and `judge_usage` (seconds, tokens and cost of that phase,
repairs included). `report.json` aggregates them in `phase_totals`, `phase_mean_per_scenario`
(over attempted scenarios) and `phase_per_admitted` (total cost divided by admitted samples), in addition
to `repairs` and `repairs_fixed`. If a paid call is interrupted, its cost is `null`.

The seed reproduces scenarios and PII with the pinned versions. **It does not promise to reproduce
the LLM's answer bit for bit**: the current client does not expose an inference seed.
Keeping the JSONL files is the way to reproduce the evaluation texts exactly.

## Textual and spoken PII

The model only receives tokens such as `[[PERSON_1]]`. After validating the draft, code inserts:

| Type | Origin |
| --- | --- |
| `PERSON` | Faker `en_US`, instance with a local seed; no source people. |
| `CREDIT_CARD` | Public Stripe test PANs, Luhn-valid; never used in payments. |
| `IBAN_CODE` | Public GB/DE examples of the IBAN format with a valid checksum; no bank lookups. |
| `PHONE_NUMBER` | Fictional NANP range `+1 202 555 0100–0199`. |
| `EMAIL_ADDRESS` | Identifiers generated under the reserved domain `example.com`. |
| `ACCOUNT_NUMBER` | Fictional identifiers with prefix 9900; not linked to accounts. |

The factories do not query records of people or accounts. A fictional name or number can
accidentally match an existing one: we do not claim that the checksums create sandbox
accounts or that the example IBANs are usable. Do not contact or transact with these values.

Each value stores `canonical_value`, `spoken_form` and `surface_form`. In chat the surface
is canonical. In voice, numbers are expressed digit by digit; emails are spelled out with `at`, `dot`,
`dash` or `underscore`; IBANs combine spoken letters and digits. Names remain as names.
The TTS reads that same surface: there is no hidden later transformation.

Each occurrence has a type, turn, token and offsets `[start,end)` in **Python characters of the original
text of that turn**, not bytes or positions in `Conversation.text`. In v2 each token has
a single occurrence and location; v1 repetitions are kept only as historical data.
`text[start:end]` must be exactly the stored surface; `score=1` expresses a known
insertion, not a detector's confidence. Voice offsets are also exact for their spoken source
text, but they are not reused on a different ASR transcript.

A `Placement` fixes `turn_index`, `speaker`, `exposure` and `source_token`. For
`last_four` values, the canonical value is only that suffix; they are never invented separately. Full
values are not allowed in the agent's voice, not even outside placeholders: their
normalised forms are also searched for. Partial confirmations are annotated with exact offsets,
but they **do not count as a full card/IBAN/phone/account** for recall. Filter
`exposure=full` values for that metric; measure partial confirmations separately.

### Evaluation after ASR

The evaluation design, which T11 will consume, distinguishes:

1. **PII on source text:** compare T02 spans with the exact reference offsets.
2. **End-to-end PII after ASR:** extract the values of the predicted entities using the
   offsets of the ASR text itself, normalise them and compare them with `canonical_value` by
   `(conversación, speaker, tipo, valor)`. Measure precision/recall at unique-value level;
   do not compare original offsets or turn indices with Whisper's. Report
   repetitions/occurrences separately, without inflating recall with the same repeated value.
3. PII that is lost or unrecognisable because of ASR is an end-to-end failure. If diagnosed, separate
   recognition error from detector error conditioned on the value actually being present.
4. Intent, resolution and escalation request keep the original human label.
   For start/end sentiment, group ASR segments by speaker and temporal overlap with
   the customer's first and last source turn using the `Conversation` enriched by TTS.
   Do not automatically equate the last ASR segment with the customer's whole last turn.
   No intermediate trajectory is evaluated and no labels are changed to accommodate ASR errors.

`pii.value_key` provides basic normalisation of case, punctuation, spoken digits,
`oh`, `double`/`triple` and spelled-out emails. It receives **one extracted value**, not the whole transcript.
It does not resolve every homophone or compound numeral: ambiguous cases require aligned
review, not silent fuzzy matching. The current T02 redactor does not recognise spoken numbers;
that is a limitation the set must reveal, not a reason to remove those examples.

## Validation and human review

Before the judge, the following are checked: contracts/schemas, turn limits and order, the exact position and speaker
of each placeholder, offsets, deterministic values and PII beyond the insertions.
Full PII from the agent and the literal appearance of the technical intent label are rejected.
Repeated turns and repeated blocks are rejected after normalising Unicode, case and
punctuation and masking PII. Cross-sample dedup also uses 5-gram Jaccard (0.85).
Exhausting attempts or time leaves pending indices and a nonzero exit code.

Then the **blind judge** (`synthetic_judge/v2`) is called, with a fresh context. It receives only the
masked dialogue and the `INTENT_DESCRIPTIONS` taxonomy; **never the target labels**.
It does not decide whether something "matches": it extracts what it observes (intent, `resolved`, `escalation_requested`,
sentiment of the customer's first and last turn), each value with evidence indices. The intent
is restricted in the schema to the 77 names. The code then compares observation and target;
any difference is `label_mismatch`, with no majorities. Judge v1, which returned `matches` per
target, read `false` targets as "not observed" and rejected valid samples.

The code validates the evidence (`invalid_evidence` if it fails): non-empty in all five fields and
existing indices; sentiment and escalation cite **only customer turns**, and the
start/end sentiment must include the customer's first/last turn. For `escalation_requested=false`
the judge cites the customer turns it reviewed, because an absence has no single turn.
Future/promised resolution does not count as completed. No free-form explanations or dialogue
text in the judge's output.

Only candidates that passed the judge are published. The observation is bound by SHA-256 to the
masked input and the taxonomy, and the human review to the hash of the complete sample;
modifying any of them makes the sample ineligible. `reviewable()` also compares observation and
scenario again. Review/export filter out candidates that have no judge or are rejected, outdated or historical.
Passing the judge **does not replace your approval**.

### Judge control gate

Before a judge is used in a pilot, `scripts.synth.judge_check` runs it on
`tests/synth/judge_controls.jsonl`: ten hand-written dialogues with `truth` (what the text
shows) and `targets`. Three satisfy every label; seven break **exactly one** field
(neighbouring intent, resolution only promised, completed resolution marked as open, escalation
only offered by the agent, request for a manager with target `false`, neutral start with a negative
target and a curt "ok, thanks" with a positive target). A judge passes only if it flags nothing in the
valid ones and flags exactly the broken field in the others, with valid evidence. It is a **gate,
not an accuracy estimate**: results are given as "x/10 controls".

```bash
uv run python -m scripts.synth.judge_check --provider anthropic --model claude-haiku-4-5 \
  --output data/synthetic/judge-checks/claude-haiku-4-5.json
```

Results (2026-10-18), `data/synthetic/judge-checks/`:

| Field: observed = truth | qwen3:8b | claude-haiku-4-5 |
| --- | ---: | ---: |
| intent | 10/10 | 10/10 |
| resolved | 9/10 | 10/10 |
| escalation_requested | 10/10 | 10/10 |
| start_sentiment | 10/10 | 10/10 |
| end_sentiment | 9/10 | 10/10 |
| **Controls passed** | **2/10** | **10/10** |
| Time / cost | 42.9 s / 0 USD | 21.1 s / 0.049 USD |

qwen3:8b almost always observes the correct value, but in 8 controls it cites agent turns as
evidence of absent escalation (and in one, of final sentiment), and in two it also flags a field that is not
broken. It does not pass the gate. **Haiku is the judge of both v3 pilots**, so they compare only
generators.

The base scan uses conservative patterns; `--ner-model en_core_web_lg` adds local detection
of PERSON, with no downloads during generation. Neither guarantees the absolute absence of PII.
Lexical evidence of supervisor/escalation does not prove its semantics: both limits make
human review mandatory. T02/T03 predictions are not used as ground truth, and
perfect T02 recall is not required to admit a sample.

### Ander's protocol

```bash
uv run python -m scripts.synth.review \
  --dataset data/synthetic/candidates/pilot-v3-haiku --reviewer ander --batch-size 10
```

For each sample, verify:

1. The main intent fits the taxonomy; there is no other competing main intent.
2. The **customer's** first and last turn match start/end; do not confuse the agent's
   courtesy with the customer's emotion. Also check the judge's observation and evidence.
3. Resolution and escalation request have explicit, non-contradictory evidence.
4. All PII comes from the visible insertions, with correct type and boundaries; there are no
   personal data invented by the model, placeholders or unlabelled values left.
5. Naturalness, diversity, consistency of repetitions and, in voice, intelligibility of surfaces.
   Listen to the regenerated audio before approving a voice sample for the full golden set.

Actions: `a` approve, `r` reject, `n` note, `s` skip, `q` quit. Reject/note require a reason.
A note is not an approval and does not revoke an earlier decision. To revoke, use reject with
`--revisit`. The CLI shows previous notes and skips terminal decisions when resuming. Each event
records ID, SHA-256 of the complete candidate, reviewer, action, note and UTC date. A modification
invalidates the decisions on the previous version. Do not include real PII in notes.

Rejected candidates stay in the history. To explicitly replace the rejected
index N, repeat the original generation command with `--resume --regenerate-index N`.
It accepts only indices rejected by a person; it does not replace approved or pending ones. It keeps
the scenario, assigns new attempts and requires the new version to be reviewed again. If
`--review-jsonl` is used for an alternative path, pass the same path to review, generation and export.

After generating and approving the 150 samples:

```bash
uv run python -m scripts.synth.review \
  --dataset data/synthetic/candidates/pilot-v3-haiku --reviewer ander \
  --export data/synthetic/golden-v1
```

The exporter requires a passed/current judge, human approval, quotas, dedup and hashes. It then writes conversations,
`approved` labels, approvals and a manifest. It does not overwrite an existing version. The review
hash corresponds to the original record with `status=candidate`; the status change in
the published view does not represent a different review. Without 150 approvals, golden-v1 does not exist.

## Banking77 and leakage

**The generator does not read or use Banking77 utterances from any split**: there are no
test or train examples in prompts, few-shot, generative validators or instructions to the model.
It uses only the names of the 77 classes published in the metadata of
[PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77/blob/796a4623935746f71378f0ebd435635a8ce08e50/README.md),
revision `796a4623935746f71378f0ebd435635a8ce08e50`, CC BY 4.0. Their exact names are kept,
including `Refund_not_showing_up` and `reverted_card_payment?`. Attribution: PolyAI, Casanueva et al.,
*Efficient Intent Detection with Dual Sentence Encoders*, 2020.

The audit is independent and is never imported from the generator:

```bash
uv run python -m scripts.synth.audit \
  --conversations data/synthetic/candidates/pilot-v3-haiku/conversations.jsonl \
  --banking77-test-csv /ruta/al/test.csv --output data/generated/holdout-audit.json
```

It does not download data: it receives the local test snapshot used by T03. It compares only customer
turns, normalising Unicode, case, whitespace and punctuation. It stores the test hash,
number of rows and references to matches, never their texts. It does not certify semantic similarity
or rule out memorisation in the LLM's pretraining.

The offline fixture `tests/synth/banking77_test_fixture.jsonl` contains the first three
test utterances of `PolyAI-LDN/task-specific-datasets`, revision
`9d081458ff52e53cf7e848f414e6e9344e4e6696`, file `banking_data/test.csv`, CC BY 4.0.
Only the audit tests use it. They check both the detection of a deliberate copy
and the absence of matches in the versioned generated JSONL files. Three rows do not replace
the audit of T03's complete snapshot.

## Regenerable audio, versions and licences

No WAV files, models, LFS or DVC are versioned. `data/generated/` is already ignored by Git.
First, explicitly download the two pinned models; loading for inference never downloads:

```bash
uv run python -m scripts.synth.audio --download-voices --voices-dir data/generated/voices
uv sync --group ml
uv run --group ml python -m scripts.synth.audio \
  --dataset data/synthetic/candidates/pilot-v3-haiku/conversations.jsonl \
  --voices-dir data/generated/voices --output data/generated/synthetic/pilot-v3-haiku
```

The second command can also consume the published golden set. It does not call the LLM. It produces
PCM16/16 kHz WAV files with the customer on the left, the agent on the right and 250 ms of silence between turns.
The other channel stays silent. It emits `conversations.jsonl` with a local `audio_uri` and timestamps
measured in frames, directly usable by T01's `WhisperTranscriber`. It does not invent ASR confidence.

`manifest.json` records the Piper version, revision/IDs and hashes of models and configurations,
speaker IDs, synthesis parameters, SHA-256 per WAV, duration, render time and hash of the
source/enriched JSONL. Two different models provide different voices. `noise_scale=0` and
`noise_w_scale=0` reduce randomness; platform or runtime differences can alter bytes.
Regenerating creates a new directory and its manifest, without overwriting an earlier reference.

| Role | Model / voice | Dataset and licence |
| --- | --- | --- |
| Customer | `en_US-ljspeech-high`, single voice | [LJ Speech](https://keithito.com/LJ-Speech-Dataset/), public domain. |
| Agent | `en_US-libritts-high`, speaker 0 / `p3922` | [LibriTTS](https://www.openslr.org/60/), CC BY 4.0. Attribution: Heiga Zen et al., *LibriTTS: A Corpus Derived from LibriSpeech for Text-to-Speech*, 2019, Google. |

Both models were trained from scratch according to their model cards; the Lessac and Ryan
voices, with research or non-commercial conditions, were not chosen. Models published by
`rhasspy/piper-voices`, whose metadata declares MIT; pinned revision
`c10ece1aade47bb51c153c893d14e5bf8e5b7117`. Attribution to authors and datasets is kept.
Complete model cards and SHA-256 are in `scripts/synth/voices.py` and in each manifest.

The **Piper 1.3.0 engine** uses GPL-3.0-or-later; do not confuse the engine's licence with that of the
voices/datasets. Neither the engine nor its weights are redistributed in this repo. `piper-tts==1.3.0` is
added to the optional `ml` group, with lazy loading and CPU execution. Faker `37.8.0` (MIT) belongs
to `dev` as a preparation/testing tool. `tzdata==2025.2` is also pinned in `dev`
because Faker requires it and the resolver had selected a version published the day before;
a verified release from 2025-03-23 is preferred. No Faker dates or time zones are used.
No dependencies were added to the base service, nor provider SDKs or audio libraries:
PyAV/numpy and `wave` are reused.

## Generator 3.4 (2026-10-25): labeling guide v2 and gate v3

**Decision on `ctl-10`.** "That's annoying" is an explicit expression of frustration, even if
mild, so the control is correct and judge v3 was wrong. Instead of replacing the control, the
rule is made explicit. Guide v1 and the prompts that embed it do not change.

**Guide v2** (`evals/datasets/labeling-guide-v2.md`): it is v1 plus the rule "Any explicit expression
of negative emotion counts as negative, however mild (…). Calm factual reporting without such words
is neutral." and one example of each case. It is embedded verbatim in `prompts/synthetic/v5.yaml` and
`prompts/synthetic_judge/v4.yaml` (bound to taxonomy v2). A test checks that v2 adds only
those three lines.

**Gate v3** (`tests/synth/judge_controls_v3.jsonl`): these are the 22 controls of v2, byte for byte,
plus 4 borderline sentiment controls written with words different from those of `ctl-10` and of the
guide's examples:
- mild negative: `ctl-23`, valid start, and `ctl-24`, broken end, in which the target says neutral;
- calm neutral: `ctl-25`, valid start, and `ctl-26`, broken start, in which the target says negative.

Result with Haiku and judge v4 (`data/synthetic/judge-checks/claude-haiku-4-5-gate-v3.json`):
**25/26, does not pass** (0.164 USD, 64 s). By field: intent, resolved, escalation and start 26/26;
end 25/26. `ctl-10` now passes. The only failure is `ctl-24`: the customer's last turn expresses
a mild concern ("I'm a little concerned it will happen again"), and the judge reads it as
neutral. The new rule is applied in the first turn (`ctl-10`, `ctl-23`), but not in a mildly
negative closing that follows a resolution. Following the agreed rule, neither prompts
nor controls were adjusted, and the prediction, the re-judge and the regeneration were not run.

**Change of judge model: Sonnet.** Haiku's failure on `ctl-24` is a "resolved → neutral
end" bias (the same pattern as the slots of the 3.2 run). Guide v2 already says "any explicit
expression of negative emotion", without limiting it to the first turn, so the specification is clear and
what fails is the model's capability, not the guide. That is why only the judge's model changes, to
`claude-sonnet-5-5`, with the same prompt v4 and the same gate v3. The generator is still Haiku.
Two changes in `src/convintel/llm` were needed, approved by Ander: the Sonnet price
(2/10 USD per million tokens) and not sending `temperature` to the models that reject it.

**The Sonnet judge is not deterministic.** Sonnet 5.5 rejects a temperature other than the
default, so it runs with the provider's. The reports record it as `judge_temperature: null`
(and `temperature: null` in each verdict). That is why the gate was run twice:
`claude-sonnet-5-5-gate-v3-run1.json` and `-run2.json`, **26/26 in both** (0.407 USD and 60 s
each). The two runs give the same values in all 130 fields and differ only in the evidence
turns cited in 13 fields, all valid. Two runs do not measure variability: they only
rule out that the pass depends on one favourable run.

**Local prediction** (`scripts/synth/predict_flips.py`, free, registered before the re-judge
in `data/synthetic/predictions/rejudge-full-v3.2-haiku.json`). It uses simple lexicons on the 132
candidates and writes no text. For intent it gives an upper bound: the candidates whose description
changed in taxonomy v2.

**Re-judge with Sonnet** (`data/synthetic/candidates/full-v3.2-haiku-rejudge-j4-sonnet/`, judge v4,
default temperature): **85 are kept and 47 flip**, all because of a label mismatch and
none because of evidence or an error. Cost 2.12 USD (previous estimate 2.07), 318 s.

| Field | Predicted | Actual | Hits by index | Actual direction |
| --- | ---: | ---: | ---: | --- |
| intent | 31 (bound) | 2 | 0 | `extra_charge_on_statement` → `card_payment_not_recognised` (2) |
| resolved | 5 | 9 | 2 | false → true (9) |
| escalation | 0 | 0 | 0 | — |
| start | 36 | 30 | 30 | negative → neutral (30) |
| end | 27 | 10 | 6 | positive → neutral 8, negative → neutral 1, neutral → positive 1 |

- Four candidates flip in two fields.
- No field exceeds 2 × predicted + 5.
- The two intent flips are on descriptions that did **not** change between v1 and v2
  (`synth-v4-42-079`, `synth-v4-42-092`): they are due to the judge's model, not to the taxonomy.
- The 30 start flips are all negative → neutral and all were predicted: generator
  3.2 wrote calm openings for negative starts, and with guide v2 that tone
  is neutral.

**Stop before regenerating:** 47 flips exceed the agreed limit of 45, so nothing was
regenerated or merged. After the re-judge, 12 intents are left without candidates, in addition
to the 5 that were already missing.

**Ander's decision (2026-10-25): the 47 flips are accepted** as the expected effect of guide v2.
- No field exceeded its own limit (2 × predicted + 5).
- The 30 start flips were all predicted.
- The total limit of 45 was an approximate figure, set before the prediction was available.

No data changes. The 47 flipped slots, plus the 18 unfilled ones, remain to be
regenerated. **Regeneration is postponed to November for budget reasons.** The two intent flips
(`synth-v4-42-079` and `synth-v4-42-092`) are reviewed by hand first.

**Human review of the two intent alarms (Ander, 2026-10-25): the judge is right in both.**
In both, the customer does not recognise the charge, which is `card_payment_not_recognised`, and nothing indicates an
additional fee on a known purchase. The start of 079 is a calm report, so
the judge is also right about neutral. The earlier Haiku judge had wrongly accepted them.
**Root cause in the taxonomy:** the description of `extra_charge_on_statement` says "unexplained",
which overlaps with "not recognised" in `card_payment_not_recognised`.

**Pending for November, before regenerating:**
1. Audit that pair against the Banking77 train split, locally.
2. If the overlap is confirmed, create the v3 intent descriptions as a new version, without
   touching v2, with a new judge bound to them.

**Audit of the pair (2026-10-29, local, no calls).** Banking77 train split in the local
cache (9,993 utterances); counts by simple regular expressions, without storing texts.

| Trait | `extra_charge_on_statement` (166) | `card_payment_not_recognised` (168) | `card_payment_fee_charged` (187) |
| --- | ---: | ---: | ---: |
| Amount of one unit (£1, $1, "a pound") | 125 | 0 | 0 |
| "extra", "additional", "overcharged" | 94 | 1 | 69 |
| "fee" | 50 | 0 | 138 |
| Pending or held | 20 | 1 | 2 |
| Did not make it or does not recognise it | 10 | 130 | 1 |
| Unknown merchant or name | 1 | 20 | 3 |
| Fraud or someone with access | 2 | 24 | 0 |
| Freeze or cancel the card | 0 | 12 | 0 |
| Paid with the card | 0 | 18 | 117 |

- **The overlap is confirmed.** `extra_charge_on_statement` is about a small extra charge or
  fee, almost always of one unit and sometimes pending, with no purchase or merchant behind it; only 4 of
  166 mention no amount, "extra" or "fee". `card_payment_not_recognised` is about a payment to a
  merchant that the customer did not make or does not recognise, often with fear of fraud, and never names an
  amount or a fee. v2 does not capture the dominant trait of the first ("unexplained" and "on the
  statement" are precisely what they share). The real grey area is small: 21 examples of
  `extra_charge_on_statement` say they do not recognise the charge, and 19 of them cite the amount of one
  unit; 30 of `card_payment_not_recognised` speak only of a "strange" or "random" payment.
- **Second overlap, of wording:** `card_payment_fee_charged` v2 says "unexpected extra fee".
  Its examples are anchored in paying with the card (117/187), which never appears in
  `extra_charge_on_statement`. Excluding it in the latter's description is enough; that of
  `card_payment_fee_charged` does not change.
- **No overlap:** `cash_withdrawal_not_recognised` (131/160 cite cash or an ATM) and
  `direct_debit_payment_not_recognised` (130/182 cite "direct debit") are anchored in their channel,
  as are the two "unexpected" exchange-rate intents (163/167 and 125/163 cite the rate).

**Taxonomy v3 (proposed, not connected).** `INTENT_DESCRIPTIONS_V3` in
`scripts/synth/taxonomy.py`: it is v2 with two new descriptions.
- `extra_charge_on_statement`: "A small extra charge or fee, often about one unit of currency and
  sometimes still pending, shows on the statement and the customer asks what it is for; not a
  payment to an unknown merchant, a fee caused by using the card to pay, or a duplicate."
- `card_payment_not_recognised`: "The customer says they did not make a card payment to a merchant,
  or do not recognise the merchant, and may fear that someone else is using the card; a small extra
  charge of unclear origin belongs elsewhere."

Neither contains a Banking77 utterance or shares 6 consecutive words with one
(`scripts.synth.audit --descriptions-against … --taxonomy-version 3`, the same 13,069 local
train and test utterances). v3 stays out of `DESCRIPTIONS`, so no prompt, generator,
judge or scenario can use it yet. A test checks this. "One unit" is a trait of
Banking77, not of banking in general; it is accepted because the goal is to label as Banking77 does.

**Affected candidates.** The 6 plan v4 slots of these three intents already have a candidate.
With v3 the descriptions of 4 of the 132 change, and of none of the 85 kept:
- `synth-v4-42-079` (chat) and `synth-v4-42-092` (voice), of `extra_charge_on_statement`: they are the two
  intent alarms and are already among the 47 flipped.
- `synth-v4-42-029` (voice) and `synth-v4-42-048` (chat), of `card_payment_not_recognised`: they flipped
  only in the start. The Sonnet judge confirmed their intent.

**Ander's decision (2026-10-29): v3 is accepted as proposed**, including the wording of
"one unit", because labeling follows Banking77 and this is documented here. v3 stays unconnected
until steps 1 and 2 of the plan are completed.

**November plan, in this order:**
1. Labeling guide v3: v2 plus this pair in "Confusable intents", with the v3 descriptions.
2. New versions of the generator and judge prompts, bound to the v3 descriptions and to
   guide v3. Earlier prompts and judges do not change.
3. New gate: the controls of gate v3 plus one valid and one broken control for this pair.
   It has to pass every control, with the same rules: if it fails, neither prompts nor
   controls are adjusted and the work does not continue.
4. Regenerate the 47 flipped slots and the 18 unfilled ones.

## Generator 3.3 (2026-10-20): labeling guide v1 and gate v2

**Labeling guide.** `evals/datasets/labeling-guide-v1.md` is immutable and is embedded verbatim
in `prompts/synthetic/v4.yaml` (generator) and `prompts/synthetic_judge/v3.yaml` (judge); a test
checks this. It defines resolution, sentiment, courtesy, escalation and evidence, and describes the families
of confusable intents. Changing a rule requires a guide v2 and new prompts.

**Change in the definition of "resolved"** (aligned with first-contact resolution). Previously, every
future or pending action counted as unresolved. Now a refund **processed** with a timeframe, a
card ordered or a PIN reset count as **resolved**: only processing or delivery time
remains. Investigations, dispute decisions, follow-up calls and handovers to
another team or person **remain unresolved**. An escalation is resolved only if the person who
receives it resolves it in the same conversation. Sentiment is the customer's tone, not the topic;
calmly reporting something bad is neutral, and courtesy ("thanks", "ok", "bye") is neutral.

**Taxonomy v2.** The 77 descriptions were audited against Banking77 train examples (locally).
21 change:
- Four because the examples contradicted them:
  - `get_physical_card` is about the PIN of a new card (105/106 examples), not about getting the card;
  - `apple_pay_or_google_pay` is mostly about top-ups (103/126);
  - `virtual_card_not_working` includes disposable cards;
  - `visa_or_mastercard` includes asking for a specific network.
- Fourteen to disambiguate confusable families.
- Three only so as not to share 6-grams with any Banking77 utterance.

No v2 description contains a Banking77 utterance or shares 6 consecutive words with one
(`scripts.synth.audit --descriptions-against`, 13,069 local utterances). v1 shared 6-grams in 4
descriptions. Each judge version is bound to its taxonomy (judge v2 to v1, judge v3 to
v2), so old verdicts remain verifiable. **Known simplification:**
`get_physical_card` keeps its kind (request) and its PII family (general), defined when it was
believed to be about getting a physical card.

**Upper bound.** Admitted candidates are the cases in which generator and judge, applying the
same guide, agree with the target. Real ambiguous conversations do not pass that filter, so
the metrics on golden-v1 are an upper bound for them.

**Gate v2** (`tests/synth/judge_controls_v2.jsonl`): these are the 10 earlier controls, unchanged
(none changes label with the guide), plus 12 new ones. There is one valid control and another broken in a single
field for: neutral, calm start in a problem; processed refund with a timeframe; request left
unresolved by an explicit obstacle; final turn of courtesy only; confusable pair
(`top_up_by_card_charge`, and the PIN of `get_physical_card` versus `order_physical_card`); and
escalation resolved by the supervisor in the conversation.

Result with Haiku and judge v3 (`data/synthetic/judge-checks/claude-haiku-4-5-gate-v2.json`): **21/22,
does not pass** (0.145 USD, 53 s). By field: intent, resolved, escalation and end 22/22; start 21/22. The
only failure is `ctl-10`: the first turn "My automatic top-up didn't trigger yesterday even though my
balance went below the threshold. That's annoying." is negative in the control, and the judge reads it as
neutral. With the rule "calmly reporting a bad event is neutral; negative needs expressed
frustration", a mild "That's annoying" is borderline. Following the agreed rule, neither
prompts nor controls were adjusted, and the re-judge and the regeneration were not run.

## Full 3.2 run (2026-10-20): 150 plan v4 scenarios with Haiku

Before this run, the 3.2 pilot (`pilot-v3.2-haiku`, same first ten scenarios) admitted
10/10 in 13 attempts (0.12 USD, 80 s), with no unfilled slots or strata with 100% rejections,
and work continued. Full run: seed 42, Haiku generates and judges, `--max-cost-usd 5` (not
reached), local NER, no audio. Artifacts in `data/synthetic/candidates/full-v3.2-haiku/`.
**They are candidates, not golden-v1: 0 human approvals.**

| Metric | Value |
| --- | ---: |
| Admitted (validators + judge) | **132/150** |
| Unfilled slots | 18: 15 systematic failures and 3 after exhausting rerolls |
| Attempts / rejections | 264 / 132 (judge 100, `unowned_pii` 17, `escalation_evidence` 15) |
| Failed fields according to the judge | resolved 46, start 38, end 21, intent 13, escalation 4 |
| Skeleton repairs | 22, all fixed |
| Rerolls | 10 slots, 7 rescued |
| Generation per slot / per admitted | 7.6 s · 0.0075 USD / 8.6 s · 0.0086 USD |
| Judge per slot / per admitted | 3.4 s · 0.0080 USD / 3.9 s · 0.0091 USD |
| Total cost and time | **2.34 USD · 27.8 min** (previous central projection: 2.0–2.8 USD) |

Quotas of the admitted samples against the plan: chat 88/100, voice 44/50; resolved 64/75, unresolved 68/75;
escalation 28/30. **5 intents are missing**, without any candidate (`change_pin`, `get_physical_card`,
`lost_or_stolen_phone`, `request_refund` and `top_up_by_card_charge`), so intent
coverage is not met. golden-v1 cannot be exported until those slots are resolved.

Rejection by stratum (attempts / rate / exhausted slots): info 52 / 23% / 2; problem 130 / 50% / 7;
request 82 / **67%** / 9. By sentiment: neutral→neutral 30 / **90%** / 4; positive→neutral 6 /
83% / 1; negative→positive 51 / 71% / 3; negative→negative 59 / 25% / 0. With 4 customer turns
rejections reach 59%, compared with 39% with 3. No stratum reaches 100%.

Patterns in the unfilled slots, to be decided before completing:
- **Neutral start in problem** (17, 33, 35, 144): the judge reads the first complaint as negative.
- **Unresolved request** (12, 62, 81, 90): the judge sees the action completed, including two rare
  unresolved neutral→positive cases.
- **Confusion between neighbouring intents** (11 and 39 `top_up_by_card_charge`, 113 `get_physical_card`).
- **Neutral end after resolution** (42, 64, 136) and resolved escalations negative→positive (59, 99).

## Pilot 3.1 (2026-10-18): plan v3 with Haiku

First ten scenarios of plan v3, seed 42. Haiku generates and judges. `--max-cost-usd 0.50`
(not reached). Artifacts in `data/synthetic/candidates/pilot-v3.1-haiku/`. **7/10 admitted,
0 human approvals.** Because the plan changed, these ten scenarios are not those of the v3 pilot.

| Metric | Value |
| --- | ---: |
| Admitted / unfilled slots | 7 / 3 (005, 007, 008) |
| Attempts / rejections | 36 / 29, all `label_mismatch` from the judge |
| Rerolls / rescued | 3 slots / 0 |
| Failed fields | end 13, resolved 10, start 9, intent 1 |
| Generation per slot (mean) | 13.9 s · 0.0143 USD |
| Judge per slot (mean) | 8.0 s · 0.0187 USD |
| Cost per admitted (gen. + judge) | 0.047 USD |
| Total cost and time | 0.331 USD · 221 s |

| `intent_kind` stratum | Attempts | Rejections | Slots | Exhausted |
| --- | ---: | ---: | ---: | ---: |
| info | 27 | 27 | 3 | **3** |
| problem | 5 | 2 | 3 | 0 |
| request | 4 | 0 | 4 | 0 |

All problem/request scenarios were admitted, and no informational one. Each slot always fails
in the same field, in all nine attempts:
- **005** `receiving_money`, unresolved, neutral→neutral: the judge sees the question answered (`resolved`).
- **007** `fiat_currency_support`, positive start: the judge reads the first turn as neutral.
- **008** `visa_or_mastercard`, resolved, neutral end: the text ends positive.

Rerolling free attributes does not fix an implausible label combination, and
here it cost 27 attempts (~0.25 USD). The rules for info (unresolved question, positive start,
neutral end after an answer) need review before scaling up. That decision is still pending.
Admitted by attribute: 5/7 "busy customer", 6/7 with light noise and 5/7 with 3 turns;
the sample is small.

## Generator 3.0.0 v3 pilots, plan v2 (2026-10-18)

Same ten scenarios of seed 42, generator 3.0.0, local NER, a deadline of 120 s per
sample and **the same judge for both**: `claude-haiku-4-5` with `synthetic_judge/v2`. Only the
generator changes. Artifacts in `data/synthetic/candidates/pilot-v3-{haiku,qwen}/`. **0 human
approvals**: they are candidates pending review.

| Metric | Haiku generates | qwen3:8b generates |
| --- | ---: | ---: |
| Admitted (validators + judge) | **8/10** | 4/10 |
| Admitted on the first attempt | 5/10 | 1/10 |
| Attempts / rejections | 17 / 9 | 26 / 22 |
| Judge rejections (`label_mismatch`) | 8 | 14 |
| Validator rejections | 1 `escalation_evidence` | 6 `escalation_evidence`, 2 `skeleton_mismatch` |
| Failed fields according to the judge | start 4, end 3, resolved 2 | resolved 7, intent 5, start 3, end 2 |
| Repairs / fixed | 0 / 0 | 2 / 0 |
| Pending | 007, 008 | 000, 001, 004, 005, 006, 008 |
| Generation per scenario (mean) | 6.8 s · 0.0066 USD | 15.6 s · 0 USD (local) |
| Judge per scenario (mean) | 3.8 s · 0.0087 USD | 4.4 s · 0.0096 USD |
| Generation per admitted | 8.4 s · 0.0082 USD | 38.9 s · 0 USD |
| Judge per admitted | 4.8 s · 0.0108 USD | 11.1 s · 0.0240 USD |
| Total pilot cost | 0.152 USD | 0.096 USD |

The skeleton removes the PII failures that blocked v2: no rejection for
`pii_placement`/`placeholder_inventory` in 43 attempts. The remaining rejections are semantic and
are detected by the judge; there were no timeouts or LLM errors. qwen3:8b does not manage to write the explicit
escalation request (6/6 lexical rejections in 001 and 006). In both generators, scenario 008
(negative start in an informational question of `visa_or_mastercard`) always fails on the
initial sentiment, and Haiku tends to close with a positive end when the target is neutral (007).

Preliminary observations on Haiku candidates, **not review decisions**:
`001` feels forced because the PII plan requires an IBAN in a card top-up; in `003` the
agent offers to refer the case to the payments team, although the prompt asks not to offer escalation
(the customer's label is still correct); in `002` the positive end is moderate.
Nothing has been generated beyond these ten scenarios and no audio has been rendered.

## Pilot v2: blocking result (2026-10-04)

Exactly the first ten scenarios of seed 42 were run with Qwen3:8b
Q4_K_M, `reasoning=false`, local NER and a deadline of 120 s per sample. **None passed
the whole process**: there are no candidates to show as approved by the judge and no
samples available for human review. No additional cases were generated and no
criteria were relaxed to complete the quota. No new audio was rendered.

Artifacts: `data/synthetic/candidates/pilot-v2/{run.json,attempts.jsonl,report.json}`;
the `conversations.jsonl` and `labels.jsonl` views are deliberately empty. There is no
ledger of accepted candidates and no human review of this pilot.

| Metric | Result |
| --- | --- |
| Scenarios / attempts | 10 / 30 (three per scenario) |
| Admitted by validators and judge | 0 |
| Rejected by validators | 28/30 = 93.33% |
| Rejected by judge | 2/30 = 6.67%; 2/2 of those that reached the judge |
| Total rejection | 100% |
| Timeout / LLM errors | 0 / 0 |
| Accumulated attempt time | 119.889 s |
| Mean per attempt / per scenario | 3.996 s / 11.989 s |
| Reported input / output tokens | 25,933 / 5,190 |
| API cost | 0 USD |

Reasons: PII placement 13, placeholder inventory 11, repeated blocks 2,
repeated turn 1, PII not inserted by code 1, incompatible labels according to the judge 1,
and invalid judge evidence 1. Both verdicts flagged incompatibility in resolution
and escalation request; in one, the evidence for the final sentiment pointed to the agent.
The records store model, prompt, verdicts and hashes, not the rejected text.

| Index | Channel | Accumulated seconds |
| --- | --- | ---: |
| 000 | chat | 23.132 |
| 001 | chat, escalation | 11.202 |
| 002 | voice | 10.618 |
| 003 | chat | 10.687 |
| 004 | chat | 8.324 |
| 005 | voice | 15.103 |
| 006 | chat, escalation | 9.880 |
| 007 | chat | 10.967 |
| 008 | voice | 11.266 |
| 009 | chat | 8.711 |

The 119.889 s are the sum for the pilot, **not a global timeout**; each scenario stayed well
below its limit. The distributions of accepted samples are empty; they are not filled in with
the planned labels. V2 and the judge v1 prompt have already been used and remain
immutable from this trial onwards.

The request to show three samples that passed the judge remains blocked. Before
another pilot, the proposal is to fix the structure of each turn in the structured output as well
(or assemble it in code) and to check the judge's interpretation of boolean targets
with controlled cases. This result cannot be attributed to `reasoning=false` alone without
a comparative experiment. Any prompt change will require new versions, and the
next trial needs the user's OK; labels are not changed in order to accept texts.

## Historical pilot v1 (2026-10-04)

Machine: WSL2/Linux, RTX 5060 Laptop with 8151 MiB; Ollama `qwen3:8b` Q4_K_M, digest recorded
per sample; NER `en_core_web_lg` 3.8.0. **10 candidates, 0 human approvals** in
`data/synthetic/candidates/pilot-v1.1/`; the rest has not been generated and `golden-v1` has not been published.

The preflight `pilot-v1/`, generator 1.0.0, was aborted after eight completed, rejected attempts
(seven for length, one for escalation). It keeps its ledger and an interruption note;
the usage/latency of the in-flight attempt is unknown. An offline regression test reproduces the
problem: the schema allowed 6–10 turns even though the scenario required ten. Generator
1.0.1 fixes the exact length in the structured schema; the same ten scenarios were
repeated in a new directory, without changing labels or hiding the preflight.

| Metric of the 1.0.1 pilot | Value |
| --- | --- |
| Channels / intents | 7 chat, 3 voice; 10 distinct intents |
| Attempts / automatic rejections | 15 / 5 (33.33%) |
| Rejection causes | 1 LLM error from a timeout, 1 escalation, 1 PII inventory, 2 role order |
| Accumulated attempt time | 580.276 s (includes a timeout of 300 s) |
| Mean per candidate, rejections included | 58.028 s |
| Mean of the accepted attempt only | 22.556 s |
| Reported tokens, input / output | 7,995 / 13,226 |
| API cost | 0 USD, local Ollama |
| Resolved / unresolved | 3 / 7 |
| Escalation requests | 2 |
| Sentiment per customer turn | 26 positive, 5 neutral, 11 negative |
| PII spans | 24: card 5, IBAN 3, phone 3, email 6, account 3, person 4 |

The provider did not report the timeout's tokens: zero in that attempt means
**usage not received**, not an absence of computation. The counters are reported usage, not an
exact measure of the interrupted work. For paid providers, an LLM failure leaves the cost
as unknown (`null`) instead of assuming it is free. The generation measurement excludes
the initial NER load, model downloads and TTS; it is not a guarantee of future performance.

The three WAV files were actually rendered with Piper 1.3.0 on CPU: 109.0865 s of audio in
15.903 s of rendering by turns, excluding model loading. The reference manifest is
versioned as `audio-manifest.json`; the WAV files remain in `data/generated/synthetic/pilot-v1.1/`
and are ignored by Git. No real ASR inference was run in this pilot.

The pilot predates the preventive tzdata pin: it used 2026.5 and honestly keeps the hash of the
lock from that run. The final environment uses 2025.2; the tests regenerate all its PII with
the stored seeds and check exact equality. The historical fingerprints have not been rewritten.
A new experiment requires a new directory; `--resume` rejects a different lock.

**Automatic validation does not certify semantic coherence.** The preliminary inspection,
without recording decisions on Ander's behalf, found:

- `000`: sending money, although the scenario asks for `exchange_via_app`; several turns do not
  clearly express the assigned positive sentiment.
- `001`: repeats a block and uses a PAN as a form of address for the customer; the trajectory
  does not clearly match the position of the frustration either.
- `002`: `resolved=true`, but the agent only promises to close the account soon;
  several turns seem neutral, not positive.

These observations are not human approvals/rejections. The data are still candidates.
The recommendation is to review and adjust prompt/model before scaling up, and not to retouch their labels to
make them pass. The pilot checkpoint and its manifest must be kept when creating a new
experimental version. The user's OK is still pending for any extension.

## Limitations and verification

- English and the banking domain only; artificial texts and voices, not real traffic.
- One or two samples per intent do not support reliable per-class F1 estimates.
- Artificial quotas, limited styles/personas and design correlations; they are not valid for
  inferring prevalences, calibrated risk or business metrics.
- Neutral TTS does not necessarily reproduce the emotional prosody indicated by textual labels.
- ASR can lose spoken PII or change segmentation; report that loss separately.
- Automatic scanning, judge and human review can fail; infallible annotation is not claimed.
- In `pilot-v3-haiku`, Haiku judges text generated by Haiku: there is a risk of **self-preference**
  (favouring its own style or sharing its errors), so its admission rate may be
  inflated compared with `pilot-v3-qwen`, which uses the same judge on another generator. The control
  gate does not measure that bias; only human review bounds it.
- In earlier pilots, generator and judge used Qwen3:8b in different contexts. Their
  agreements are not an independent measurement of accuracy or an approval of ground truth.
- The set must not be used to train or calibrate T03/T02. Synthetic train/dev are a follow-up.

Tests: fake models from `convintel.llm.testing`, blocked sockets, fictitious PCM for audio,
in-memory OTel exporters; no Ollama, Anthropic, downloads or real corpus generation.
Real generation/audio runs happen only through the CLIs above, never in pytest.

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest -q
uv lock --check
```

The decision on regenerable audio without DVC/LFS and hash-bound review is proposed for
ADR-0007. The human will incorporate it in another docs PR; T06 does not create or modify ADR-0006.

## Generator 3.5: registered regeneration plan (2026-12-12)

The human authorized synthesis tests under `tests/synth/` and deferred independent review to
human execution. Existing non-English sections above remain unchanged pending a separate PR.
Guide v3 adds only the accepted extra-charge / unrecognised-card-payment pair to guide v2.
The audit evidence above distinguishes a small standalone charge (125/166 train examples name
about one currency unit) from an unrecognised merchant purchase (130/168 explicitly deny or
fail to recognise the payment). This is a Banking77 labeling convention, not a general banking rule.
Generator `synthetic/v6` and judge `synthetic_judge/v5` embed guide v3 verbatim; judge v5 binds
only to taxonomy v3. Historical guides, prompts, descriptions and records remain unchanged.
The generator version is 3.5.0; scenario plan v4 and its target labels are unchanged.

Gate v4 preserves all 26 v3 controls byte-for-byte and adds two valid and two intent-broken
controls, covering both directions of the audited pair. **Fixed criterion: all 30 controls must
pass in each of two Sonnet 5.5 runs.** Predict 30/30 twice. Sonnet uses provider-default sampling;
two passes do not establish determinism or estimate accuracy.

The ten-slot pilot deliberately selects difficult strata and missing intents: indices
11, 17, 29, 42, 56, 62, 79, 90, 113, 136. It includes neutral reporting of a problem,
neutral closures, an unresolved neutral-to-positive request, a positive-to-neutral refund
request, resolved escalation, both newly separated intents, and all five intents absent even
before rejudging. **Fixed criterion: at least 8/10 admitted.** Predict 8/10; indices 62 and 136
are the predicted failures. This is a stress pilot, not a representative acceptance-rate estimate.
Any gate or pilot failure stops the work without prompt/control tuning.

The complete preregistration, per-control predictions, pilot strata and 65 gap indices are in
`data/synthetic/predictions/regeneration-v3.5-2026-12-12.json`. Historical Sonnet gate cost is
$0.407432 for 26 controls; scaled to 30 plus 10% gives about $0.517 per run. Pilot planning
estimate is $0.60, using observed generation/judge costs with longer-guide and retry allowances.
Re-estimate before every invocation against the $4.50 daily ceiling; keep an overshoot reserve
because generation's cap is checked before each attempt. Stop if paid cost becomes unknown.
Pilot admissions will be reused when filling the 65 gaps, then merged with the 85 retained
candidates into a new folder. No new data is human-approved. Generation console output now
omits masked conversation turns; rejected masked text remains in the existing artifact schema
for audit, not console logs. No new paid run has occurred at registration time.

### Gate v4 results (2026-12-12)

Both Sonnet 5.5 runs passed **30/30**, matching the preregistered prediction and satisfying the
fixed all-controls criterion. Each of the five fields was correct on all 30 controls in both runs,
with no evidence or parsing errors. Reports are in
`data/synthetic/judge-checks/gate-v4-2026-12-12/`.

| Run | Prediction | Result | Estimate (USD) | Actual (USD) | Seconds |
| --- | --- | --- | ---: | ---: | ---: |
| Gate 1 | 30/30 | 30/30 | 0.517125 | 0.486588 | 63.4 |
| Gate 2 | 30/30 | 30/30 | 0.535247 | 0.486338 | 61.2 |

Gate total: **$0.972926**; daily budget remaining before the pilot: **$3.527074**.
The integration warned about Sonnet's forced-tool-call support, but both runs returned valid
structured observations. No call-path, prompt or control adjustments were made after either run.
Model revision remains `unresolved`; the stored model ID is an alias, not a pinned snapshot.
The updated pilot estimate is $0.575150 for 25 attempts, using the higher new gate cost per control
plus historical generation cost and a longer-guide allowance. Its invocation cap is $0.65;
this is below the available budget with an additional $0.20 attempt-overshoot reserve.

### Stratified pilot results (2026-12-12)

The pilot **passes: 9/10 admitted**, above the fixed minimum of 8/10 and the prediction of 8/10.
It used 20 attempts, cost **$0.434794** (estimate $0.575150, cap $0.65), and did not hit its cap.
Artifacts: `data/synthetic/candidates/pilot-v3.5-2026-12-12/`. The command's nonzero exit
indicates one unfilled slot; the preregistered pilot criterion is nevertheless satisfied.
Index 62 (`change_pin`, voice, unresolved, neutral-to-positive) failed on resolution in all
three attempts and was stopped by the existing systematic-failure rule. Index 136 passed,
contrary to its predicted failure; the other nine admission/failure predictions were correct.
No rerolls occurred. These are nine new candidates, not human approvals.

The remaining **55 previously unattempted gaps** will run separately and reuse the nine pilot
admissions. Index 62's exhausted attempt budget will not be reset to conceal its failure.
Thus all 65 gaps receive the standard regeneration opportunity, but the result may still be
incomplete. The next-run estimate is **$2.630504**, scaling pilot cost per slot to 55 slots with
10% allowance; prediction is 50/55 admitted (not an extra acceptance criterion). Available
budget is **$3.092280**; invocation cap $2.85 leaves $0.242280 for attempt overshoot. The exact
indices and estimate are in `gate-v4-2026-12-12/regeneration-estimate.json` alongside gate reports.

### Completed regeneration and merged candidates (2026-12-12)

The remaining run admitted **45/55**, below the prediction of 50/55; this was a prediction,
not an additional gate. It attempted every selected slot, used 134 attempts, and cost
**$2.308118** versus the $2.630504 estimate. It did not reach its $2.85 invocation cap.
Together with the pilot, all **65 gaps were attempted**, yielding **54 admissions and 11
unfilled slots**, in 154 attempts. No exhausted attempt budgets were reset.

The new folder `data/synthetic/candidates/merged-v3.5-2026-12-12/` combines **85 retained +
9 pilot + 45 remaining-run candidates = 139/150**. Sources were read only; candidate contents,
labels and provenance were preserved. All merged candidates validate, are judge-reviewable
and pass duplicate checks. Coverage is **76/77 intents**; `card_not_working` remains absent.
The full per-intent counts below include that zero. **This is not golden-v1: there are no new
human approvals, and the 150-slot quotas are incomplete.**

| Quota | Merged | Planned |
| --- | ---: | ---: |
| Chat | 92 | 100 |
| Voice | 47 | 50 |
| Resolved | 70 | 75 |
| Unresolved | 69 | 75 |
| Customer escalation requested | 28 | 30 |

Provenance is intentionally mixed: 85 candidates retain generator `synthetic/v3`, judge
`synthetic_judge/v4` and taxonomy v2; 54 use generator `synthetic/v6`, judge
`synthetic_judge/v5` and taxonomy v3. Neither changed v3 intent description occurs among
the 85 retained candidates. All four slots for the newly separated pair are now admitted.

#### Spend and predictions

| Run | Admission/control prediction | Actual | Estimate USD | Actual USD |
| --- | --- | --- | ---: | ---: |
| Gate 1 | 30/30 | 30/30, pass | 0.517125 | 0.486588 |
| Gate 2 | 30/30 | 30/30, pass | 0.535247 | 0.486338 |
| Pilot | 8/10 | 9/10, pass (minimum 8) | 0.575150 | 0.434794 |
| Remaining gaps | 50/55 | 45/55 | 2.630504 | 2.308118 |
| **Total** | | | | **3.715838** |

The $4.50 daily limit was respected; **$0.784162 remains unspent**. All run costs are known.
No additional paid calls were made to improve failed outcomes. Independent review is deferred
to the human. The pre-run estimates and full reports remain beside the gate and candidate
artifacts. The two gate runs agree on all 150 field values; six evidence selections differ,
all valid. Runtime aliases are recorded honestly with unresolved model revisions.

#### Unfilled slots and failure evidence

Across both generation runs, 100/154 attempts were rejected: 61 label mismatches,
22 escalation-evidence failures and 17 unowned-PII failures. Among judge rejections,
failed fields were resolution 28, final sentiment 22, intent 12, initial sentiment 11 and
escalation 1 (an attempt can fail multiple fields). Seven slots stopped after three
systematic judge failures; four exhausted all nine allowed attempts. No timeout or unknown
paid usage occurred. The remaining run repaired eight skeleton outputs successfully;
nine slots were rerolled, five of which were admitted.

| Index | Intent | Attempts | Failure evidence |
| --- | --- | ---: | --- |
| 001 | `pending_top_up` | 3 | label_mismatch: 3; judge fields intent: 3 |
| 009 | `pin_blocked` | 3 | label_mismatch: 3; judge fields resolved: 3, start_sentiment: 1 |
| 012 | `getting_virtual_card` | 9 | label_mismatch: 9; judge fields resolved: 7, end_sentiment: 3 |
| 013 | `getting_spare_card` | 9 | escalation_evidence: 7, unowned_pii: 2 |
| 021 | `request_refund` | 3 | label_mismatch: 3; judge fields intent: 3, start_sentiment: 1 |
| 059 | `pending_transfer` | 9 | escalation_evidence: 7, label_mismatch: 2; judge fields resolved: 2, escalation_requested: 1 |
| 062 | `change_pin` | 3 | label_mismatch: 3; judge fields resolved: 3, end_sentiment: 2 |
| 081 | `passcode_forgotten` | 3 | label_mismatch: 3; judge fields resolved: 3 |
| 098 | `lost_or_stolen_card` | 3 | label_mismatch: 3; judge fields resolved: 2, start_sentiment: 3 |
| 114 | `card_not_working` | 3 | label_mismatch: 3; judge fields intent: 3, start_sentiment: 3, resolved: 1 |
| 135 | `transfer_not_received_by_recipient` | 9 | unowned_pii: 9 |


These are observed failure categories, not a human semantic review. In particular, unowned-PII
flags require inspection to distinguish invented sensitive details from detector false positives.
The human should review the masked failure artifacts, especially the sole missing intent,
and decide whether a future version should change generation guidance, plausibility rules,
or validators. Such changes need independent controls and a fresh preregistered pilot; do not
relabel these outputs or tune prompts against the failed controls.

#### Coverage per intent

| Intent | Retained | Regenerated | Merged | Planned |
| --- | ---: | ---: | ---: | ---: |
| `Refund_not_showing_up` | 1 | 1 | 2 | 2 |
| `activate_my_card` | 1 | 1 | 2 | 2 |
| `age_limit` | 2 | 0 | 2 | 2 |
| `apple_pay_or_google_pay` | 2 | 0 | 2 | 2 |
| `atm_support` | 1 | 0 | 1 | 1 |
| `automatic_top_up` | 1 | 1 | 2 | 2 |
| `balance_not_updated_after_bank_transfer` | 1 | 1 | 2 | 2 |
| `balance_not_updated_after_cheque_or_cash_deposit` | 1 | 1 | 2 | 2 |
| `beneficiary_not_allowed` | 2 | 0 | 2 | 2 |
| `cancel_transfer` | 2 | 0 | 2 | 2 |
| `card_about_to_expire` | 0 | 2 | 2 | 2 |
| `card_acceptance` | 2 | 0 | 2 | 2 |
| `card_arrival` | 0 | 2 | 2 | 2 |
| `card_delivery_estimate` | 2 | 0 | 2 | 2 |
| `card_linking` | 2 | 0 | 2 | 2 |
| `card_not_working` | 0 | 0 | 0 | 1 |
| `card_payment_fee_charged` | 1 | 1 | 2 | 2 |
| `card_payment_not_recognised` | 0 | 2 | 2 | 2 |
| `card_payment_wrong_exchange_rate` | 2 | 0 | 2 | 2 |
| `card_swallowed` | 0 | 2 | 2 | 2 |
| `cash_withdrawal_charge` | 1 | 1 | 2 | 2 |
| `cash_withdrawal_not_recognised` | 1 | 1 | 2 | 2 |
| `change_pin` | 0 | 1 | 1 | 2 |
| `compromised_card` | 0 | 2 | 2 | 2 |
| `contactless_not_working` | 1 | 1 | 2 | 2 |
| `country_support` | 2 | 0 | 2 | 2 |
| `declined_card_payment` | 1 | 1 | 2 | 2 |
| `declined_cash_withdrawal` | 0 | 2 | 2 | 2 |
| `declined_transfer` | 0 | 2 | 2 | 2 |
| `direct_debit_payment_not_recognised` | 1 | 1 | 2 | 2 |
| `disposable_card_limits` | 1 | 1 | 2 | 2 |
| `edit_personal_details` | 2 | 0 | 2 | 2 |
| `exchange_charge` | 1 | 0 | 1 | 1 |
| `exchange_rate` | 1 | 1 | 2 | 2 |
| `exchange_via_app` | 1 | 1 | 2 | 2 |
| `extra_charge_on_statement` | 0 | 2 | 2 | 2 |
| `failed_transfer` | 1 | 0 | 1 | 1 |
| `fiat_currency_support` | 2 | 0 | 2 | 2 |
| `get_disposable_virtual_card` | 1 | 1 | 2 | 2 |
| `get_physical_card` | 0 | 2 | 2 | 2 |
| `getting_spare_card` | 1 | 0 | 1 | 2 |
| `getting_virtual_card` | 1 | 0 | 1 | 2 |
| `lost_or_stolen_card` | 0 | 1 | 1 | 2 |
| `lost_or_stolen_phone` | 0 | 2 | 2 | 2 |
| `order_physical_card` | 2 | 0 | 2 | 2 |
| `passcode_forgotten` | 1 | 0 | 1 | 2 |
| `pending_card_payment` | 2 | 0 | 2 | 2 |
| `pending_cash_withdrawal` | 1 | 1 | 2 | 2 |
| `pending_top_up` | 1 | 0 | 1 | 2 |
| `pending_transfer` | 1 | 0 | 1 | 2 |
| `pin_blocked` | 0 | 1 | 1 | 2 |
| `receiving_money` | 2 | 0 | 2 | 2 |
| `request_refund` | 0 | 1 | 1 | 2 |
| `reverted_card_payment?` | 2 | 0 | 2 | 2 |
| `supported_cards_and_currencies` | 2 | 0 | 2 | 2 |
| `terminate_account` | 1 | 1 | 2 | 2 |
| `top_up_by_bank_transfer_charge` | 1 | 1 | 2 | 2 |
| `top_up_by_card_charge` | 0 | 2 | 2 | 2 |
| `top_up_by_cash_or_cheque` | 2 | 0 | 2 | 2 |
| `top_up_failed` | 2 | 0 | 2 | 2 |
| `top_up_limits` | 1 | 1 | 2 | 2 |
| `top_up_reverted` | 2 | 0 | 2 | 2 |
| `topping_up_by_card` | 1 | 1 | 2 | 2 |
| `transaction_charged_twice` | 2 | 0 | 2 | 2 |
| `transfer_fee_charged` | 2 | 0 | 2 | 2 |
| `transfer_into_account` | 2 | 0 | 2 | 2 |
| `transfer_not_received_by_recipient` | 1 | 0 | 1 | 2 |
| `transfer_timing` | 1 | 1 | 2 | 2 |
| `unable_to_verify_identity` | 1 | 1 | 2 | 2 |
| `verify_my_identity` | 1 | 1 | 2 | 2 |
| `verify_source_of_funds` | 0 | 2 | 2 | 2 |
| `verify_top_up` | 1 | 1 | 2 | 2 |
| `virtual_card_not_working` | 1 | 1 | 2 | 2 |
| `visa_or_mastercard` | 2 | 0 | 2 | 2 |
| `why_verify_identity` | 2 | 0 | 2 | 2 |
| `wrong_amount_of_cash_received` | 1 | 1 | 2 | 2 |
| `wrong_exchange_rate_for_cash_withdrawal` | 2 | 0 | 2 | 2 |


Next steps belong to the human: review the draft PR and candidate labels, decide how to
address the 11 remaining slots and missing intent, run independent review, arrange Piper audio,
and authorize a rebase on main. Golden export remains blocked until all quotas and current
human approvals are present. No rebase, merge, approval, audio generation or independent
review was performed in this session. Local checks and artifact integrity tests must pass
before committing these results; GitHub reported no CI checks during the session.

### Independent-review follow-up: survivorship and gate limits

The December 12 preregistration order is evidenced by **git commit order and server-side PR
comment times**, not by wall-clock fields in the saved artifacts. Commit `b57d232` precedes
the gate/pilot result commit `b1e8d40`, which precedes the final result commit `bd7096d`.
The PR comments record preregistration before paid calls at 15:58:05 UTC, both gate passes at
16:00:57 UTC, the pilot result at 16:04:07 UTC, and the final report at 16:20:16 UTC.
The historical artifacts have not been backfilled or rewritten. Synthetic conversation
`started_at` values are fictional scenario times, not execution timestamps.

#### Joint-stratum survivorship across all 150 planned slots

The following disjoint strata cross resolution, customer-requested escalation, initial
sentiment and final sentiment, pooling intents and channels. Every planned slot appears once;
counts compare the 139 merged admissions against `scenarios(42, taxonomy=3)`, not merely the
65 regeneration gaps. This is selection survival, not a population prevalence or an accuracy
estimate. Marginal quotas hide the depletion of difficult label combinations.

| Resolved | Escalation requested | Initial sentiment | Final sentiment | Admitted / planned | Survival |
| --- | --- | --- | --- | ---: | ---: |
| false | false | negative | negative | 21 / 23 | 91.3% |
| false | false | negative | neutral | 9 / 10 | 90.0% |
| false | false | neutral | negative | 14 / 14 | 100.0% |
| false | false | neutral | neutral | 3 / 4 | 75.0% |
| false | false | neutral | positive | 1 / 3 | 33.3% |
| false | true | negative | negative | 21 / 21 | 100.0% |
| true | false | negative | neutral | 3 / 3 | 100.0% |
| true | false | negative | positive | 7 / 9 | 77.8% |
| true | false | neutral | neutral | 2 / 3 | 66.7% |
| true | false | neutral | positive | 49 / 49 | 100.0% |
| true | false | positive | neutral | 2 / 2 | 100.0% |
| true | true | negative | positive | 7 / 9 | 77.8% |
| **Total** | | | | **139 / 150** | **92.7%** |

In overlapping summaries, unresolved neutral-to-positive slots retain only 1/3, while resolved
neutral-to-positive slots retain 49/49. Resolved escalations retain 7/9 versus 21/21 unresolved
escalations. Neutral-to-neutral slots retain 5/7. Informational intents retain 42/42, while
request intents retain 31/36. Downstream evaluations on this candidate slice therefore
underrepresent difficult and non-canonical label combinations; single-axis coverage does not
remove that survivorship bias.

#### Observed failure mechanisms; human design decisions pending

Neon's independent review identified four mechanisms in the preserved failure artifacts.
These are observations for human adjudication, **not implemented fixes or decisions to change
the plan, prompts, validators, or labels**:

- **Detector false positive in 013:** attempts 5 and 9 flag a delivery-window number range as
  unowned PII. The review identifies an ordinary business/working-day range rather than
  invented personal data. No validator exception has been added.
- **Zero-PII slot in 135:** the scenario has no PII slots, but in all nine attempts the agent
  requests recipient identity or bank details and the customer supplies unowned information.
  This is a mismatch between the zero-PII scenario and the generated interaction, not a reason
  to silently add PII slots or admit the rejected outputs.
- **Structural scenario tension:** the review flags 012, 062, 013, 059, 009, 081 and 098.
  Unresolved self-service requests with neutral-to-positive trajectories tend to become
  resolved or close neutrally. Resolved customer escalations in a short two-speaker dialogue
  often become agent-initiated escalation or deferred resolution. These observations do not
  decide whether guidance, turn structure or a future plausibility plan should change.
- **Confusable-intent drift:** 001 (`pending_top_up`, with an IBAN slot) was judged
  `pending_transfer` in all three attempts; 021 (`request_refund`) was judged
  `transaction_charged_twice` in all three. The sole missing intent's slot, 114
  (`card_not_working`), drifted to `declined_card_payment` and neutral initial sentiment in
  all three attempts. No target labels were changed to match those outputs.

The review also flags surface-template repetition in admitted 029 and 048: the same merchant
identity template and a £45 amount. This remains a human-review note, not a duplicate-rule
change or a reason to rewrite admitted artifacts.

#### Gate v4 limitation and requirement for the next gate

Gate v4 has 30 controls but only 28 distinct dialogues: ctl-27/28 share one dialogue and
ctl-29/30 share another. Since the judge is blind to targets, each valid/broken pair sends the
same dialogue and tests deterministic comparison with different targets. Those four controls
are **two dialogue cases, not four independent semantic cases**. In addition, ctl-27/28 echo
taxonomy v3's exclusion wording, making that distinction more explicit than natural customer
speech. Two perfect runs do not establish robustness to natural ambiguity.

Do not change `judge_controls_v4.jsonl` retroactively. The **next gate must use independent,
naturally worded dialogues**, including distinct dialogues for valid and broken cases, without
copying the taxonomy's exclusion clauses. Its criteria and predictions must be fixed before
execution. No next-gate design or human decision on the failed scenario combinations is made
here.

#### UTC execution timestamps for future artifacts

Future generation and rejudge `run.json`/`report.json` files, generation/rejudge attempt
ledgers, gate reports (including individual control results), plan/prediction/audit/merge
reports, and audio/golden export manifests record `started_at` and `finished_at` as UTC
ISO 8601 strings ending in `Z`. They describe execution, not fictional conversation times.
A run is saved with `finished_at: null` while active; an unexpected interruption does not
invent a completion time. A normal checkpoint, including a cost-limited stop, records its
finish alongside the existing stop reason.

Resume comparisons exclude timing fields but still check configuration. Timestamped runs
retain their first start and record the latest checkpoint finish; individual attempt records
preserve each attempt's interval. UTC is wall-clock evidence and can reflect clock adjustments;
existing monotonic elapsed measurements remain the duration source. Tests inject a controlled
clock rather than assuming the system clock never steps backward.

Legacy artifacts still load without timestamps and serialize without invented date fields,
preserving their hashes. No historical artifacts were rewritten. If an undated legacy run is
explicitly resumed in the future, its start denotes the first timestamped invocation, not an
inferred original start; its older attempts remain undated. This does not backfill the missing
wall-clock evidence for today's preregistration.
