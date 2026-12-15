# PII redaction (`convintel.operators.pii`)

`PIIRedactor` implements `Operator[PIIOutput]`. It is the redaction boundary: every other
operator, LLM call, log and trace must only ever see `output.redacted_conversation`.

```python
from convintel.operators.pii import PIIRedactor

result = await PIIRedactor().run(conversation)
safe = result.output.redacted_conversation  # redacted=True, same turns, same indices
result.output.entities  # offsets into the ORIGINAL turn text
```

## What is detected

| Entity | Source | Notes |
|---|---|---|
| `PERSON` | spaCy NER (`en_core_web_lg`) | Score 0.85 |
| `PHONE_NUMBER` | Presidio (`phonenumbers`) | Score 0.4, unvalidated |
| `EMAIL_ADDRESS` | Presidio regex + TLD check (`OfflineEmailRecognizer`) | Public Suffix List from tldextract's bundled snapshot, never downloaded |
| `CREDIT_CARD` | Presidio regex + Luhn | |
| `IBAN_CODE` | Presidio regex + mod-97 | |
| `ACCOUNT_NUMBER` | `AccountNumberRecognizer` | 6-17 digits (optionally hyphen-grouped) **and** a keyword (`account`, `acct`, `a/c`, `member/customer id/number/no`) within 40 characters |

Each span is replaced by `<ENTITY_TYPE>`, e.g. `<PHONE_NUMBER>`. Overlapping detections are
merged into one span covering their union (Presidio would otherwise keep only the stronger one
and leak the rest), labelled with the strongest detection.

Threshold: 0.35. It favours recall; a bare 8-digit number without an account keyword (score 0.05)
is kept, e.g. order numbers.

## Runtime

- The spaCy model `en_core_web_lg` 3.8.0 is pinned in the `ml` dependency group (wheel URL
  in `pyproject.toml`, must match the spaCy minor version): install it with
  `uv sync --group ml`. The redactor never downloads anything; if the model is missing it raises
  `OperatorError("pii", "... run `uv sync --group ml`")`.
- Email validation never reaches the network (#47). Presidio's stock `EmailRecognizer` calls
  `tldextract.extract()`, which downloads the Public Suffix List on first use and caches it per
  user and venv. `build_analyzer` replaces it with `OfflineEmailRecognizer` (same regex,
  context and score), which checks the domain against the snapshot bundled with the
  installed tldextract: no URL, no disk cache, and the same answer for a given tldextract
  version (pinned in `uv.lock`; it is a transitive dependency of presidio-analyzer). The
  recognizer name in Presidio's `recognition_metadata` is `OfflineEmailRecognizer`. The
  snapshot is parsed when the analyzer is built, so in `warmup()`. Trade-off: a suffix added
  to the list after that tldextract release is not recognized, so an address under it is not
  redacted until tldextract is upgraded.
- The analyzer (spaCy pipeline) is a lock-protected per-process singleton (`get_analyzer`).
  Loading it takes a few seconds.
- `await redactor.warmup()` loads the analyzer and runs one analysis on a fixed non-PII
  sentence, off the event loop. Call it at startup (`Pipeline.warmup()` does): a missing model
  fails startup instead of the first request, and `run()` then reuses the analyzer that was
  checked. Span `operator.pii.warmup` (`operator.version`, `model.id`; on failure `error.type`
  only, no exception event). Failures become
  `OperatorError("pii", "warmup failed (<ExceptionType>)")` with no chained cause; a missing
  model keeps its explicit message.
  Without `warmup()`, `run()` still loads the analyzer lazily on first use.
- Analysis runs in a worker thread (`asyncio.to_thread`) under a process-wide lock: spaCy and
  Presidio are not documented as thread-safe and every redactor shares the analyzer. One
  conversation is analyzed at a time per process, so **scale with worker processes**
  (uvicorn/gunicorn workers, more replicas), not threads.
- `run()` does not open a span: it annotates the caller's current span (a no-op when there is
  none). The pipeline wraps the call with `traced("operator.pii")`, which records latency,
  errors and `operator.version` once. Attributes: `conversation.id`, `model.id`,
  `pii.entity_count`. Never text.
  Never put text in span attributes or logs.
- Errors: any failure becomes `OperatorError("pii", "redaction failed (<ExceptionType>)")`, with
  no chained cause. Third-party messages can quote the input, and OTel span exception events
  format the whole traceback, causes included. A missing model keeps its own explicit message.
- Only `language="en"` is supported; other languages raise `OperatorError`.

## Limitations

- **Recall 28/28 is optimistic.** The synthetic set is small (24 cases) and was written by the
  same agent that wrote the recognizers. The real number comes from the T06 golden set.
- **English only.** No other spaCy model or language-specific recognizers are loaded.
- **Phone numbers sit just above the threshold.** Presidio scores unvalidated phone matches 0.4,
  against a 0.35 threshold. Raising the threshold, or a Presidio change to that score, would
  silently stop redacting phones; the unit tests would catch it.
- **Equal-score overlaps keep the earliest span's label.** The redacted range is still the
  union, so nothing leaks, but the reported `entity_type` is arbitrary in that case.
- **Spoken-style numbers are not covered** ("four one five, five five five...", as ASR may
  produce them).

## Tests

- Unit (`tests/operators/pii/`): real Presidio with a blank spaCy pipeline; a deny-list of
  synthetic names stands in for NER. 24 labelled synthetic cases + hypothesis properties.
- Integration (`-m integration`): real `en_core_web_lg`, prints recall per entity type;
  skipped when the `ml` group is not installed.
- Offline (`test_pii_offline.py`, unit): redacts an email with every IP socket refused and
  tldextract's default extractor on an empty cache; a fresh process checks that loading the
  list needs neither network nor disk cache.
