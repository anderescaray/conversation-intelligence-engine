# Engineering log

Dated notes: decisions, agent behaviour, surprises, numbers. Feeds the README's "How I built this".

## 2026-09-23
- Defined architecture, contracts, task briefs (T00–T06) and multi-agent workflow.
- Next: T00 scaffold, then freeze contracts and open Phase 1 issues.

## 2026-10-30
- **#22 (closes #21): Ollama retries.** The issue said Ollama did not retry 5xx or dropped
  connections. Reading the installed libraries first showed a third gap: `ChatOllama` always
  streams, and on the streaming path even a refused connection arrives as a raw
  `httpx.ConnectError`, so nothing was retried. Fix: 5 lines in `_is_retryable`. Tests drive the
  real `ChatOllama` through `httpx.MockTransport` (no network), so the library raises its own
  exceptions instead of the ones we assume. An in-band stream error (`status_code=-1` after a
  200) stays non-transient, now pinned by a test.
- **#24: agent rules in AGENTS.md.** The independent review caught that rules describing the
  pipeline (not yet on `main`) were written in the present tense, so an agent working on `main`
  would skip instrumentation. They are now marked *Target contract (T10)* with a note on the
  current state. The author traced two wrong line references in #23 to their cause (line
  numbers taken from concatenated output) and found three more.
- **T10 (draft PR #25): spans, warmup and the factory.**
  - Sentiment and summary still opened their own `operator.<name>` span, which would have
    nested a duplicate under the pipeline's `traced()` span. Moving them to the caller's span
    broke no summary test, because there was none for its spans: losing token and cost
    attributes would have passed silently. Added the test; it fails on the old code.
  - `build_pipeline(settings)` is cheap and side-effect free; all I/O moved to `warmup()`.
    PII and sentiment used to load their models on the first request, so the service reported
    ready before it was. Now a missing model fails startup, not the first customer.
  - The summary warmup validates the LLM config without network (a missing key is a permanent
    misconfiguration, so it fails startup; fail-open stays for transient provider errors). No
    LLM call at startup: that would tie our availability to the provider's.
  - Warmups run concurrently. Review found no timeout (the intent warmup downloads from MLflow,
    which retries for minutes) and that `gather` reports only the first failure. Next:
    `asyncio.TaskGroup` plus `asyncio.timeout`.
  - A hidden global dependency (`get_settings()` inside the intent model loader) cannot diverge
    in production; logged in #20 instead of widening the PR.
- **T12 part 2 design** (read-only agent): Cloud Tasks plus a private worker service, job
  state in Postgres. It rejected in-process background tasks because Cloud Run throttles CPU
  after the response is sent. 14 decisions pending review.
- **Process:** shared state moved to GitHub. Agents push every commit to a draft PR, write each
  mutation's prediction and result in the commit body, and post their final report as a PR
  comment; the reviewer posts its review on the PR. Only squash merges are allowed now.
- Next: integration test with real models (`-m integration`), then the LLM intent verifier.

## 2026-11-01
- **T12 part 1 merged as a 4-PR stack (#27-#30).** The ~1,900-line branch was split by topic
  (spool, app and lifespan, conversations endpoint, Twilio webhooks) with no behaviour change.
  Proof: the diff between the top of the stack and the original branch is empty, and each branch
  passes on its own with `uv run --exact`. Four independent reviews, all "approve with nits"
  (#31). The most useful finding: the audio duration check used `duration > max`, which lets NaN
  through because every comparison with NaN is false.
- **T10 pipeline merged without the LLM verifier, as a 5-PR stack (#36-#40).** It was the first
  independent review of this code. The only content change allowed in the split was the task
  brief, brought in line with what was built. Two acceptance items it still lists are not met yet
  (effective τ on a span, a graph-level parallelism test); they stay in the brief and move to the
  verifier PR (#41) instead of rewriting the brief to match the code.
- **End-to-end integration test** with real models and the production summary path
  (claude-haiku-4-5): `analyze()` takes 2.1-2.6 s, almost all of it the summary call; local
  operators stay under 0.3 s; about $0.002 per conversation. A second test plants synthetic PII
  and asserts that no value reaches any exported span with the production instrumentation on. It
  also asserts that redacted placeholders do appear, so it cannot pass vacuously. Mutation: feeding
  the unredacted conversation into the graph leaks 6 values and fails the test.
- **Warmup:** `asyncio.TaskGroup` instead of `gather`, so every failed warmup is reported, plus an
  overall `asyncio.timeout`, so a hung model load fails startup instead of leaving the service up
  and never ready.
- **Intent descriptions shared and versioned (#32).** One read-only module, no default version,
  sha256 fingerprints per version. Making it shared exposed that the classifier trains on
  `mteb/banking77@18072d2` while the descriptions were audited against `PolyAI/banking77@796a462`.
  The constants were renamed to `AUDITED_AGAINST_*` (provenance, not a dataset pin); an equivalence
  check over sorted (text, label) pairs is pending.
- **Verifier candidates measured before writing the verifier (#33).** The verifier only chooses
  among the classifier's top-k, so recall@k on low-confidence cases bounds what it can fix. On the
  Banking77 test split, 12.5 % of examples fall below τ and the classifier gets 57.2 % of them right.
  On the ones it gets wrong, the correct label is in the top-3 65.9 % of the time and in the top-5
  82.3 %. Decision: k = 5, and "none of these" maps to `unknown`. Cost is not a factor: about
  $0.16 per 1,000 conversations. These are single utterances, so the numbers are optimistic for
  conversations and will be re-measured on the golden set.
- **Process:** large PRs are split into stacks by an agent and reviewed one PR per reviewer
  session; stacks are merged bottom-up with squash, `rebase --onto` with `--update-refs`, and
  `push --force-with-lease --atomic`, driven by a script that stops before any push if the content
  changed.
- Next: wire `build_pipeline(settings)` into the API lifespan (end-to-end service), then the LLM
  intent verifier behind an evaluation gate.

## 2026-11-02
- **The API serves the real pipeline (#44).** `create_production_app()` builds and warms
  `build_pipeline(settings)` in the lifespan, with no module-level `app` any more. An end-to-end
  test over HTTP plants fictitious PII and checks the response and the log records. One run costs
  about $0.002. Mutation: returning the raw first turn as the conversation id fails it, as
  predicted.
- The review found that the test itself could delete real audio: entering the lifespan sweeps the
  default spool. The test now uses a temporary spool. A human-owned `audio_spool_dir` setting is
  still the long-term fix.
- When a warmup fails, the startup log names it (`"<operator>:<ErrorType>"`) and never the message.
- Known gap: spans of the HTTP layer are not checked for PII, only the pipeline's.

## 2026-11-07
- **The sentiment model no longer contacts the Hugging Face Hub at runtime (#45).** Noticed in an
  API startup log. The obvious fix, `local_files_only=True` plus a pinned revision, was not
  enough: transformers still starts a conversion thread that calls the Hub. The loader now resolves
  the pinned snapshot from the local cache and passes the directory.
- `HF_HUB_OFFLINE=1` proves nothing here, because the old code also passes with it. The test
  refuses DNS and sockets instead, and the old code fails it with 8 attempts.
- Only the end-to-end provisioning check (502.4 MB into an empty cache) showed that a cache filled
  with the documented command was rejected as incomplete. Unit and integration tests had passed on
  a developer cache filled in another way.
- The audit of the other model loads opened #47 (PII fetches the Public Suffix List) and #48
  (Whisper not pinned to a revision).

## 2026-11-08
- **Repository made public**, with an MIT license (#49), a README rewritten around one real request
  (2,293 ms, $0.002068) (#51) and a demo recording (#52). The new quickstart was not followed from
  a clean clone.
- CI installs from the lockfile with `--frozen`, and the lockfile check is a separate step with
  retries, so an outage on a model download host does not fail lint and tests (#50).

## 2026-11-17
- **LLM intent verifier merged behind `INTENT_VERIFIER_ENABLED`, off by default (#53).** It sees the
  classifier's top-5 as shuffled letters with descriptions, never the labels or probabilities, and
  may answer NONE. It also closes the two acceptance gaps in #41.
- The review found three real defects or wrong claims: the classifier's tokens and cost were lost
  when the verifier answered, the flag-off output was not identical to `main` (`top_k` 5 instead of
  3), and the README said no text reached spans. OpenInference records LLM inputs and outputs on its
  own spans, `reasoning` included.
- The first two were fixed. The third was accepted by the human for this PR, because only redacted
  text is exposed, and moved to #54. The reviewer kept "changes requested" until that exemption was
  written on the PR.

## 2026-11-29
- **Verifier evaluation gate: FAIL, the flag stays off (#57).** The criterion and a prediction were
  committed before any paid call. On the 150 Banking77 validation cases below τ the verifier fixes
  21 and breaks 38. Accuracy below τ falls from 60.7 % to 49.3 %, and on all 1,002 validation cases
  from 91.6 % to 89.9 %. The run cost $0.239, about twice the estimate.
  - The FAIL was predicted, the mechanism was not: 18 breaks predicted, 38 observed. The verifier
    moves right answers to near-synonym labels.
  - The two-sided McNemar condition passed (p = 0.036) because the verifier was significantly
    worse. Only the net and rejection conditions blocked it. The next gate must fix the direction.
  - The test split was not run and stays untouched for a future version (#59). These are single
    sentences, so the result does not show that the verifier would be harmful on conversations.
- **Audio durations (#55):** NaN, infinite and negative values now get 422. The review pointed out a
  second path, the duration read from the downloaded file's header, that the PR had not described.
  The author found a 500 on a non-ASCII `Content-Length` while there, and it became #58.
- **AGENTS.md refreshed now that T10 is on `main` (#56).** The review caught that the first draft
  dropped the ban on new lazy loading and forbade agents from opening their own PR.

## 2026-12-02
- README status updated: 614 unit tests, and the verifier described as built but failed (5c2c50e).

## 2026-12-12
- **`Content-Length` guard (#60, closes #58).** Only one value made of ASCII digits is accepted.
  The same line had a second 500, on numbers above Python's 4,300-digit conversion limit. The first
  attempt at an independent review produced nothing: nine headless runs aborted, and the author
  stopped instead of relaxing the reviewer's permissions. The later review found an untested branch
  and ignored duplicate headers. Both were fixed.
- **English only (#61):** the remaining Spanish READMEs were translated and it became hard rule 12.
- **T06 (draft PR #62, open):** 139 of 150 synthetic candidates, covering 76 of 77 intents.
  - Judge gate v4 passed 30/30 twice and a ten-slot pilot 9/10, with criteria pushed before the paid
    calls. The remaining run admitted 45 of 55. Total spend that day: $3.72.
  - The review showed that the failures are not random. Unresolved conversations going from neutral
    to positive survived 1 time in 3, while some easier combinations survived every time. The
    dataset card now says so.
  - These are candidates without human label approval, not a golden set.

## 2026-12-15
- **Two more runtime downloads removed.** Whisper `small` loads only a pinned commit from the local
  cache (#63, closes #48). Email detection uses the Public Suffix List bundled with `tldextract`
  (#71, closes #47): before, the first email triggered two DNS lookups. A session-wide patch in the
  PII tests had been hiding it. The trade-off is that a public suffix newer than the bundled list is
  not recognised until the package is upgraded.
- **T12 review follow-ups (#69, closes #31).** Signed Twilio payloads are validated before services
  are resolved, a 4xx no longer marks the span as an error, and the body cap is checked before each
  chunk is copied. All 14 hand mutations were killed.
- **T15 merged as a 3-PR stack (#66-#68):** an optional Locust group, Prometheus recording and alert
  rules plus a dashboard for the four online SLOs, and a load test of the real API and graph with
  synthetic operators.
  - Four 18-second runs made 6,197 requests with no unexpected response. In the burst, moving CPU
    work off the event loop cut p95 loop lag from 93.1 to 2.8 ms and chat p95 from 500 to 200 ms.
  - No model ran, so this says nothing about production capacity. The rules were replayed on
    synthetic series, not on a live stack, and text latency, voice speed and error rate are proxies.
- **T13 (draft PR #70, open):** Cloud Run design, Dockerfiles, a build-time model verifier and a
  Terraform draft. The Docker build and `terraform validate` had not been run when it was opened.
  Eleven decisions (D1-D11) are pending.

## 2026-12-23
- Nothing has been merged since 15 December. #62 and #70 are still open drafts.
- README, workflow, plan and stack notes brought up to date with `main`.
- Open: human review of #62 and #70, and hiding LLM payloads in traces by default (#54).
