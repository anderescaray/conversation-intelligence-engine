# Build plan

Human = architect + reviewer. Agents = implementers, one task each. **Claude Code**, **Codex** and
**Gemini** run locally, each task in its own git worktree. Devin and Cursor took part in earlier
rounds and are no longer active. The working method is in [WORKFLOW.md](WORKFLOW.md).

Each task has a brief in `docs/tasks/` that doubles as the agent's prompt, and a GitHub issue
labelled `agent-task` plus its wave.

## Dependency graph

```mermaid
flowchart LR
    T00[T00 Scaffold + CI ✓] --> T01 & T02 & T03 & T04 & T05 & T06
    T01[T01 Ingest + ASR] --> T10
    T02[T02 PII + Sentiment] --> T10
    T03[T03 Intent classifier] --> T10
    T04[T04 LLM client + operators] --> T10
    T04 --> T06
    T05[T05 Observability stack] --> T10
    T06[T06 Synthetic data + golden set] --> T03 & T11
    T10[T10 LangGraph pipeline] --> T12[T12 FastAPI service]
    T12 --> MVP{{MVP}}
    MVP --> T11[T11 Eval gate in CI] & T13[T13 Cloud deploy] & T15[T15 Load tests + SLO dashboards] & T16[T16 Insights Q&A agent]
    T13 --> T14[T14 Canary releases]
    T11 & T14 & T15 & T16 --> T17[T17 README, demo video, write-up]
    classDef done fill:#d4edda,stroke:#28a745
    class T00,T01,T02,T03,T04,T05,T10,T15 done
```

## Phase 0 — Foundations (sequential, days 1–2) ✅

| ID | Task | Who | Status |
|---|---|---|---|
| T00 | Scaffold: `uv` project, ruff, pyright, pytest, pre-commit, GitHub Actions CI, `.env.example`, `convintel.config`, `convintel.errors` | You + 1 agent (pair) | ✅ Done |
| — | Review and freeze `src/convintel/contracts/` | **You** | ✅ Done |
| — | Create GitHub issues from `docs/tasks/` | You | ✅ Done |

Exit criteria: CI green on an empty test suite, contracts merged, all Phase 1 issues open.

## Phase 1 — Parallel lanes (days 3–7)

| ID | Lane | Task | Built by | Status | Depends on |
|---|---|---|---|---|---|
| T05 | E | docker-compose: Phoenix, Prometheus, Grafana, MLflow, Postgres + `convintel.telemetry` | Devin | ✅ Merged (#13, re-applied in #15) | T00 |
| T04 | D | LLM client wrapper + summary/extraction operator + prompt versioning | Claude Code | ✅ Merged (#10); extraction operator not built | T00 |
| T02 | B | PII redaction (Presidio) + sentiment operator | Claude Code | ✅ Merged (#11) | T00 |
| T06 | F | Synthetic conversation generator + TTS audio + labelled golden set | Devin, then Claude, then Codex | Open, draft #62: 139 of 150 candidates, no human label approval | T00, **T04** |
| T03 | C | Intent classifier: fine-tune, calibrate, MLflow registry | Claude Code | ✅ Merged (#19) | T00 (+T06 for synthetic data, optional) |
| T01 | A | Ingest (Twilio webhook, files) + faster-whisper transcription | Devin | ✅ Merged (#16) | T00 |

The lanes were planned in two waves: T05, T04 and T02, then T06, T03 and T01 once T04 was merged,
because T06 must call LLMs through `convintel.llm.client`. Three concurrent lanes per wave keeps
review manageable. **Throughput is limited by your review, not by the agents.**

Rebase each remaining worktree after every merge.

## Phase 2 — Integration (sequential, days 8–10)

| ID | Task | Built by | Status |
|---|---|---|---|
| T10 | LangGraph pipeline: fan-out operators, confidence routing to LLM verifier, aggregate, error handling | You + Claude Code | ✅ Merged (#36-#40, verifier in #53). The verifier failed its gate and is off (#57) |
| T12 | FastAPI service: `/v1/conversations`, Twilio webhooks, `/metrics`, `/healthz`; end-to-end test | Claude Code | Part 1 merged (#27-#30, #44). Storing results is not built |

**MVP = T10 + T12 running locally with traces in Phoenix and metrics in Grafana.**

## Phase 3 — Production grade (parallel, week 3)

| ID | Task | Status | Depends on |
|---|---|---|---|
| T11 | Eval gate: golden set runner, metrics (F1, faithfulness), GitHub Action that fails on regression | No PR yet | T06 |
| T13 | Terraform + deploy to Cloud Run (or ECS), secrets manager, CD workflow | Open, draft #70: design, Dockerfiles, Terraform draft. Nothing deployed | T12 |
| T14 | Canary releases: traffic split by `pipeline_version`, promotion/rollback runbook | No PR yet | T13 |
| T15 | Locust load tests, SLO dashboards + alert rules in Grafana | ✅ Merged (#66-#68), with stubbed models. Real-model capacity not measured | T12 |
| T16 | Insights Q&A agent (LangGraph ReAct, SQL + transcript search tools) | No PR yet | T12 |
| T17 | README with results table, architecture, demo video, "How I built this" | In progress: README (#51) and demo recording (#52) are merged | all |

## Weekly rhythm

- **Morning:** write/refine task briefs, launch agents in their worktrees.
- **During the day:** review PRs as they land (use `.github/pull_request_template.md`).
- **Evening:** merge, rebase remaining worktrees, update `docs/LOG.md` with what worked and what didn't
  (this becomes the "How I built this" section).
