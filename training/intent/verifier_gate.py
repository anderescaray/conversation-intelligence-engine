"""Evaluation gate for the T10 LLM intent verifier: may ``INTENT_VERIFIER_ENABLED`` be turned on?

    uv run --group ml python -m training.intent.verifier_gate --split validation --dry-run
    uv run --group ml python -m training.intent.verifier_gate --split validation --max-cost-usd 0.40

It runs the production verifier (``LLMIntentVerifier`` on the production ``LLMClient``, top-5
candidates from the champion classifier) on the Banking77 cases below τ and scores each case
against the classifier alone. The decision rule is pre-registered in ``verifier_gate.yaml`` and
is applied on validation only; test is reported once, afterwards, behind ``--confirm-test``.

Each case is one utterance wrapped as a one-turn customer conversation marked as redacted (no
Presidio run: Banking77 carries no real PII). Texts stay in memory: the JSON written to
``outputs/`` and everything printed hold ids, labels, outcomes and numbers only. The script does
not call ``telemetry.setup()``, so no exporter or LLM auto-instrumentation records any text.
"""

import argparse
import asyncio
import hashlib
import importlib
import json
import math
import random
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from prometheus_client import REGISTRY
from pydantic import BaseModel, ConfigDict, Field

from convintel.config import Settings, get_settings
from convintel.contracts import (
    Channel,
    Conversation,
    IntentOutput,
    OperatorResult,
    Speaker,
    Turn,
)
from convintel.llm import LLMClient
from convintel.llm.pricing import compute_cost
from convintel.operators.intent import DEFAULT_MODEL_URI, IntentOperator, softmax
from convintel.operators.intent.descriptions import DescriptionsVersion
from convintel.operators.intent.model import DEFAULT_CACHE_DIR, load_bundle, resolve_model_uri
from convintel.operators.intent.operator import UNKNOWN_LABEL, pick_intent
from convintel.pipeline.factory import VERIFIER_TOP_K
from convintel.pipeline.graph import IntentVerifier
from convintel.pipeline.verifier import (
    DESCRIPTIONS_VERSION,
    PROMPT_NAME,
    PROMPT_VERSION,
    LLMIntentVerifier,
    Outcome,
    shuffled_candidates,
    verified_output,
)

from .config import load_config
from .verifier_candidates import SplitName, below_threshold, load_splits, recall_at_k

DEFAULT_GATE_CONFIG = Path(__file__).resolve().parent / "verifier_gate.yaml"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
REPO_ROOT = Path(__file__).resolve().parents[2]
CASE_STARTED_AT = datetime(2026, 1, 1, tzinfo=UTC)
"""Fixed: the verifier never sees it, and a constant keeps the cases reproducible."""

type Score = Literal["fix", "break", "neutral_none", "no_change"]
type VerifierColumn = Literal["right", "wrong", "none", "failed"]
type Verdict = Literal["PASS", "FAIL", "INCONCLUSIVE"]
OUTCOMES: tuple[Outcome, ...] = ("confirmed", "overridden", "rejected", "failed")
COLUMNS: tuple[VerifierColumn, ...] = ("right", "wrong", "none", "failed")


class GateConfigError(ValueError):
    """The configuration under evaluation is not the pre-registered production one."""


class Criterion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decision_split: SplitName
    min_net: int
    max_p_value: float = Field(gt=0, le=1)
    max_rejected_share: float = Field(ge=0, le=1)
    max_failed: int = Field(ge=0)


class Expected(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    classifier_model_id: str
    tau: float
    top_k: int = Field(ge=1)
    llm_model_id: str
    prompt_id: str
    descriptions_version: DescriptionsVersion
    below_tau: dict[SplitName, int]


class RunLimits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    concurrency: int = Field(ge=1)
    fuse_seed_call_usd: float = Field(gt=0)


class VerifierGateConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    criterion: Criterion
    expected: Expected
    run: RunLimits


def load_gate_config(path: Path = DEFAULT_GATE_CONFIG) -> VerifierGateConfig:
    return VerifierGateConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# --- Scoring (pure) ---------------------------------------------------------------------------


def final_label(outcome: Outcome, classifier_label: str, verified_label: str | None) -> str:
    """The label the pipeline would return: a failed verification keeps the classifier's."""
    if outcome == "failed":
        return classifier_label
    if outcome == "rejected":
        return UNKNOWN_LABEL
    if verified_label is None:
        raise ValueError(f"a {outcome} verification must carry a label")
    return verified_label


def score_case(truth: str, classifier_label: str, outcome: Outcome, label: str) -> Score:
    """The human's scoring: fix, break (a NONE on a right classifier counts), neutral NONE."""
    classifier_right = classifier_label == truth
    if outcome == "failed":
        return "no_change"
    if outcome == "rejected":
        return "break" if classifier_right else "neutral_none"
    verifier_right = label == truth
    if classifier_right and not verifier_right:
        return "break"
    if verifier_right and not classifier_right:
        return "fix"
    return "no_change"


def verifier_column(truth: str, outcome: Outcome, label: str) -> VerifierColumn:
    if outcome == "failed":
        return "failed"
    if outcome == "rejected":
        return "none"
    return "right" if label == truth else "wrong"


def mcnemar_exact_p(fixes: int, breaks: int) -> float:
    """Exact two-sided McNemar p-value: a binomial(n = fixes + breaks, 1/2) test on the
    discordant pairs, doubling the smaller tail and capping at 1. With no discordant pair
    there is no evidence either way, so p = 1."""
    if fixes < 0 or breaks < 0:
        raise ValueError("counts must be non-negative")
    n = fixes + breaks
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(fixes, breaks) + 1))
    return min(1.0, 2 * tail / 2**n)


def percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else None


# --- Cases and records ------------------------------------------------------------------------


@dataclass(frozen=True)
class GateCase:
    """One below-τ case, in memory only: the conversation holds the utterance."""

    conversation: Conversation
    truth: str
    classified: OperatorResult[IntentOutput]


class CaseRecord(BaseModel):
    """What is kept of a case: ids, labels and numbers, never the text."""

    conversation_id: str
    truth: str
    candidates: list[str]
    classifier_label: str
    classifier_confidence: float
    outcome: Outcome
    label: str
    score: Score
    latency_ms: float
    cost_usd: float | None
    input_tokens: int | None
    output_tokens: int | None
    """Tokens of the verified result (None when the call failed); counts only, never text."""
    errors: list[str]


def make_conversation(split: SplitName, row: int, text: str) -> Conversation:
    return Conversation(
        id=f"b77-{split}-{row}",
        channel=Channel.CHAT,
        started_at=CASE_STARTED_AT,
        language="en",
        turns=(Turn(index=0, speaker=Speaker.CUSTOMER, text=text),),
        redacted=True,
    )


def classified_result(output: IntentOutput, model_id: str) -> OperatorResult[IntentOutput]:
    """The intent result the graph hands to the verifier for a one-turn conversation."""
    return OperatorResult[IntentOutput](
        operator=IntentOperator.name,
        operator_version=IntentOperator.version,
        output=output,
        latency_ms=0.0,
        model_id=model_id,
    )


def record_case(
    case: GateCase,
    result: OperatorResult[IntentOutput] | None,
    errors: list[str],
    latency_ms: float,
) -> CaseRecord:
    classified = case.classified.output
    if result is None:
        outcome: Outcome = "failed"
        verified: str | None = None
        cost = None
        input_tokens = output_tokens = None
    else:
        verified = result.output.label
        cost = result.cost_usd
        input_tokens, output_tokens = result.input_tokens, result.output_tokens
        if verified == UNKNOWN_LABEL:
            outcome = "rejected"
        elif verified == classified.label:
            outcome = "confirmed"
        else:
            outcome = "overridden"
    label = final_label(outcome, classified.label, verified)
    return CaseRecord(
        conversation_id=case.conversation.id,
        truth=case.truth,
        candidates=[name for name, _ in classified.top_k],
        classifier_label=classified.label,
        classifier_confidence=classified.confidence,
        outcome=outcome,
        label=label,
        score=score_case(case.truth, classified.label, outcome, label),
        latency_ms=latency_ms,
        cost_usd=cost,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        errors=errors,
    )


# --- Running, with the cost fuse --------------------------------------------------------------


class RunResult(BaseModel):
    records: list[CaseRecord]
    fuse_tripped: bool
    spent_usd: float


async def run_cases(
    cases: Sequence[GateCase],
    verifier: IntentVerifier,
    *,
    concurrency: int,
    max_cost_usd: float | None,
    spent_usd: Callable[[], float],
    seed_call_usd: float,
    clock: Callable[[], float] = time.perf_counter,
) -> RunResult:
    """Verify the cases in order, at most ``concurrency`` at a time, under a cost fuse.

    Before each launch: if what has been billed so far plus ``concurrency`` calls at the
    costliest call seen (``seed_call_usd`` until one is seen) could exceed ``max_cost_usd``, no
    further case starts; those in flight finish. ``spent_usd`` reads the billed total, failed
    calls included. A tripped fuse leaves the run incomplete, which the verdict reports as such.
    ``max_cost_usd=None`` means no fuse, which only a dry run may use.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    slots = asyncio.Semaphore(concurrency)
    records: dict[int, CaseRecord] = {}
    costliest = seed_call_usd
    tripped = False

    async def verify(index: int, case: GateCase) -> None:
        nonlocal costliest
        try:
            start = clock()
            result, errors = await verifier(case.conversation, case.classified)
            record = record_case(case, result, errors, (clock() - start) * 1000)
            if record.cost_usd is not None:
                costliest = max(costliest, record.cost_usd)
            records[index] = record
        finally:
            slots.release()

    async with asyncio.TaskGroup() as group:
        for index, case in enumerate(cases):
            await slots.acquire()
            if max_cost_usd is not None and spent_usd() + concurrency * costliest > max_cost_usd:
                slots.release()
                tripped = True
                break
            group.create_task(verify(index, case))
    return RunResult(
        records=[records[i] for i in sorted(records)], fuse_tripped=tripped, spent_usd=spent_usd()
    )


def cost_counter_reader(model_id: str, operator: str) -> Callable[[], float]:
    """Billed USD since this call, from the LLM client's own cost counter (failed calls too)."""
    labels = {"model": model_id, "operator": operator}

    def read() -> float:
        return REGISTRY.get_sample_value("convintel_llm_cost_usd_total", labels) or 0.0

    baseline = read()
    return lambda: read() - baseline


class FakeVerifier:
    """Dry-run stand-in with the production verifier's interface and no network.

    It knows the truth (the real verifier never does) and answers from a per-case seeded RNG,
    through the production ``verified_output``, so a dry run exercises scoring and reporting
    with plausible numbers. They are not a prediction of the real verifier.
    """

    name = "intent_verifier"
    version = "dry-run"

    def __init__(self, truth: dict[str, str], cost_per_call_usd: float = 0.001) -> None:
        self._truth = truth
        self._cost = cost_per_call_usd
        self.spent_usd = 0.0

    async def warmup(self) -> None:
        return None

    async def __call__(
        self, conversation: Conversation, classified: OperatorResult[IntentOutput]
    ) -> tuple[OperatorResult[IntentOutput] | None, list[str]]:
        seed = int.from_bytes(hashlib.sha256(conversation.id.encode()).digest()[:8], "big")
        rng = random.Random(seed)
        labels = shuffled_candidates(
            conversation.id, [label for label, _ in classified.output.top_k]
        )
        truth = self._truth[conversation.id]
        draw = rng.random()
        if truth in labels:
            others = [label for label in labels if label != truth]
            chosen = truth if draw < 0.8 or not others else None if draw < 0.9 else others[0]
        else:
            chosen = None if draw < 0.5 else labels[0]
        _, output = verified_output(classified.output, chosen)
        self.spent_usd += self._cost
        return classified.model_copy(
            update={"output": output, "cost_usd": self._cost, "model_id": "fake:dry-run"}
        ), []


# --- Summary, criterion and report ------------------------------------------------------------


class GateSummary(BaseModel):
    split: SplitName
    n_split: int
    n_cases: int
    n_evaluated: int
    complete: bool
    fuse_tripped: bool
    table: dict[str, dict[VerifierColumn, int]]
    """Rows ``classifier_right`` / ``classifier_wrong``, columns the verifier's answer."""
    fixes: int
    breaks: int
    neutral_none: int
    no_change: int
    net: int
    p_value: float
    outcomes: dict[Outcome, int]
    recall_at_k: float | None
    n_classifier_wrong: int
    fix_ceiling: int
    """Classifier wrong and the true label among the candidates: the most fixes possible."""
    accuracy_below_classifier: float
    accuracy_below_hybrid: float
    accuracy_overall_classifier: float
    accuracy_overall_hybrid: float
    """Whole split: cases at or above τ keep the classifier's label in both columns."""
    spent_usd: float
    sum_result_cost_usd: float
    unpriced_results: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None


def _served_label(case: GateCase, record: CaseRecord | None) -> str:
    """The label the hybrid serves; a case the fuse never started keeps the classifier's."""
    return record.label if record is not None else case.classified.output.label


def summarize(
    split: SplitName,
    cases: Sequence[GateCase],
    run: RunResult,
    *,
    n_split: int,
    correct_above_tau: int,
    top_k: int,
) -> GateSummary:
    """Aggregate the records. Cases the fuse never started keep the classifier's label."""
    records = {r.conversation_id: r for r in run.records}
    scores = Counter(r.score for r in run.records)
    outcomes = Counter(r.outcome for r in run.records)
    table: dict[str, dict[VerifierColumn, int]] = {
        row: dict.fromkeys(COLUMNS, 0) for row in ("classifier_right", "classifier_wrong")
    }
    for r in run.records:
        row = "classifier_right" if r.classifier_label == r.truth else "classifier_wrong"
        table[row][verifier_column(r.truth, r.outcome, r.label)] += 1
    truth = [c.truth for c in cases]
    candidates = [[name for name, _ in c.classified.output.top_k] for c in cases]
    classifier_right = sum(c.classified.output.label == c.truth for c in cases)
    hybrid_right = sum(_served_label(c, records.get(c.conversation.id)) == c.truth for c in cases)
    wrong = [c for c in cases if c.classified.output.label != c.truth]
    n = len(cases)
    latencies = [r.latency_ms for r in run.records]
    return GateSummary(
        split=split,
        n_split=n_split,
        n_cases=n,
        n_evaluated=len(run.records),
        complete=len(run.records) == n and not run.fuse_tripped,
        fuse_tripped=run.fuse_tripped,
        table=table,
        fixes=scores["fix"],
        breaks=scores["break"],
        neutral_none=scores["neutral_none"],
        no_change=scores["no_change"],
        net=scores["fix"] - scores["break"],
        p_value=mcnemar_exact_p(scores["fix"], scores["break"]),
        outcomes={o: outcomes[o] for o in OUTCOMES},
        recall_at_k=recall_at_k(candidates, truth, top_k),
        n_classifier_wrong=len(wrong),
        fix_ceiling=sum(c.truth in dict(c.classified.output.top_k) for c in wrong),
        accuracy_below_classifier=classifier_right / n if n else 0.0,
        accuracy_below_hybrid=hybrid_right / n if n else 0.0,
        accuracy_overall_classifier=(correct_above_tau + classifier_right) / n_split,
        accuracy_overall_hybrid=(correct_above_tau + hybrid_right) / n_split,
        spent_usd=run.spent_usd,
        sum_result_cost_usd=sum(r.cost_usd or 0.0 for r in run.records),
        unpriced_results=sum(r.cost_usd is None and r.outcome != "failed" for r in run.records),
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
    )


class Condition(BaseModel):
    name: str
    observed: str
    required: str
    passed: bool


class GateVerdict(BaseModel):
    conditions: list[Condition]
    verdict: Verdict
    decides: bool
    """Only the criterion's decision split decides; on any other split it is for reference."""


def evaluate_criterion(summary: GateSummary, criterion: Criterion) -> GateVerdict:
    """Every condition must hold; an incomplete run is INCONCLUSIVE, never PASS."""
    rejected_share = summary.outcomes["rejected"] / summary.n_cases if summary.n_cases else 0.0
    conditions = [
        Condition(
            name="net = fixes - breaks",
            observed=f"{summary.net} ({summary.fixes} - {summary.breaks})",
            required=f"≥ {criterion.min_net}",
            passed=summary.net >= criterion.min_net,
        ),
        Condition(
            name="exact two-sided McNemar p",
            observed=f"{summary.p_value:.4g}",
            required=f"< {criterion.max_p_value:g}",
            passed=summary.p_value < criterion.max_p_value,
        ),
        Condition(
            name="rejected share",
            observed=f"{100 * rejected_share:.1f} % "
            f"({summary.outcomes['rejected']}/{summary.n_cases})",
            required=f"≤ {100 * criterion.max_rejected_share:g} %",
            passed=rejected_share <= criterion.max_rejected_share,
        ),
        Condition(
            name="failed",
            observed=str(summary.outcomes["failed"]),
            required=f"≤ {criterion.max_failed}",
            passed=summary.outcomes["failed"] <= criterion.max_failed,
        ),
    ]
    if not summary.complete:
        verdict: Verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS" if all(c.passed for c in conditions) else "FAIL"
    return GateVerdict(
        conditions=conditions, verdict=verdict, decides=summary.split == criterion.decision_split
    )


class RunMeta(BaseModel):
    dry_run: bool
    split: SplitName
    classifier_model_id: str
    tau: float
    top_k: int
    verifier: str
    llm_model_id: str
    prompt_id: str
    descriptions_version: int
    concurrency: int
    max_cost_usd: float | None
    """None only for a dry run without a fuse; never infinity, which strict JSON cannot hold."""
    git_commit: str
    started_at: str


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f} %"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f} ms"


RIGHT_ROW_NOTES: dict[VerifierColumn, str] = {
    "right": "no change",
    "wrong": "break",
    "none": "break",
    "failed": "no change",
}
WRONG_ROW_NOTES: dict[VerifierColumn, str] = {
    "right": "fix",
    "wrong": "no change",
    "none": "neutral",
    "failed": "no change",
}


def _table_row(
    name: str, counts: dict[VerifierColumn, int], notes: dict[VerifierColumn, str]
) -> str:
    cells = " | ".join(f"{counts[c]} ({notes[c]})" for c in COLUMNS)
    return f"| **{name}** | {cells} |"


def render_report(meta: RunMeta, summary: GateSummary, verdict: GateVerdict) -> str:
    """The Markdown pasted into reports/verifier-gate.md, one split per call."""
    title = f"### {summary.split} (n = {summary.n_split}, {summary.n_cases} below τ = {meta.tau})"
    t = summary.table
    lines = [title, ""]
    if meta.dry_run:
        lines += ["**DRY RUN: fake verifier, no API calls. These numbers are not results.**", ""]
    if not summary.complete:
        lines += [
            f"**Incomplete run: {summary.n_evaluated} of {summary.n_cases} cases evaluated"
            f"{' (cost fuse tripped)' if summary.fuse_tripped else ''}.**",
            "",
        ]
    lines += [
        f"Classifier `{meta.classifier_model_id}`, top-{meta.top_k}; verifier `{meta.verifier}`, "
        f"`{meta.llm_model_id}`, prompt `{meta.prompt_id}`, "
        f"descriptions v{meta.descriptions_version}; "
        f"commit `{meta.git_commit[:7]}`, concurrency {meta.concurrency}.",
        "",
        "| | Verifier right | Verifier wrong | NONE | Failed |",
        "|---|---|---|---|---|",
        _table_row("Classifier right", t["classifier_right"], RIGHT_ROW_NOTES),
        _table_row("Classifier wrong", t["classifier_wrong"], WRONG_ROW_NOTES),
        "",
        "| | Value |",
        "|---|---|",
        f"| Fixes / breaks / neutral NONE / no change | {summary.fixes} / {summary.breaks} / "
        f"{summary.neutral_none} / {summary.no_change} |",
        f"| Net (fixes - breaks) | {summary.net:+d} |",
        f"| Exact McNemar p (two-sided) | {summary.p_value:.4g} |",
        "| Outcomes confirmed / overridden / rejected / failed | "
        + " / ".join(str(summary.outcomes[o]) for o in OUTCOMES)
        + " |",
        f"| recall@{meta.top_k} of the cases | {_pct(summary.recall_at_k)} |",
        f"| Classifier wrong / fix ceiling (true label in top-{meta.top_k}) | "
        f"{summary.n_classifier_wrong} / {summary.fix_ceiling} |",
        f"| Accuracy below τ: classifier / hybrid | {_pct(summary.accuracy_below_classifier)} / "
        f"{_pct(summary.accuracy_below_hybrid)} |",
        f"| Accuracy on all {summary.n_split}: classifier / hybrid | "
        f"{_pct(summary.accuracy_overall_classifier)} / {_pct(summary.accuracy_overall_hybrid)} |",
        f"| Cost: billed / per evaluated case | ${summary.spent_usd:.4f} / "
        f"${summary.spent_usd / summary.n_evaluated if summary.n_evaluated else 0:.5f} |",
        f"| Verifier latency p50 / p95 | {_ms(summary.latency_p50_ms)} / "
        f"{_ms(summary.latency_p95_ms)} |",
        "",
        "| Condition | Observed | Required | Result |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {c.name} | {c.observed} | {c.required} | {'PASS' if c.passed else 'FAIL'} |"
        for c in verdict.conditions
    ]
    role = "decides" if verdict.decides else "for reference only; the decision is on validation"
    lines += ["", f"**Criterion: {verdict.verdict}** ({role})."]
    return "\n".join(lines)


# --- Wiring the production configuration -----------------------------------------------------


def check_production_config(expected: Expected, settings: Settings) -> list[str]:
    """Mismatches between the pre-registered configuration and what production would run."""
    problems: list[str] = []
    prompt_id = f"{PROMPT_NAME}/v{PROMPT_VERSION}"
    model_id = f"{settings.llm_provider}:{settings.llm_model}"
    if prompt_id != expected.prompt_id:
        problems.append(f"prompt {prompt_id} != {expected.prompt_id}")
    if expected.descriptions_version != DESCRIPTIONS_VERSION:
        problems.append(f"descriptions v{DESCRIPTIONS_VERSION} != v{expected.descriptions_version}")
    if expected.top_k != VERIFIER_TOP_K:
        problems.append(f"top_k {VERIFIER_TOP_K} != {expected.top_k}")
    if model_id != expected.llm_model_id:
        problems.append(f"LLM {model_id} != {expected.llm_model_id}")
    if compute_cost(settings.llm_provider, settings.llm_model, 1, 1) is None:
        problems.append(f"{model_id} has no price in PRICES: the cost fuse cannot work")
    return problems


def production_verifier(settings: Settings) -> tuple[LLMClient, LLMIntentVerifier]:
    """The verifier exactly as ``build_pipeline`` builds it with the flag on."""
    client = LLMClient(settings)
    return client, LLMIntentVerifier(client)


def build_cases(
    split: SplitName,
    rows: Sequence[int],
    texts: Sequence[str],
    truth: Sequence[str],
    outputs: Sequence[IntentOutput],
    model_id: str,
) -> list[GateCase]:
    return [
        GateCase(
            conversation=make_conversation(split, row, text),
            truth=label,
            classified=classified_result(output, model_id),
        )
        for row, text, label, output in zip(rows, texts, truth, outputs, strict=True)
    ]


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


async def _main(args: argparse.Namespace) -> int:
    config = load_gate_config(args.config)
    expected = config.expected
    split: SplitName = args.split
    settings = get_settings()
    problems = check_production_config(expected, settings)
    if problems:
        raise GateConfigError("; ".join(problems))
    concurrency = args.concurrency or config.run.concurrency

    directory, model_id = resolve_model_uri(
        DEFAULT_MODEL_URI, args.cache_dir, settings.mlflow_tracking_uri
    )
    if model_id != expected.classifier_model_id:
        raise GateConfigError(f"champion is {model_id}, expected {expected.classifier_model_id}")
    model = load_bundle(directory, model_id, device=args.device)
    if model.threshold != expected.tau:
        raise GateConfigError(f"τ {model.threshold} != {expected.tau}")
    data, rows = load_splits(load_config())[split]
    if tuple(data.label_names) != tuple(model.labels):
        raise GateConfigError(f"{split} label ids do not match the model's label order")

    probs = softmax(model.predict_logits(data.texts), model.temperature)
    outputs = [
        pick_intent(probs[i : i + 1], model.labels, VERIFIER_TOP_K) for i in range(len(probs))
    ]
    confidences = np.array([o.confidence for o in outputs], dtype=np.float64)
    truth = [data.label_names[i] for i in data.labels.tolist()]
    below = below_threshold(confidences, expected.tau)
    if int(below.sum()) != expected.below_tau[split]:
        raise GateConfigError(
            f"{int(below.sum())} cases below τ, expected {expected.below_tau[split]}"
        )
    correct_above = sum(
        o.label == t for o, t, b in zip(outputs, truth, below, strict=True) if not b
    )
    picked = [i for i, b in enumerate(below) if b]
    cases = build_cases(
        split,
        [int(rows[i]) for i in picked],
        [data.texts[i] for i in picked],
        [truth[i] for i in picked],
        [outputs[i] for i in picked],
        model_id,
    )

    verifier: IntentVerifier
    if args.dry_run:
        fake = FakeVerifier({c.conversation.id: c.truth for c in cases})
        verifier, spent, verifier_id, llm_id = (
            fake,
            (lambda: fake.spent_usd),
            "FakeVerifier",
            "fake:dry-run",
        )
        max_cost: float | None = args.max_cost_usd
    else:
        client, real = production_verifier(settings)
        await real.warmup()
        verifier, verifier_id, llm_id = real, f"LLMIntentVerifier {real.version}", client.model_id
        spent = cost_counter_reader(client.model_id, real.name)
        max_cost = args.max_cost_usd

    meta = RunMeta(
        dry_run=args.dry_run,
        split=split,
        classifier_model_id=model_id,
        tau=expected.tau,
        top_k=VERIFIER_TOP_K,
        verifier=verifier_id,
        llm_model_id=llm_id,
        prompt_id=f"{PROMPT_NAME}/v{PROMPT_VERSION}",
        descriptions_version=DESCRIPTIONS_VERSION,
        concurrency=concurrency,
        max_cost_usd=max_cost,
        git_commit=_git_commit(),
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    run = await run_cases(
        cases,
        verifier,
        concurrency=concurrency,
        max_cost_usd=max_cost,
        spent_usd=spent,
        seed_call_usd=config.run.fuse_seed_call_usd,
    )
    summary = summarize(
        split, cases, run, n_split=len(truth), correct_above_tau=correct_above, top_k=VERIFIER_TOP_K
    )
    verdict = evaluate_criterion(summary, config.criterion)

    torch = importlib.import_module("torch")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    payload = {
        "meta": meta.model_dump(),
        "device": device,
        "config": config.model_dump(),
        "summary": summary.model_dump(),
        "verdict": verdict.model_dump(),
        "records": [r.model_dump() for r in run.records],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    kind = "dry-run" if args.dry_run else "run"
    out = args.output_dir / f"verifier-gate-{split}-{kind}-{stamp}.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {out}\n")
    print(render_report(meta, summary, verdict))
    return 0 if summary.complete else 1


def positive_finite_usd(value: str) -> float:
    """A cost fuse in USD. NaN and infinity are refused: every comparison with NaN is False and
    nothing exceeds infinity, so either would silently disable the fuse."""
    try:
        usd = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
    if not math.isfinite(usd) or usd <= 0:
        raise argparse.ArgumentTypeError(f"must be finite and > 0, got {value!r}")
    return usd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluation gate for the LLM intent verifier.")
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--dry-run", action="store_true", help="fake verifier, no API calls")
    parser.add_argument(
        "--max-cost-usd", type=positive_finite_usd, default=None, help="cost fuse (real runs)"
    )
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--confirm-test", action="store_true", help="required for --split test")
    parser.add_argument("--config", type=Path, default=DEFAULT_GATE_CONFIG)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    if args.split == "test" and not args.confirm_test:
        parser.error("--split test is the one-shot final report: add --confirm-test")
    if not args.dry_run and args.max_cost_usd is None:
        parser.error("a real run needs --max-cost-usd")
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_main(parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
