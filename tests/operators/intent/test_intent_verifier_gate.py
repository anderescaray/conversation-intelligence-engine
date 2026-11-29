"""`training/intent/verifier_gate.py`: scoring, McNemar, criterion, cost fuse and wiring.

No torch, data or network: the classifier is replaced by hand-built `IntentOutput`s and the LLM by
`FakeStructuredChatModel`.
"""

import asyncio
import json
from collections.abc import Iterator
from typing import Any

import pytest
import yaml
from pydantic import SecretStr, ValidationError

from convintel.config import Settings, get_settings
from convintel.contracts import Conversation, IntentOutput, OperatorResult, Speaker
from convintel.llm import LLMClient
from convintel.llm.testing import FakeStructuredChatModel, tool_answer
from convintel.operators.intent import IntentOperator
from convintel.operators.intent.descriptions import intent_descriptions
from convintel.operators.intent.operator import UNKNOWN_LABEL
from convintel.pipeline.factory import build_pipeline
from convintel.pipeline.verifier import (
    LETTERS,
    LLMIntentVerifier,
    Outcome,
    answer_model,
    shuffled_candidates,
    verified_output,
)
from training.intent.verifier_gate import (
    DEFAULT_GATE_CONFIG,
    CaseRecord,
    Criterion,
    FakeVerifier,
    GateCase,
    GateSummary,
    RunMeta,
    RunResult,
    VerifierGateConfig,
    build_cases,
    check_production_config,
    cost_counter_reader,
    evaluate_criterion,
    final_label,
    load_gate_config,
    make_conversation,
    mcnemar_exact_p,
    parse_args,
    production_verifier,
    record_case,
    run_cases,
    score_case,
    summarize,
)

LABELS = ("a", "b", "c", "d", "e", "f")


@pytest.fixture(autouse=True)
def _clean_settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "llm_provider": "anthropic",
        "llm_model": "claude-haiku-4-5",
        "anthropic_api_key": SecretStr("test-key"),
        **overrides,
    }
    return Settings(_env_file=None, **values)  # pyright: ignore[reportCallIssue]


def _output(top: str, candidates: tuple[str, ...] = LABELS[:5]) -> IntentOutput:
    """A classifier output whose top-1 is `top`, then the other candidates in order."""
    ranked = [top, *(c for c in candidates if c != top)][:5]
    probs = [0.5, 0.2, 0.1, 0.1, 0.1][: len(ranked)]
    return IntentOutput(
        label=top,
        confidence=probs[0],
        source="classifier",
        top_k=list(zip(ranked, probs, strict=True)),
    )


def _cases(
    specs: list[tuple[str, str]], candidates: tuple[str, ...] = LABELS[:5]
) -> list[GateCase]:
    """One case per (truth, classifier top-1), with rows 0, 1, 2, ..."""
    return build_cases(
        "validation",
        list(range(len(specs))),
        [f"synthetic utterance {i}" for i in range(len(specs))],
        [truth for truth, _ in specs],
        [_output(top, candidates) for _, top in specs],
        "intent-classifier/v1",
    )


# --- The pre-registered config ----------------------------------------------------------------


def test_the_committed_criterion_is_the_pre_registered_one() -> None:
    # Pinned here so that loosening the YAML after seeing results fails a test.
    config = load_gate_config()

    assert config.criterion == Criterion(
        decision_split="validation",
        min_net=8,
        max_p_value=0.05,
        max_rejected_share=0.10,
        max_failed=0,
    )
    assert config.expected.below_tau == {"validation": 150, "test": 383}
    assert config.expected.top_k == 5
    assert config.expected.llm_model_id == "anthropic:claude-haiku-4-5"


def test_unknown_config_keys_are_rejected() -> None:
    raw = yaml.safe_load(DEFAULT_GATE_CONFIG.read_text(encoding="utf-8"))
    raw["criterion"]["min_fixes"] = 1

    with pytest.raises(ValidationError):
        VerifierGateConfig.model_validate(raw)


def test_the_production_config_matches_the_pre_registered_one() -> None:
    assert check_production_config(load_gate_config().expected, _settings()) == []


def test_an_unpriced_or_different_model_is_refused() -> None:
    problems = check_production_config(load_gate_config().expected, _settings(llm_model="other"))

    assert any("no price" in p for p in problems)
    assert any("LLM anthropic:other" in p for p in problems)


async def test_the_gate_verifier_is_the_one_build_pipeline_plugs_in() -> None:
    """Drift guard: the gate evaluates exactly what production would run with the flag on."""
    settings = _settings(intent_verifier_enabled=True)
    expected = load_gate_config().expected
    pipeline = build_pipeline(settings)
    production = pipeline._verify  # pyright: ignore[reportPrivateUsage]
    intent = pipeline._intent  # pyright: ignore[reportPrivateUsage]
    client, gate = production_verifier(settings)
    assert isinstance(production, LLMIntentVerifier)
    assert isinstance(intent, IntentOperator)

    await production.warmup()  # loads the prompt and builds the chat model, no network
    await gate.warmup()

    for verifier, model_id in ((production, production._client.model_id), (gate, client.model_id)):  # pyright: ignore[reportPrivateUsage]
        prompt = verifier._prompt  # pyright: ignore[reportPrivateUsage]
        assert prompt is not None
        assert prompt.id == expected.prompt_id
        assert verifier._descriptions == intent_descriptions(expected.descriptions_version)  # pyright: ignore[reportPrivateUsage]
        assert model_id == expected.llm_model_id
        assert verifier.version == production.version
    assert intent._top_k == expected.top_k  # pyright: ignore[reportPrivateUsage]


# --- McNemar ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fixes", "breaks", "expected"),
    [
        # Reference values from scipy.stats.binomtest(min, n, 0.5).pvalue (two-sided).
        (25, 8, 0.004551384132355452),
        (12, 9, 0.6636238098144531),
        (8, 0, 2 / 2**8),  # one tail is a single outcome: 2 * 0.5**8
        (0, 0, 1.0),  # no discordant pair: no evidence
        (1, 0, 1.0),  # 2 * 0.5 = 1, capped
        (5, 5, 1.0),  # symmetric: capped at 1
    ],
)
def test_mcnemar_exact_p_matches_known_values(fixes: int, breaks: int, expected: float) -> None:
    assert mcnemar_exact_p(fixes, breaks) == pytest.approx(expected, rel=1e-12)


def test_mcnemar_is_symmetric_and_rejects_negative_counts() -> None:
    assert mcnemar_exact_p(25, 8) == mcnemar_exact_p(8, 25)
    with pytest.raises(ValueError):
        mcnemar_exact_p(-1, 3)


# --- Scoring ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("truth", "classifier", "outcome", "label", "score"),
    [
        ("a", "a", "confirmed", "a", "no_change"),
        ("a", "a", "overridden", "b", "break"),
        ("a", "a", "rejected", UNKNOWN_LABEL, "break"),
        ("a", "a", "failed", "a", "no_change"),
        ("a", "b", "overridden", "a", "fix"),
        ("a", "b", "confirmed", "b", "no_change"),
        ("a", "b", "overridden", "c", "no_change"),
        ("a", "b", "rejected", UNKNOWN_LABEL, "neutral_none"),
        ("a", "b", "failed", "b", "no_change"),
    ],
)
def test_score_case_follows_the_humans_rule(
    truth: str, classifier: str, outcome: Outcome, label: str, score: str
) -> None:
    assert score_case(truth, classifier, outcome, label) == score


def test_final_label_is_what_the_pipeline_would_serve() -> None:
    assert final_label("failed", "a", None) == "a"
    assert final_label("rejected", "a", UNKNOWN_LABEL) == UNKNOWN_LABEL
    assert final_label("overridden", "a", "b") == "b"
    with pytest.raises(ValueError):
        final_label("confirmed", "a", None)


def test_record_case_derives_the_outcome_and_keeps_no_text() -> None:
    (case,) = _cases([("b", "a")])
    _, overridden = verified_output(case.classified.output, "b")
    result = case.classified.model_copy(update={"output": overridden, "cost_usd": 0.001})

    record = record_case(case, result, [], 12.0)
    failed = record_case(case, None, ["intent_verifier:LLMError"], 3.0)

    assert (record.outcome, record.label, record.score) == ("overridden", "b", "fix")
    assert (failed.outcome, failed.label, failed.score) == ("failed", "a", "no_change")
    assert (failed.input_tokens, failed.output_tokens) == (None, None)
    assert "synthetic utterance" not in record.model_dump_json()


def test_cases_are_one_turn_redacted_customer_conversations_with_stable_ids() -> None:
    conversation = make_conversation("test", 42, "hello")

    assert conversation.id == "b77-test-42"
    assert conversation.redacted
    assert [(t.speaker, t.text) for t in conversation.turns] == [(Speaker.CUSTOMER, "hello")]
    assert make_conversation("test", 42, "hello") == conversation


# --- Summary and criterion --------------------------------------------------------------------


def _records(cases: list[GateCase], answers: list[str | Exception | None]) -> RunResult:
    """Records for `cases` where each answer is a label, None (NONE) or an exception (failed)."""
    records: list[CaseRecord] = []
    for case, answer in zip(cases, answers, strict=True):
        if isinstance(answer, Exception):
            records.append(record_case(case, None, ["intent_verifier:LLMError"], 1.0))
            continue
        _, output = verified_output(case.classified.output, answer)
        result = case.classified.model_copy(update={"output": output, "cost_usd": 0.001})
        records.append(record_case(case, result, [], 1.0))
    return RunResult(records=records, fuse_tripped=False, spent_usd=0.001 * len(records))


def test_summarize_fills_the_table_counts_and_accuracies() -> None:
    cases = _cases([("a", "a"), ("a", "a"), ("b", "a"), ("b", "a"), ("c", "a"), ("a", "a")])
    # right->right, right->NONE (break), wrong->fix, wrong->NONE (neutral), wrong->wrong, failed
    run = _records(cases, ["a", None, "b", None, "d", RuntimeError()])

    summary = summarize("validation", cases, run, n_split=10, correct_above_tau=4, top_k=5)

    assert summary.table["classifier_right"] == {"right": 1, "wrong": 0, "none": 1, "failed": 1}
    assert summary.table["classifier_wrong"] == {"right": 1, "wrong": 1, "none": 1, "failed": 0}
    assert (summary.fixes, summary.breaks, summary.neutral_none, summary.no_change) == (1, 1, 1, 3)
    assert summary.outcomes == {"confirmed": 1, "overridden": 2, "rejected": 2, "failed": 1}
    assert summary.n_classifier_wrong == 3
    assert summary.fix_ceiling == 3  # b and c are in every case's top-5
    assert summary.accuracy_below_classifier == pytest.approx(3 / 6)
    assert summary.accuracy_below_hybrid == pytest.approx(3 / 6)  # b fixed, a lost to NONE
    # Cases at or above τ keep the classifier's label: 4 right out of the other 4.
    assert summary.accuracy_overall_classifier == pytest.approx((4 + 3) / 10)
    assert summary.recall_at_k == pytest.approx(1.0)
    assert summary.complete


def test_cases_the_fuse_never_started_keep_the_classifier_label() -> None:
    cases = _cases([("b", "a"), ("a", "a")])
    run = _records(cases[:1], ["b"]).model_copy(update={"fuse_tripped": True})

    summary = summarize("validation", cases, run, n_split=2, correct_above_tau=0, top_k=5)

    assert summary.accuracy_below_hybrid == 1.0  # fixed case + untouched right case
    assert not summary.complete


def _summary(**overrides: Any) -> GateSummary:
    base: dict[str, Any] = {
        "split": "validation",
        "n_split": 1002,
        "n_cases": 150,
        "n_evaluated": 150,
        "complete": True,
        "fuse_tripped": False,
        "table": {},
        "fixes": 25,
        "breaks": 8,
        "neutral_none": 0,
        "no_change": 117,
        "net": 17,
        "p_value": mcnemar_exact_p(25, 8),
        "outcomes": {"confirmed": 100, "overridden": 40, "rejected": 10, "failed": 0},
        "recall_at_k": 0.93,
        "n_classifier_wrong": 59,
        "fix_ceiling": 49,
        "accuracy_below_classifier": 0.6,
        "accuracy_below_hybrid": 0.7,
        "accuracy_overall_classifier": 0.9,
        "accuracy_overall_hybrid": 0.92,
        "spent_usd": 0.2,
        "sum_result_cost_usd": 0.2,
        "unpriced_results": 0,
        "latency_p50_ms": 900.0,
        "latency_p95_ms": 1500.0,
    }
    return GateSummary(**(base | overrides))


CRITERION = load_gate_config().criterion


def _passed(summary: GateSummary) -> dict[str, bool]:
    return {c.name: c.passed for c in evaluate_criterion(summary, CRITERION).conditions}


def test_a_run_meeting_every_condition_passes_and_decides_on_validation() -> None:
    verdict = evaluate_criterion(_summary(), CRITERION)

    assert verdict.verdict == "PASS"
    assert verdict.decides
    assert not evaluate_criterion(_summary(split="test"), CRITERION).decides


@pytest.mark.parametrize(("net", "passed"), [(8, True), (7, False)])
def test_net_must_reach_eight(net: int, passed: bool) -> None:
    assert _passed(_summary(net=net))["net = fixes - breaks"] is passed


@pytest.mark.parametrize(("p", "passed"), [(0.0499, True), (0.05, False)])
def test_the_p_value_must_be_strictly_below_005(p: float, passed: bool) -> None:
    assert _passed(_summary(p_value=p))["exact two-sided McNemar p"] is passed


@pytest.mark.parametrize(("rejected", "passed"), [(15, True), (16, False)])
def test_at_most_ten_percent_rejected(rejected: int, passed: bool) -> None:
    outcomes = {"confirmed": 100, "overridden": 50 - rejected, "rejected": rejected, "failed": 0}
    assert _passed(_summary(outcomes=outcomes))["rejected share"] is passed


def test_a_single_failure_fails_the_gate() -> None:
    outcomes = {"confirmed": 100, "overridden": 39, "rejected": 10, "failed": 1}
    verdict = evaluate_criterion(_summary(outcomes=outcomes), CRITERION)

    assert verdict.verdict == "FAIL"


def test_an_incomplete_run_is_inconclusive_never_pass() -> None:
    summary = _summary(complete=False, fuse_tripped=True, n_evaluated=120)

    assert evaluate_criterion(summary, CRITERION).verdict == "INCONCLUSIVE"


# --- Running and the cost fuse ----------------------------------------------------------------


class CostlyVerifier:
    """Confirms every case at a fixed cost and records the peak number of calls in flight."""

    name = "intent_verifier"
    version = "test"

    def __init__(self, cost: float) -> None:
        self.cost = cost
        self.spent = 0.0
        self.in_flight = 0
        self.peak = 0

    async def warmup(self) -> None:
        return None

    async def __call__(
        self, conversation: Conversation, classified: OperatorResult[IntentOutput]
    ) -> tuple[OperatorResult[IntentOutput] | None, list[str]]:
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        await asyncio.sleep(0.001)
        self.in_flight -= 1
        self.spent += self.cost
        _, output = verified_output(classified.output, classified.output.label)
        return classified.model_copy(update={"output": output, "cost_usd": self.cost}), []


async def test_the_fuse_stops_launching_before_the_budget_can_be_exceeded() -> None:
    verifier = CostlyVerifier(cost=0.01)
    cases = _cases([("a", "a")] * 20)

    run = await run_cases(
        cases,
        verifier,
        concurrency=1,
        max_cost_usd=0.05,
        spent_usd=lambda: verifier.spent,
        seed_call_usd=0.01,
    )

    assert run.fuse_tripped
    assert len(run.records) == 5  # 0.00 .. 0.04 spent + 0.01 reserve fit; 0.05 + 0.01 does not
    assert run.spent_usd == pytest.approx(0.05)


@pytest.mark.parametrize("concurrency", [1, 3])
async def test_with_concurrency_the_budget_still_holds(concurrency: int) -> None:
    verifier = CostlyVerifier(cost=0.01)
    cases = _cases([("a", "a")] * 30)

    run = await run_cases(
        cases,
        verifier,
        concurrency=concurrency,
        max_cost_usd=0.1,
        spent_usd=lambda: verifier.spent,
        seed_call_usd=0.01,
    )

    assert run.fuse_tripped
    assert run.spent_usd <= 0.1 + 1e-12
    assert verifier.peak <= concurrency


async def test_a_sufficient_budget_runs_every_case_in_order() -> None:
    verifier = CostlyVerifier(cost=0.001)
    cases = _cases([("a", "a"), ("b", "a"), ("c", "c")])

    run = await run_cases(
        cases,
        verifier,
        concurrency=2,
        max_cost_usd=1.0,
        spent_usd=lambda: verifier.spent,
        seed_call_usd=0.003,
    )

    assert not run.fuse_tripped
    assert [r.conversation_id for r in run.records] == [c.conversation.id for c in cases]
    assert verifier.peak <= 2


async def test_the_fake_verifier_is_deterministic_and_costs_what_it_says() -> None:
    cases = _cases([("a", "a"), ("b", "a"), ("f", "a")])
    truth = {c.conversation.id: c.truth for c in cases}
    first, second = FakeVerifier(truth), FakeVerifier(truth)

    async def labels(fake: FakeVerifier) -> list[str]:
        run = await run_cases(
            cases,
            fake,
            concurrency=2,
            max_cost_usd=1.0,
            spent_usd=lambda: fake.spent_usd,
            seed_call_usd=0.003,
        )
        return [r.label for r in run.records]

    assert await labels(first) == await labels(second)
    assert first.spent_usd == pytest.approx(0.003)


# --- Wiring with the real verifier ------------------------------------------------------------


def _letter(conversation_id: str, candidates: list[str], label: str | None) -> str:
    if label is None:
        return "NONE"
    return LETTERS[shuffled_candidates(conversation_id, candidates).index(label)]


async def test_the_real_verifier_runs_through_the_gate_and_the_cost_counter() -> None:
    # The real verifier renders real taxonomy descriptions, so real Banking77 labels.
    real = tuple(sorted(intent_descriptions(3)))[:5]
    cases = _cases([(real[1], real[0]), (real[0], real[0])], real)
    answers = [real[1], None]  # a fix, then a NONE on a right classifier: a break
    schema = answer_model(5)
    chat = FakeStructuredChatModel(
        responses=[
            tool_answer(
                schema,
                {
                    "reasoning": "synthetic",
                    "choice": _letter(
                        case.conversation.id,
                        [name for name, _ in case.classified.output.top_k],
                        answer,
                    ),
                },
                input_tokens=100,
                output_tokens=20,
            )
            for case, answer in zip(cases, answers, strict=True)
        ]
    )
    client = LLMClient(_settings(), chat_model=chat)
    verifier = LLMIntentVerifier(client)
    await verifier.warmup()
    spent = cost_counter_reader(client.model_id, verifier.name)

    run = await run_cases(
        cases, verifier, concurrency=1, max_cost_usd=1.0, spent_usd=spent, seed_call_usd=0.003
    )

    assert [(r.outcome, r.score) for r in run.records] == [
        ("overridden", "fix"),
        ("rejected", "break"),
    ]
    per_call = (100 * 1.00 + 20 * 5.00) / 1_000_000  # PRICES for claude-haiku-4-5
    assert run.spent_usd == pytest.approx(2 * per_call)
    assert [r.cost_usd for r in run.records] == pytest.approx([per_call, per_call])
    assert [(r.input_tokens, r.output_tokens) for r in run.records] == [(100, 20), (100, 20)]


# --- The cost fuse argument -------------------------------------------------------------------

REAL_RUN = ["--split", "validation"]


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0"])
def test_a_fuse_that_could_never_trip_or_always_trips_is_refused(value: str) -> None:
    # nan and inf would silently disable the fuse (no comparison is True); 0 and -inf are not
    # budgets. The parser refuses them for real runs and dry runs alike.
    with pytest.raises(SystemExit):
        parse_args([*REAL_RUN, "--max-cost-usd", value])
    with pytest.raises(SystemExit):
        parse_args([*REAL_RUN, "--dry-run", "--max-cost-usd", value])


def test_a_finite_positive_fuse_is_accepted() -> None:
    assert parse_args([*REAL_RUN, "--max-cost-usd", "0.40"]).max_cost_usd == pytest.approx(0.40)


def test_a_real_run_needs_a_fuse() -> None:
    with pytest.raises(SystemExit):
        parse_args(REAL_RUN)


def test_a_dry_run_without_a_fuse_serialises_as_strict_json() -> None:
    args = parse_args([*REAL_RUN, "--dry-run"])
    meta = RunMeta(
        dry_run=True,
        split="validation",
        classifier_model_id="intent-classifier/v1",
        tau=0.861,
        top_k=5,
        verifier="FakeVerifier",
        llm_model_id="fake:dry-run",
        prompt_id="intent_verifier/v1",
        descriptions_version=3,
        concurrency=4,
        max_cost_usd=args.max_cost_usd,
        git_commit="0" * 40,
        started_at="2026-01-01T00:00:00+00:00",
    )

    dumped = json.dumps(meta.model_dump(), allow_nan=False)  # raises on inf or nan

    assert json.loads(dumped)["max_cost_usd"] is None


async def test_no_fuse_runs_every_case() -> None:
    verifier = CostlyVerifier(cost=1.0)
    cases = _cases([("a", "a")] * 5)

    run = await run_cases(
        cases,
        verifier,
        concurrency=2,
        max_cost_usd=None,
        spent_usd=lambda: verifier.spent,
        seed_call_usd=0.003,
    )

    assert not run.fuse_tripped
    assert len(run.records) == 5
