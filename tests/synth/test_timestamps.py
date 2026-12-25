import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from convintel.config import Settings
from convintel.errors import ConvIntelError
from convintel.llm import LLMClient
from convintel.llm.testing import FakeStructuredChatModel, tool_answer
from scripts.synth import audio, audit, generate, judge_check, predict_flips, rejudge
from scripts.synth import merge as merge_module
from scripts.synth import scenarios as scenario_module
from scripts.synth import schema as timing_schema
from scripts.synth.judge_check import DEFAULT_CONTROLS, GateReport, load_controls, run_gate
from scripts.synth.merge import merge
from scripts.synth.predict_flips import predict_source
from scripts.synth.scenarios import plan_report, scenarios
from scripts.synth.schema import Attempt, Draft, JudgeObservation, Report, RunSpec, TimedRecord
from scripts.synth.storage import read_jsonl, write_jsonl
from tests.synth.test_guide import _source
from tests.synth.test_judge import truthful
from tests.synth.test_synth_audio import FakeRenderer

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[], datetime]:
    current = datetime(2026, 12, 12, tzinfo=UTC)

    def tick() -> datetime:
        nonlocal current
        current += timedelta(milliseconds=1)
        return current

    for module in (
        audio,
        audit,
        generate,
        judge_check,
        rejudge,
        merge_module,
        predict_flips,
        scenario_module,
        timing_schema,
    ):
        monkeypatch.setattr(module, "utc_now", tick)
    return tick


def assert_window(record: TimedRecord, before: datetime, after: datetime) -> None:
    assert record.started_at is not None and record.finished_at is not None
    assert before <= record.started_at <= record.finished_at <= after
    data = json.loads(record.model_dump_json())
    assert data["started_at"].endswith("Z") and data["finished_at"].endswith("Z")
    assert type(record).model_validate_json(record.model_dump_json()) == record


def test_legacy_records_do_not_acquire_fabricated_timestamps() -> None:
    paths = [
        (RunSpec, "candidates/pilot-v3.5-2026-12-12/run.json"),
        (Report, "candidates/pilot-v3.5-2026-12-12/report.json"),
        (GateReport, "judge-checks/gate-v4-2026-12-12/sonnet-run1.json"),
    ]
    for schema, filename in paths:
        raw = json.loads((ROOT / "data/synthetic" / filename).read_text())
        record = schema.model_validate(raw)
        assert record.started_at is record.finished_at is None
        assert record.model_dump(mode="json") == raw
    path = ROOT / "data/synthetic/candidates/pilot-v3.5-2026-12-12/attempts.jsonl"
    for line in path.read_text().splitlines():
        assert Attempt.model_validate_json(line).model_dump(mode="json") == json.loads(line)


def test_timestamp_validation_normalises_utc_and_preserves_pending_finish() -> None:
    record = TimedRecord(started_at=datetime.fromisoformat("2026-12-12T18:00:00+02:00"))
    assert json.loads(record.model_dump_json()) == {
        "started_at": "2026-12-12T16:00:00Z",
        "finished_at": None,
    }
    with pytest.raises(ValidationError, match="timezone-aware"):
        TimedRecord(started_at=datetime(2026, 12, 12))
    with pytest.raises(ValidationError, match="finish requires"):
        TimedRecord(finished_at=datetime.now(UTC))
    start = datetime.now(UTC)
    rollback = TimedRecord(started_at=start, finished_at=start - timedelta(seconds=1))
    assert rollback.finished_at == start - timedelta(seconds=1)


async def test_generation_timestamps_survive_cap_resume_and_reject_config_changes(
    tmp_path: Path,
    settings: Settings,
    skeleton_draft: Callable,
    judge_observation: Callable,
    clock: Callable[[], datetime],
) -> None:
    paid = settings.model_copy(
        update={"llm_provider": "anthropic", "llm_model": "claude-haiku-4-5"}
    )
    plan = scenarios(42)[:2]
    model = FakeStructuredChatModel(
        responses=[
            answer
            for s in plan
            for answer in (
                tool_answer(Draft, skeleton_draft(s).model_dump()),
                tool_answer(JudgeObservation, judge_observation(s).model_dump()),
            )
        ]
    )
    client = LLMClient(paid, chat_model=model)
    directory = tmp_path / "generation"
    before = clock()
    first = await generate.generate_run(
        directory, client, paid, seed=42, n=2, model_revision="fake", max_cost_usd=0.0001
    )
    assert first.candidates == 1 and first.stopped_reason == "max_cost"
    first_run = RunSpec.model_validate_json((directory / "run.json").read_text())
    assert_window(first_run, before, clock())
    assert first.started_at == first_run.started_at
    assert first.finished_at == first_run.finished_at
    second = await generate.generate_run(
        directory, client, paid, seed=42, n=2, model_revision="fake", resume=True
    )
    run = RunSpec.model_validate_json((directory / "run.json").read_text())
    assert second.candidates == 2 and second.stopped_reason is None
    assert run.started_at == first_run.started_at == second.started_at
    assert run.finished_at == second.finished_at
    assert_window(run, before, clock())
    assert run.finished_at is not None
    for attempt in read_jsonl(directory / "attempts.jsonl", Attempt):
        assert_window(attempt, before, run.finished_at)
    original = (directory / "run.json").read_bytes()
    with pytest.raises(ConvIntelError, match="configuration differs"):
        await generate.generate_run(
            directory, client, paid, seed=43, n=2, model_revision="fake", resume=True
        )
    assert (directory / "run.json").read_bytes() == original


async def test_interrupted_generation_has_no_false_finish(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def interrupted(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(generate, "run_attempt", interrupted)
    directory = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        await generate.generate_run(
            directory, LLMClient(settings), settings, seed=42, n=1, model_revision="fake"
        )
    raw = json.loads((directory / "run.json").read_text())
    assert raw["started_at"].endswith("Z") and raw["finished_at"] is None
    assert not (directory / "report.json").exists()


async def test_rejudge_timestamps_survive_resume(
    tmp_path: Path,
    settings: Settings,
    sample_factory: Callable,
    judge_observation: Callable,
    clock: Callable[[], datetime],
) -> None:
    plan = scenarios(42)[2:4]
    source = _source(tmp_path, [sample_factory(s) for s in plan])
    paid = settings.model_copy(
        update={"llm_provider": "anthropic", "llm_model": "claude-haiku-4-5"}
    )
    model = FakeStructuredChatModel(
        responses=[tool_answer(JudgeObservation, judge_observation(s).model_dump()) for s in plan]
    )
    client = LLMClient(paid, chat_model=model)
    output = tmp_path / "rejudge"
    before = clock()
    first = await rejudge.rejudge(source, output, client, max_cost_usd=0.0001)
    assert first.stopped_reason == "max_cost" and first.judged == 1
    second = await rejudge.rejudge(source, output, client, resume=True)
    run = rejudge.RejudgeRun.model_validate_json((output / "run.json").read_text())
    assert run.started_at == first.started_at == second.started_at
    assert run.finished_at == second.finished_at and second.judged == 2
    assert_window(run, before, clock())
    for record in read_jsonl(output / "rejudge.jsonl", rejudge.RejudgeRecord):
        assert_window(record, before, clock())
    original = (output / "run.json").read_bytes()
    with pytest.raises(ConvIntelError, match="same re-judge run"):
        await rejudge.rejudge(source, output, client, resume=True, judge_model_revision="changed")
    assert (output / "run.json").read_bytes() == original


async def test_gate_records_successful_and_failed_call_times(
    settings: Settings, clock: Callable[[], datetime]
) -> None:
    controls = load_controls(DEFAULT_CONTROLS)
    wrong = truthful(controls[0]).model_dump()
    wrong["intent"]["value"] = "invented_intent"
    model = FakeStructuredChatModel(
        responses=[
            tool_answer(JudgeObservation, wrong),
            tool_answer(JudgeObservation, wrong),
            *(tool_answer(JudgeObservation, truthful(c).model_dump()) for c in controls[1:]),
        ]
    )
    before = clock()
    report = await run_gate(LLMClient(settings, chat_model=model), DEFAULT_CONTROLS)
    assert not report.gate_passed and report.results[0].error == "LLMError"
    assert_window(report, before, clock())
    for result in report.results:
        assert_window(result, before, clock())


def test_offline_reports_and_audio_manifest_have_utc_bounds(
    tmp_path: Path,
    sample_factory: Callable,
    monkeypatch: pytest.MonkeyPatch,
    clock: Callable[[], datetime],
) -> None:
    before = clock()
    samples = [sample_factory(scenarios(42)[2])]
    source = _source(tmp_path, samples)
    write_jsonl(source / "conversations.jsonl", [samples[0].conversation])
    reports = [
        plan_report(scenarios(42)),
        predict_source(source, tmp_path / "prediction.json"),
        merge([source], tmp_path / "merge"),
    ]
    monkeypatch.setattr(audio, "PiperRenderer", lambda _: FakeRenderer())
    monkeypatch.setattr(audio, "version", lambda _: "fake")
    manifest = audio.render_dataset(source / "conversations.jsonl", tmp_path / "audio", tmp_path)
    reports.extend([manifest, *manifest.files])
    for report in reports:
        assert_window(report, before, clock())
    reference = tmp_path / "reference.csv"
    reference.write_text("text\nAn unrelated synthetic reference sentence\n")
    for kind in ("description", "conversation"):
        output = tmp_path / f"audit-{kind}.json"
        args = (
            ["--descriptions-against", str(reference)]
            if kind == "description"
            else [
                "--conversations",
                str(source / "conversations.jsonl"),
                "--banking77-test-csv",
                str(reference),
            ]
        )
        monkeypatch.setattr("sys.argv", ["audit", *args, "--output", str(output)])
        assert audit.main() == 0
        schema = audit.DescriptionAudit if kind == "description" else audit.Audit
        assert_window(schema.model_validate_json(output.read_text()), before, clock())
