from pathlib import Path

import pytest

from convintel.contracts import Conversation
from scripts.synth.audio import AudioManifest
from scripts.synth.judge import reviewable
from scripts.synth.pii import values_for
from scripts.synth.scenarios import reroll, scenarios
from scripts.synth.schema import Attempt, LegacyAnnotation, Report, RunSpec, ScenarioV3
from scripts.synth.storage import file_hash, load_samples, read_jsonl
from scripts.synth.validation import ensure_unique, validate_sample

ROOT = Path(__file__).resolve().parents[2]


def test_committed_candidates_and_audio_manifest_are_consistent() -> None:
    directory = ROOT / "data/synthetic/candidates/pilot-v1.1"
    samples = load_samples(directory)
    assert len(samples) == 10
    assert all(sample.labels.status == "candidate" for sample in samples)
    assert read_jsonl(directory / "conversations.jsonl", Conversation) == [
        sample.conversation for sample in samples
    ]
    assert read_jsonl(directory / "labels.jsonl", LegacyAnnotation) == [
        sample.labels for sample in samples
    ]
    for index, sample in enumerate(samples):
        validate_sample(sample)
        assert sample.labels.pii_values == values_for(sample.labels.scenario)
        ensure_unique(sample, samples[:index])
    manifest = AudioManifest.model_validate_json((directory / "audio-manifest.json").read_text())
    assert manifest.source_sha256 == file_hash(directory / "conversations.jsonl")
    assert manifest.channels == ("customer", "agent")
    assert (manifest.sample_rate, manifest.sample_width) == (16000, 2)
    assert manifest.customer_voice.model_id != manifest.agent_voice.model_id
    assert {row.conversation_id for row in manifest.files} == {
        sample.conversation.id for sample in samples if sample.conversation.channel == "voice"
    }
    for row in manifest.files:
        assert row.duration_s == row.frames / manifest.sample_rate
        assert len(row.sha256) == 64


def test_failed_v2_pilot_is_preserved_without_inventing_candidates() -> None:
    directory = ROOT / "data/synthetic/candidates/pilot-v2"
    run = RunSpec.model_validate_json((directory / "run.json").read_text())
    report = Report.model_validate_json((directory / "report.json").read_text())
    attempts = read_jsonl(directory / "attempts.jsonl", Attempt)
    assert run.generator_version == "2.0.0" and run.sample_timeout_s == 120
    assert report.target == 10 and report.candidates == report.human_approved == 0
    assert len(attempts) == report.attempts == report.rejects == 30
    assert report.rejection_categories == {"validator": 28, "judge": 2}
    assert all(not attempt.accepted for attempt in attempts)
    assert sum(attempt.judge is not None for attempt in attempts) == 2
    assert all(elapsed < 120 for elapsed in report.sample_elapsed_s.values())
    assert report.timed_out_ids == [] and report.missing_indices == list(range(10))
    assert load_samples(directory) == []
    assert read_jsonl(directory / "conversations.jsonl", Conversation) == []
    assert (directory / "labels.jsonl").read_text() == ""


@pytest.mark.parametrize(
    ("name", "generator", "admitted"),
    [("pilot-v3-haiku", "anthropic:claude-haiku-4-5", 8), ("pilot-v3-qwen", "ollama:qwen3:8b", 4)],
)
def test_v3_pilots_share_one_judge_and_publish_only_judge_passed_candidates(
    name: str, generator: str, admitted: int
) -> None:
    directory = ROOT / "data/synthetic/candidates" / name
    run = RunSpec.model_validate_json((directory / "run.json").read_text())
    report = Report.model_validate_json((directory / "report.json").read_text())
    samples = load_samples(directory)
    assert run.generator_version == "3.0.0" and run.seed == 42
    assert (report.model_id, report.judge_model_id) == (generator, "anthropic:claude-haiku-4-5")
    assert report.candidates == len(samples) == admitted and report.human_approved == 0
    assert read_jsonl(directory / "conversations.jsonl", Conversation) == [
        sample.conversation for sample in samples
    ]
    for index, sample in enumerate(samples):
        assert reviewable(sample)
        validate_sample(sample)
        ensure_unique(sample, samples[:index])
    attempts = read_jsonl(directory / "attempts.jsonl", Attempt)
    assert len(attempts) == report.attempts
    assert not {"pii_placement", "placeholder_inventory"} & set(report.rejection_reasons)


def test_v3_1_pilot_reports_unfilled_info_slots_without_relabeling() -> None:
    directory = ROOT / "data/synthetic/candidates/pilot-v3.1-haiku"
    run = RunSpec.model_validate_json((directory / "run.json").read_text())
    report = Report.model_validate_json((directory / "report.json").read_text())
    samples = load_samples(directory)
    plan = scenarios(42, plan=3, taxonomy=1)
    assert run.generator_version == "3.1.0" and run.max_rerolls == 2
    assert report.candidates == len(samples) == 7 and report.human_approved == 0
    assert report.unfilled_indices == [5, 7, 8] and report.stopped_reason is None
    assert report.rejections_by_stratum["intent_kind"]["info"].exhausted == 3
    for index, sample in enumerate(samples):
        assert sample.labels.scenario == plan[sample.labels.scenario.index]
        assert reviewable(sample)
        validate_sample(sample)
        ensure_unique(sample, samples[:index])


def test_v3_2_pilot_passed_the_full_run_gate() -> None:
    directory = ROOT / "data/synthetic/candidates/pilot-v3.2-haiku"
    run = RunSpec.model_validate_json((directory / "run.json").read_text())
    report = Report.model_validate_json((directory / "report.json").read_text())
    samples = load_samples(directory)
    plan = scenarios(42, taxonomy=1)
    assert run.generator_version == "3.2.0" and report.human_approved == 0
    assert report.candidates == len(samples) == 10
    assert report.unfilled_indices == [] and report.systematic_failures == {}
    assert all(
        stats.reject_rate < 1
        for values in report.rejections_by_stratum.values()
        for stats in values.values()
    )
    for index, sample in enumerate(samples):
        assert sample.labels.scenario == plan[sample.labels.scenario.index]
        assert reviewable(sample)
        validate_sample(sample)
        ensure_unique(sample, samples[:index])


def test_v3_2_full_run_publishes_only_judge_passed_plan_v4_candidates() -> None:
    directory = ROOT / "data/synthetic/candidates/full-v3.2-haiku"
    run = RunSpec.model_validate_json((directory / "run.json").read_text())
    report = Report.model_validate_json((directory / "report.json").read_text())
    samples = load_samples(directory)
    plan = scenarios(42, taxonomy=1)
    assert run.generator_version == "3.2.0" and report.target == 150
    assert report.candidates == len(samples) == 132 and report.human_approved == 0
    assert report.stopped_reason is None and report.cost_usd is not None
    assert report.cost_usd <= 5
    assert len(report.unfilled_indices) == 18 and len(report.systematic_failures) == 15
    assert read_jsonl(directory / "conversations.jsonl", Conversation) == [
        sample.conversation for sample in samples
    ]
    for index, sample in enumerate(samples):
        scenario = sample.labels.scenario
        assert isinstance(scenario, ScenarioV3)
        assert scenario == reroll(plan[scenario.index], scenario.reroll)
        assert reviewable(sample)
        validate_sample(sample)
        ensure_unique(sample, samples[:index])


def test_v3_5_gate_reports_match_frozen_controls_and_prompt() -> None:
    from convintel.llm import load_prompt
    from scripts.synth.judge_check import GateReport, check_control, load_controls
    from scripts.synth.storage import digest

    controls_path = ROOT / "tests/synth/judge_controls_v4.jsonl"
    controls = load_controls(controls_path)
    directory = ROOT / "data/synthetic/judge-checks/gate-v4-2026-12-12"
    for number in (1, 2):
        report = GateReport.model_validate_json(
            (directory / f"sonnet-run{number}.json").read_text()
        )
        assert report.controls_sha256 == file_hash(controls_path)
        assert report.prompt_sha256 == digest(load_prompt("synthetic_judge", 5))
        assert report.gate_passed and report.passed_controls == "30/30"
        assert report.judge_temperature is None
        for control, result in zip(controls, report.results, strict=True):
            assert control.id == result.id and result.observation is not None
            assert check_control(control, result.observation).ok


def test_v3_5_merge_preserves_sources_labels_gaps_and_daily_budget() -> None:
    from collections import Counter

    from scripts.synth.judge_check import GateReport
    from scripts.synth.merge import MergeReport
    from scripts.synth.schema import Annotation

    root = ROOT / "data/synthetic/candidates"
    sources = (
        "full-v3.2-haiku-rejudge-j4-sonnet",
        "pilot-v3.5-2026-12-12",
        "regeneration-v3.5-2026-12-12",
    )
    original = {
        sample.conversation.id: sample for name in sources for sample in load_samples(root / name)
    }
    assert len(original) == sum(len(load_samples(root / name)) for name in sources)
    directory = root / "merged-v3.5-2026-12-12"
    merged = load_samples(directory)
    report = MergeReport.model_validate_json((directory / "report.json").read_text())
    assert len(merged) == report.size == 139
    assert {s.conversation.id: s for s in merged} == original
    assert report.unfilled_indices == [1, 9, 12, 13, 21, 59, 62, 81, 98, 114, 135]
    assert report.intents_missing == ["card_not_working"]
    assert report.intent_counts == dict(Counter(s.labels.scenario.intent for s in merged))
    assert read_jsonl(directory / "conversations.jsonl", Conversation) == [
        s.conversation for s in merged
    ]
    assert read_jsonl(directory / "labels.jsonl", Annotation) == [s.labels for s in merged]
    for index, sample in enumerate(merged):
        assert reviewable(sample)
        validate_sample(sample)
        ensure_unique(sample, merged[:index])
    plan = scenarios(42, taxonomy=3)
    selected: set[int] = set()
    spent = 0.0
    for name in sources[1:]:
        run = RunSpec.model_validate_json((root / name / "run.json").read_text())
        assert run.indices is not None and not selected.intersection(run.indices)
        selected.update(run.indices)
        result = Report.model_validate_json((root / name / "report.json").read_text())
        attempts = read_jsonl(root / name / "attempts.jsonl", Attempt)
        assert {a.id for a in attempts} == {plan[i].id for i in run.indices}
        assert result.stopped_reason is None and result.human_approved == 0
        assert all(a.cost_usd is not None for a in attempts)
        assert result.cost_usd == pytest.approx(sum(a.cost_usd or 0 for a in attempts))
        spent += result.cost_usd or 0
        for sample in load_samples(root / name):
            scenario = sample.labels.scenario
            assert isinstance(scenario, ScenarioV3)
            assert scenario == reroll(plan[scenario.index], scenario.reroll)
    retained = {s.labels.scenario.index for s in load_samples(root / sources[0])}
    assert len(selected) == 65 and selected == set(range(150)) - retained
    for number in (1, 2):
        gate = GateReport.model_validate_json(
            (
                ROOT / f"data/synthetic/judge-checks/gate-v4-2026-12-12/sonnet-run{number}.json"
            ).read_text()
        )
        assert gate.cost_usd is not None
        spent += gate.cost_usd
    assert spent == pytest.approx(3.715838) and spent <= 4.5
