"""A rejected resume is a refusal, not a write: the run directory must stay byte-identical."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from convintel.config import Settings
from convintel.errors import ConvIntelError
from convintel.llm import LLMClient
from convintel.llm.testing import FakeStructuredChatModel, tool_answer
from scripts.synth.generate import generate_run
from scripts.synth.rejudge import rejudge
from scripts.synth.scenarios import scenarios
from scripts.synth.schema import Draft, JudgeObservation, RunSpec, Sample
from scripts.synth.storage import load_samples, write_jsonl
from tests.synth.test_guide import _source


def snapshot(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def undate(path: Path) -> None:
    """Turn a run record into a legacy one, which a resume would stamp with a start time."""
    raw = json.loads(path.read_text())
    del raw["started_at"], raw["finished_at"]
    path.write_text(json.dumps(raw, indent=2) + "\n")


def corrupt(name: str) -> Callable[[Path], None]:
    def damage(directory: Path) -> None:
        with (directory / name).open("a") as stream:
            stream.write("{}\n")

    return damage


def edit_candidate(directory: Path) -> None:
    sample = load_samples(directory)[0]
    first, *rest = sample.conversation.turns
    turns = (first.model_copy(update={"text": first.text + " Edited."}), *rest)
    edited = sample.conversation.model_copy(update={"turns": turns})
    write_jsonl(
        directory / "candidates.jsonl",
        [Sample.model_construct(conversation=edited, labels=sample.labels)],
    )


def drop_candidates(directory: Path) -> None:
    (directory / "candidates.jsonl").unlink()


def untouched(directory: Path) -> None:
    pass


@pytest.mark.parametrize("legacy", [False, True], ids=["dated", "undated"])
@pytest.mark.parametrize(
    ("damage", "options", "message"),
    [
        pytest.param(untouched, {"n": 1}, "Cannot shrink", id="shrink"),
        pytest.param(untouched, {"regenerate": {1}}, "human-rejected", id="regenerate"),
        pytest.param(corrupt("review.jsonl"), {}, "Invalid JSONL", id="review-ledger"),
        pytest.param(drop_candidates, {"n": 1}, "--indices must be", id="indices"),
        pytest.param(untouched, {"seed": 43}, "configuration differs", id="configuration"),
        pytest.param(untouched, {"resume": False}, "Output exists", id="no-resume"),
        pytest.param(untouched, {"max_attempts": 0}, "positive attempts", id="limits"),
        pytest.param(untouched, {"max_cost_usd": 0}, "must be positive", id="cost-cap"),
        pytest.param(corrupt("attempts.jsonl"), {}, "Invalid JSONL", id="attempt-ledger"),
        pytest.param(corrupt("candidates.jsonl"), {}, "Invalid JSONL", id="candidate-ledger"),
        pytest.param(edit_candidate, {}, "judge-passed, unchanged", id="edited-candidate"),
    ],
)
async def test_rejected_generation_resume_changes_nothing(
    tmp_path: Path,
    settings: Settings,
    skeleton_draft: Callable,
    judge_observation: Callable,
    damage: Callable[[Path], None],
    options: dict[str, Any],
    message: str,
    legacy: bool,
) -> None:
    scenario = scenarios(42)[1]
    model = FakeStructuredChatModel(
        responses=[
            tool_answer(Draft, skeleton_draft(scenario).model_dump()),
            tool_answer(JudgeObservation, judge_observation(scenario).model_dump()),
        ]
    )
    client = LLMClient(settings, chat_model=model)
    directory = tmp_path / "run"
    arguments: dict[str, Any] = {"seed": 42, "n": 2, "model_revision": "fake", "indices": [1]}
    await generate_run(directory, client, settings, **arguments)
    damage(directory)
    if legacy:
        undate(directory / "run.json")
    before = snapshot(directory)

    with pytest.raises(ConvIntelError, match=message):
        await generate_run(directory, client, settings, **{**arguments, "resume": True, **options})

    assert snapshot(directory) == before
    assert len(model.calls) == 2


async def test_rejected_new_generation_creates_no_directory(
    tmp_path: Path, settings: Settings
) -> None:
    client = LLMClient(settings, chat_model=FakeStructuredChatModel(responses=[]))
    directory = tmp_path / "run"
    with pytest.raises(ConvIntelError, match="--indices must be"):
        await generate_run(
            directory, client, settings, seed=42, n=1, model_revision="fake", indices=[1]
        )
    assert not directory.exists()


def legacy_plan_source(source: Path) -> None:
    """Swap the pending candidate for one that predates plan v3 and cannot be re-judged."""
    old = Path(__file__).resolve().parents[2] / "data/synthetic/candidates/pilot-v1.1"
    lines = (source / "candidates.jsonl").read_text().splitlines()
    legacy = (old / "candidates.jsonl").read_text().splitlines()[0]
    (source / "candidates.jsonl").write_text("\n".join([lines[0], legacy]) + "\n")


@pytest.mark.parametrize(
    ("damage_source", "damage_output", "options", "message"),
    [
        pytest.param(
            untouched, untouched, {"judge_model_revision": "x"}, "same re-judge", id="configuration"
        ),
        pytest.param(untouched, untouched, {"resume": False}, "Output exists", id="no-resume"),
        pytest.param(
            corrupt("candidates.jsonl"), untouched, {}, "Invalid JSONL", id="source-candidates"
        ),
        pytest.param(legacy_plan_source, untouched, {}, "Only plan v3", id="legacy-plan"),
        pytest.param(untouched, corrupt("rejudge.jsonl"), {}, "Invalid JSONL", id="rejudge-ledger"),
        pytest.param(untouched, corrupt("candidates.jsonl"), {}, "Invalid JSONL", id="kept-ledger"),
    ],
)
async def test_rejected_rejudge_resume_changes_nothing(
    tmp_path: Path,
    settings: Settings,
    sample_factory: Callable,
    judge_observation: Callable,
    damage_source: Callable[[Path], None],
    damage_output: Callable[[Path], None],
    options: dict[str, Any],
    message: str,
) -> None:
    plan = scenarios(42)[2:4]
    source = _source(tmp_path, [sample_factory(s) for s in plan])
    paid = settings.model_copy(
        update={"llm_provider": "anthropic", "llm_model": "claude-haiku-4-5"}
    )
    model = FakeStructuredChatModel(
        responses=[tool_answer(JudgeObservation, judge_observation(plan[0]).model_dump())]
    )
    client = LLMClient(paid, chat_model=model)
    output = tmp_path / "rejudge"
    first = await rejudge(source, output, client, max_cost_usd=0.0001)
    assert first.stopped_reason == "max_cost"
    damage_source(source)
    damage_output(output)
    before = snapshot(output)

    with pytest.raises(ConvIntelError, match=message):
        await rejudge(source, output, client, **{"resume": True, **options})

    assert snapshot(output) == before
    assert len(model.calls) == 1


async def test_accepted_resume_still_reopens_the_run(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The write moved, it did not disappear: an interrupted resume must look unfinished."""

    async def interrupted(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr("scripts.synth.generate.run_attempt", interrupted)
    client = LLMClient(settings, chat_model=FakeStructuredChatModel(responses=[]))
    directory = tmp_path / "run"
    arguments: dict[str, Any] = {"seed": 42, "n": 1, "model_revision": "fake"}
    with pytest.raises(RuntimeError):
        await generate_run(directory, client, settings, **arguments)
    path = directory / "run.json"
    recorded = RunSpec.model_validate_json(path.read_text())
    path.write_text(recorded.completed().model_dump_json(indent=2) + "\n")
    with pytest.raises(RuntimeError):
        await generate_run(directory, client, settings, **arguments, resume=True)
    reopened = RunSpec.model_validate_json(path.read_text())
    assert reopened.started_at == recorded.started_at and reopened.finished_at is None
