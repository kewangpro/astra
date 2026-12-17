"""Platform RLVR verifier and empty-use-case generic GRPO path."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from astrarl.rlvr_hooks import (
    RlvrRewardPlugin,
    load_cases,
    make_hooks,
    maybe_eval,
    parse_args,
    score_completions,
)
from astra_plugin import validate_hooks


def _write_rlvr(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_equivalence_match_accepts_completion_and_last_line():
    plugin = RlvrRewardPlugin()
    case = {"expected_answer": "4", "verifier": "exact_match"}
    assert plugin.score("4", case) == 1.0
    assert plugin.score("work\n4\n", case) == 1.0
    assert plugin.score("5", case) == 0.0


@pytest.mark.parametrize("tag", ["exact_match", "exact", "em", "EXACT"])
def test_equivalence_tags_score(tag: str):
    plugin = RlvrRewardPlugin()
    case = {"expected_answer": "yes", "verifier": tag}
    assert plugin.score("yes", case) == 1.0


def test_unknown_verifier_fails_closed():
    plugin = RlvrRewardPlugin()
    with pytest.raises(ValueError, match="unsupported RLVR verifier"):
        plugin.score("4", {"expected_answer": "4", "verifier": "llm_judge"})


def test_load_cases_reads_rlvr_jsonl(tmp_path: Path):
    path = _write_rlvr(
        tmp_path / "rlvr.jsonl",
        [
            {
                "id": "1",
                "question": "2+2?",
                "prompt": "2+2?",
                "expected_answer": "4",
                "verifier": "exact",
            }
        ],
    )
    rows = load_cases(SimpleNamespace(dataset_path=str(path)))
    assert len(rows) == 1
    assert rows[0]["expected_answer"] == "4"


def test_load_cases_missing_file_fails_closed(tmp_path: Path):
    with pytest.raises(SystemExit, match="dataset not found"):
        load_cases(SimpleNamespace(dataset_path=str(tmp_path / "missing.jsonl")))


def test_load_cases_unknown_tag_fails_before_train(tmp_path: Path):
    path = _write_rlvr(
        tmp_path / "rlvr.jsonl",
        [{"question": "q", "prompt": "q", "expected_answer": "a", "verifier": "llm_judge"}],
    )
    with pytest.raises(ValueError, match="unsupported RLVR verifier"):
        load_cases(SimpleNamespace(dataset_path=str(path)))


def test_generic_train_validates_cases_before_model_load(tmp_path: Path):
    from astrarl.rlvr_hooks import make_hooks
    from astrarl.train_grpo_generic import run_grpo_generic_train

    path = _write_rlvr(
        tmp_path / "rlvr.jsonl",
        [{"question": "q", "prompt": "q", "expected_answer": "a", "verifier": "llm_judge"}],
    )
    hooks = make_hooks()

    def _boom(_model):
        raise AssertionError("model load must not run before case validation")

    hooks.mlx_load = _boom
    with pytest.raises(ValueError, match="unsupported RLVR verifier"):
        run_grpo_generic_train(
            SimpleNamespace(dataset_path=str(path), model="unused"),
            hooks,
        )

    missing = make_hooks()
    missing.mlx_load = _boom
    with pytest.raises(SystemExit, match="dataset not found"):
        run_grpo_generic_train(
            SimpleNamespace(dataset_path=str(tmp_path / "missing.jsonl"), model="unused"),
            missing,
        )


def test_platform_hooks_satisfy_generic_contract():
    validate_hooks("grpo_generic", make_hooks())


def test_parser_accepts_dataset_path():
    args = parse_args(["--dataset-path", "data/rlvr.jsonl", "--iters", "2", "--no-warmstart"])
    assert args.dataset_path == "data/rlvr.jsonl"
    assert args.iters == 2
    assert args.no_warmstart is True


def test_maybe_eval_mean_reward_matches_same_scorer(tmp_path: Path, capsys):
    path = _write_rlvr(
        tmp_path / "rlvr.jsonl",
        [
            {"question": "2+2?", "prompt": "2+2?", "expected_answer": "4", "verifier": "em"},
            {"question": "3+3?", "prompt": "3+3?", "expected_answer": "6", "verifier": "exact_match"},
        ],
    )
    answers = {"2+2?": "4", "3+3?": "nope"}

    def _gen(_model, _tok, prompt, _max_tokens):
        return answers[prompt]

    metrics = maybe_eval(
        None,
        None,
        SimpleNamespace(dataset_path=str(path), eval_max_cases=256, eval_max_tokens=16),
        step=2,
        generate_fn=_gen,
    )
    plugin = RlvrRewardPlugin()
    cases = load_cases(SimpleNamespace(dataset_path=str(path)))
    expected = score_completions(plugin, cases, ["4", "nope"])
    assert metrics["mean_reward"] == pytest.approx(expected["mean_reward"])
    assert metrics["mean_reward"] == pytest.approx(0.5)
    out = capsys.readouterr().out
    assert "Pass rate:" in out
    assert "rlvr mean_reward=0.500" in out


def test_cli_empty_use_case_uses_platform_parser(monkeypatch):
    import astrarl.cli as cli

    captured: dict = {}

    def _boom(_uc):
        raise AssertionError("load_use_case must not run for empty grpo_generic")

    monkeypatch.delenv("ASTRA_USE_CASE", raising=False)
    monkeypatch.setattr(cli, "load_use_case", _boom)
    monkeypatch.setattr(
        "astrarl.train_grpo_generic.run_grpo_generic_train",
        lambda args, hooks: captured.update(dataset_path=args.dataset_path, use_case=args.use_case),
    )
    cli.main(["grpo_generic", "--dataset-path", "data/rlvr.jsonl", "--iters", "1"])
    assert captured["dataset_path"] == "data/rlvr.jsonl"
    assert captured["use_case"] == ""


def test_cli_bound_use_case_still_loads_product_plugin(monkeypatch):
    import argparse
    import astrarl.cli as cli

    captured: dict = {}

    class _Plugin:
        def parse_args(self, command: str, rest: list[str]) -> argparse.Namespace:
            p = argparse.ArgumentParser()
            p.add_argument("--dataset-path", default="")
            return p.parse_args(rest)

        def make_hooks(self, command: str):
            captured["command"] = command
            return make_hooks()

    monkeypatch.setattr(cli, "load_use_case", lambda _uc: _Plugin())
    monkeypatch.setattr(
        "astrarl.train_grpo_generic.run_grpo_generic_train",
        lambda args, hooks: captured.update(dataset_path=args.dataset_path, use_case=args.use_case),
    )
    cli.main([
        "grpo_generic",
        "--use-case", "ensemble",
        "--dataset-path", "data/query_understanding",
    ])
    assert captured["command"] == "grpo_generic"
    assert captured["use_case"] == "ensemble"
    assert captured["dataset_path"] == "data/query_understanding"


def test_nemotron_rlvr_recipe_has_no_use_case_and_eval_cadence():
    recipe = yaml.safe_load(
        Path("recipes/nemotron_rlvr_grpo_v1.yaml").read_text(encoding="utf-8")
    )
    assert "use_case" not in recipe
    assert "use_case" not in recipe["hyperparameters"]
    assert recipe["target_metric"]["mean_reward"] == 0.01
    assert recipe["hyperparameters"]["steps_per_eval"] == 2
    assert recipe["hyperparameters"]["dataset_path"].endswith("rlvr.jsonl")
    assert "eval_suite" not in recipe


@pytest.mark.asyncio
async def test_prepare_nemotron_rlvr_keeps_dataset_and_omits_use_case(monkeypatch):
    from backend.schemas.mission import MissionCreate
    from backend.services import mission_service as ms

    recipe = yaml.safe_load(
        Path("recipes/nemotron_rlvr_grpo_v1.yaml").read_text(encoding="utf-8")
    )

    async def _fake_resolve(name, db):
        return recipe, "NLP", "grpo"

    monkeypatch.setattr(ms, "resolve_recipe", _fake_resolve)
    payload = MissionCreate(recipe="nemotron_rlvr_grpo_v1", auto_start=False)
    out = await ms.prepare_mission_params(payload, AsyncMock())
    plan = out["current_plan"]
    assert plan["learner_id"] == "mlx_grpo_generic"
    assert plan["gym_id"] == "generic_jsonl"
    assert plan["hyperparameters"]["dataset_path"] == recipe["hyperparameters"]["dataset_path"]
    assert "use_case" not in plan["hyperparameters"]
    assert out["target_metric"]["mean_reward"] == 0.01
