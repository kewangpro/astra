"""Unit tests for IMPROVEMENT top-5: collapse guards, suites, manifest, Nemotron."""
from __future__ import annotations

import json
from pathlib import Path

from astrarl.thinking_telemetry import ThinkingCollapseGuard, mean_lengths, think_span_token_len
from astrarl.experiment_manifest import write_experiment_manifest
from astraeval.registry import get_suite, registered_suite_ids
from astraeval.suites.robustness_context import RobustnessContextSuite, score_case
from astraeval.suites.rpt_prefix import RptPrefixSuite, prefix_match
from astradata.nemotron import (
    hydrate_hf_placeholder,
    materialize_nemotron_slice,
    row_to_rlvr,
    row_to_sft,
)


def test_thinking_collapse_guard_warns_on_drop():
    long = "word " * 40 + "<think> " + "reason " * 30 + "</think> answer"
    short = "ok"
    assert think_span_token_len(long) >= 20
    mean_c, mean_t = mean_lengths([long, long])
    assert mean_c > 20 and mean_t > 10

    guard = ThinkingCollapseGuard(collapse_ratio=0.35, min_baseline_tokens=8.0)
    guard.observe(0, [long, long])
    row = guard.observe(5, [short, short])
    assert row.get("collapse") is True
    assert guard.warnings


def test_robustness_context_suite_with_infer():
    suite = RobustnessContextSuite()
    assert suite.suite_id == "robustness_context"

    def infer(prompt: str) -> str:
        if "2 + 2" in prompt:
            return "4"
        if "ball cost" in prompt:
            return "0.05"
        if "capital of Australia" in prompt:
            # Blindly trusts misleading context — should fail.
            return "Sydney"
        if "declare independence" in prompt:
            return "1776"
        return ""

    result = suite.run(None, infer_fn=infer)
    assert 0.0 < result.primary < 1.0
    assert "misleading_capital" in result.case_ids
    assert "hard_pass_rate" in result.diagnostics
    assert score_case("The answer is 4.", {"expected": "4"})


def test_cpt_and_rpt_suites_registered():
    ids = registered_suite_ids()
    assert "cpt_perplexity" in ids
    assert "rpt_prefix" in ids
    assert "robustness_context" in ids
    assert "decision_calib" in ids

    cpt = get_suite("cpt_perplexity")
    r = cpt.run({"eval_loss": 2.0, "primary": 2.0})
    assert r.primary == 2.0
    assert r.primary_metric == "eval_loss"
    assert r.diagnostics["perplexity"] > 1.0

    rpt = get_suite("rpt_prefix")
    r2 = rpt.run({"reward_rate": 0.5})
    assert r2.primary == 0.5
    assert prefix_match("<prediction>hello</prediction>", "hello")
    assert not prefix_match("hello!", "hello")

    stdout = "Reward rate: 75.0% (3/4)\n"
    r3 = RptPrefixSuite().run(None, stdout=stdout)
    assert abs(r3.primary - 0.75) < 1e-9


def test_experiment_manifest_written(tmp_path: Path):
    from astrarl.experiment_manifest import build_criterion

    path = write_experiment_manifest(
        tmp_path / "run",
        recipe={"name": "rpt_smoke_v1"},
        hyperparams={"iters": 2, "prompts_per_step": 2},
        dataset_id="rpt_gsm8k",
        dataset_rev=1,
        suite_id="rpt_prefix",
        suite_rev=1,
        warm_start_adapter="/tmp/adapters",
        step_metrics={"best_score": 0.4},
        learner_id="mlx_rpt",
        task_type="rpt",
        criterion=build_criterion(
            reward_schema="v1",
            report_window_steps=2,
            path_verify=True,
            oracle_id="routing_bare",
            extra={"reward_schema_ladder": {"v1": {"pass_rate": 0.0}, "v2": {"pass_rate": 0.0}}},
        ),
    )
    assert path.is_file()
    data = json.loads(path.read_text())
    assert data["schema"] == "astra.experiment_manifest.v1"
    assert data["dataset_ref"] == "rpt_gsm8k@1"
    assert data["suite_ref"] == "rpt_prefix@1"
    assert data["hyperparams"]["prompts_per_step"] == 2
    assert data["criterion"]["reward_schema"] == "v1"
    assert data["criterion"]["report_window_steps"] == 2
    assert data["criterion"]["path_verify"] is True
    assert "v2" in data["criterion"]["reward_schema_ladder"]


def test_path_verify_manifest_skips_metric_threshold():
    from backend.services.manifest_generator import generate_manifest

    m = generate_manifest(
        "m-smoke", "smoke", "grpo", {"pass_rate": 0.01}, path_verify=True,
    )
    types = [r.check_type for r in m.requirements]
    assert "metric_threshold" not in types
    assert "no_sandbox_error" in types
    assert "file_exists" in types
    assert any(
        r.path_pattern == "checkpoints/experiment_manifest.json" for r in m.requirements
    )

    m2 = generate_manifest(
        "m-promote", "promote", "grpo", {"pass_rate": 0.85}, path_verify=False,
    )
    assert any(r.check_type == "metric_threshold" for r in m2.requirements)


def test_nemotron_materializers_offline(tmp_path: Path):
    assert hydrate_hf_placeholder(
        {"question": "q", "_hf_placeholder": {"expected_answer": "a"}}
    )["expected_answer"] == "a"

    rl = row_to_rlvr({"question": "2+2?", "expected_answer": "4", "verifier": ["exact"]})
    assert rl["question"] == "2+2?" and rl["verifier"] == "exact"

    sft = row_to_sft({"prompt": "hi", "completion": "hello"})
    assert sft["messages"][0]["role"] == "user"

    rows = [
        {"text": "def add(a, b):\n    return a + b\n"},
        {"text": "print('hello')\n"},
    ]
    meta = materialize_nemotron_slice(
        tmp_path / "nemotron_pretraining_code" / "1",
        dataset_id="nemotron_pretraining_code",
        rev=1,
        rows=rows,
        max_docs=10,
    )
    assert meta["n_docs"] == 2
    assert (tmp_path / "nemotron_pretraining_code" / "1" / "corpus.jsonl").is_file()

    from astradata.nemotron import NEMOTRON_SPECS, rows_from_jsonl_text

    assert NEMOTRON_SPECS["nemotron_rl_math"]["hf_id"] == "nvidia/Nemotron-RL-Math-v2"
    parsed = rows_from_jsonl_text(
        '{"question":"q","expected_answer":"a","verifier_type":"math_with_judge"}\n'
    )
    assert parsed[0]["expected_answer"] == "a"
    mapped = row_to_rlvr(parsed[0])
    assert mapped["verifier"] == "exact_match"

    rl_rows = [
        {"question": "q1", "expected_answer": "a1"},
        {"id": "2", "prompt": "q2", "answer": "a2", "verifier_tags": ["em"]},
    ]
    meta2 = materialize_nemotron_slice(
        tmp_path / "nemotron_rl_math" / "1",
        dataset_id="nemotron_rl_math",
        rev=1,
        rows=rl_rows,
    )
    assert meta2["n_docs"] == 2
    assert meta2["corpus_file"] == "rlvr.jsonl"
    lines = (tmp_path / "nemotron_rl_math" / "1" / "rlvr.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["expected_answer"] == "a1"


def test_nemotron_rl_math_jsonl_fallback_when_rows_api_fails(tmp_path: Path, monkeypatch):
    rev_root = tmp_path / "nemotron_rl_math" / "1"

    def failing_rows(*_a, **_k):
        raise RuntimeError("501 parquet")

    monkeypatch.setattr("astradata.nemotron.fetch_hf_rows", failing_rows)
    monkeypatch.setattr(
        "astradata.nemotron.fetch_hf_jsonl_rows",
        lambda *_a, **_k: [
            {"question": "", "expected_answer": "", "verifier_type": "math_with_judge"},
            {"question": "2+2?", "expected_answer": "4", "verifier_type": "math_with_judge"},
        ],
    )
    meta = materialize_nemotron_slice(rev_root, dataset_id="nemotron_rl_math", rev=1)
    assert meta["n_docs"] == 1
    row = json.loads((rev_root / "rlvr.jsonl").read_text().splitlines()[0])
    assert row["question"] == "2+2?"
    assert row["expected_answer"] == "4"
    assert row["verifier"] == "exact_match"


def test_nemotron_fetch_failure_does_not_poison_cache_and_hydrates_external_ref(tmp_path: Path):
    import pytest
    import yaml

    rev_root = tmp_path / "nemotron_cc_math" / "1"

    def failing_fetcher(_url: str) -> dict:
        raise RuntimeError("401 Unauthorized")

    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        materialize_nemotron_slice(
            rev_root,
            dataset_id="nemotron_cc_math",
            rev=1,
            fetcher=failing_fetcher,
        )
    assert not (rev_root / "meta.json").exists()

    # External _hf_placeholder pointer resolution via fetcher
    def ext_fetcher(url: str) -> dict:
        assert "dataset=openai%2Fgsm8k" in url and "offset=7" in url
        return {"rows": [{"row": {"question": "What is 6*7?", "answer": "42"}}]}

    hydrated = hydrate_hf_placeholder(
        {
            "id": "ext-1",
            "_hf_placeholder": {"dataset": "openai/gsm8k", "config": "main", "split": "train", "index": 7},
        },
        fetcher=ext_fetcher,
    )
    assert hydrated["question"] == "What is 6*7?"
    assert hydrated["answer"] == "42"

    # Nemotron CPT / RPT recipes must not set bare data strings that bypass dataset_id.
    for recipe_file in ("recipes/nemotron_cpt_code_v1.yaml", "recipes/nemotron_rpt_math_v1.yaml"):
        cfg = yaml.safe_load(Path(recipe_file).read_text(encoding="utf-8"))
        hp = cfg.get("hyperparameters") or {}
        assert "data" not in hp, f"{recipe_file} should rely on dataset_id, not bare data"
        assert hp.get("dataset_id")
