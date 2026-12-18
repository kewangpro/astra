"""S2: SFT/CPT cannot complete on eval_loss alone."""
from __future__ import annotations

from pathlib import Path

import yaml

from backend.loop.state_machine import LoopStateMachine, capability_survived
from backend.services.manifest_generator import generate_manifest


def test_capability_missing_or_regressed_does_not_survive():
    assert capability_survived(None, 0.5) is False
    assert capability_survived(0.6, None) is False
    assert capability_survived(0.4, 0.5) is False
    assert capability_survived(0.5, 0.5) is True
    assert capability_survived(0.7, 0.5) is True


def test_sft_manifest_requires_robustness_key_when_declared():
    manifest = generate_manifest(
        "m-sft",
        "sft",
        "sft",
        {"eval_loss": 1.2, "robustness_pass_rate": 0.0},
    )
    names = {r.metric_name for r in manifest.requirements if r.check_type == "metric_threshold"}
    assert names == {"eval_loss", "robustness_pass_rate"}
    ops = {r.metric_name: r.operator for r in manifest.requirements if r.check_type == "metric_threshold"}
    assert ops["eval_loss"] == "<="
    assert ops["robustness_pass_rate"] == ">="


def test_platform_recipes_stamp_and_require_robustness():
    for name in ("sft_llama_lora_v1", "cpt_wikitext_v1", "mlx_lora_v1"):
        data = yaml.safe_load(Path(f"recipes/{name}.yaml").read_text())
        assert data.get("capability_suite") == "robustness_context" or data.get("eval_suite") == "robustness_context"
        assert "robustness_pass_rate" in data["target_metric"]
        assert "eval_loss" in data["target_metric"]


def test_loop_runs_robustness_suite_source():
    src = Path("backend/loop/state_machine.py").read_text()
    assert "robustness_context" in src
    assert "_collect_capability_metrics" in src
    assert "get_suite(\"robustness_context\")" in src


def test_ensemble_sft_uses_routing_capability():
    sm = LoopStateMachine.__new__(LoopStateMachine)
    assert sm._ensemble_routing_capability({"recipe": "ensemble_sft_v1"}) is True
    assert sm._ensemble_routing_capability({"recipe": "sft_llama_lora_v1"}) is False
    assert sm._ensemble_routing_capability({
        "task_type": "post-training",
        "recipe": "ensemble_post_training_v1",
        "stage_index": 0,
        "stages": [{"recipe": "ensemble_sft_v1"}],
    }) is True
    # Decision CPT/SFT must not hit routing bare_eval as the capability gate.
    assert sm._ensemble_routing_capability({"recipe": "ensemble_decision_foundation_v1"}) is False
    assert sm._ensemble_routing_capability({
        "task_type": "post-training",
        "recipe": "ensemble_decision_cpt_sft_v1",
        "stage_index": 0,
        "stages": [{"recipe": "cpt_wikitext_v1"}],
    }) is False
    assert sm._ensemble_routing_capability({
        "task_type": "post-training",
        "recipe": "ensemble_decision_cpt_sft_v1",
        "stage_index": 1,
        "stages": [
            {"recipe": "cpt_wikitext_v1"},
            {"recipe": "decision_foundation_sft_v1"},
        ],
    }) is False
