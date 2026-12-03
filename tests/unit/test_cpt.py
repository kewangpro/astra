"""CPT is full-sequence CE on raw text, with its own smoke recipe."""
from __future__ import annotations

from pathlib import Path

from astrapretrain.train_cpt import build_cpt_lora_args, load_text_rows


def test_cpt_loss_covers_the_whole_document():
    args = type("A", (), {
        "model": "mlx-community/gemma-3-1b-it-4bit",
        "save_dir": "/tmp/cpt",
        "iters": 1,
        "learning_rate": 1e-4,
        "steps_per_report": 1,
        "steps_per_eval": 1,
        "num_layers": 4,
        "lora_rank": 8,
        "lora_scale": 20.0,
        "lora_dropout": 0.0,
        "adapter": "",
        "seed": 0,
    })()
    ns = build_cpt_lora_args(args, "/tmp/cpt/_data", 1)
    assert ns.mask_prompt is False
    assert ns.iters == 1


def test_cpt_corpus_keeps_text_rows_only(tmp_path: Path):
    path = tmp_path / "mix.jsonl"
    path.write_text(
        '{"text": "raw document"}\n'
        '{"prompt": "hi", "completion": "there"}\n',
        encoding="utf-8",
    )
    assert load_text_rows(path) == [{"text": "raw document"}]


def test_cpt_smoke_recipe_and_wrapper():
    from backend.agent.code_generator import CodeGenerator, _CPT_REMOTE_WRAPPER
    from backend.agent.code_safety_classifier import CodeSafetyClassifier

    recipe = Path("recipes/cpt_smoke_v1.yaml").read_text()
    assert "task_type: cpt" in recipe
    assert "learner_id: mlx_cpt" in recipe
    assert "eval_loss:" in recipe

    ctx = CodeGenerator._build_cpt_context(
        None, "missioncpt1", {"task_type": "cpt", "recipe": "cpt_smoke_v1"},
        "/Users/kewang/finetune/adapters/astra_cpt_iter0",
    )
    text = _CPT_REMOTE_WRAPPER.format(**ctx)
    assert "import astrapretrain" in text
    assert '"mlx_cpt"' in text
    assert "mask_prompt=True" not in text
    verdict = CodeSafetyClassifier._static_check(text)
    assert verdict.safe
    assert verdict.classifier == "static"


def test_goal_inference_keeps_cpt_apart_from_sft_and_rpt():
    from backend.routers.missions import _infer_task_type_from_goal

    assert _infer_task_type_from_goal("continued pre-training on a domain corpus") == "cpt"
    assert _infer_task_type_from_goal("run cpt on raw text") == "cpt"
    assert _infer_task_type_from_goal("reinforcement pre-training on prefixes") == "rpt"
    assert _infer_task_type_from_goal("supervised fine-tuning on chat traces") == "sft"
