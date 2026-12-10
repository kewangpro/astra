"""Unit tests for Gym player loaders and helpers (ex-Golden Suite)."""
from __future__ import annotations


def test_is_actor_critic_detects_trainer_type_txt(tmp_path):
    from backend.evaluator.benchmark import _is_actor_critic

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "trainer_type.txt").write_text("actor_critic")
    result = _is_actor_critic(str(ckpt_dir / "best_model.zip"))
    assert result is True


def test_is_actor_critic_false_for_sb3_trainer_type(tmp_path):
    from backend.evaluator.benchmark import _is_actor_critic

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "trainer_type.txt").write_text("sb3")
    result = _is_actor_critic(str(ckpt_dir / "best_model.zip"))
    assert result is False


def test_is_actor_critic_detects_pth_extension(tmp_path):
    from backend.evaluator.benchmark import _is_actor_critic

    result = _is_actor_critic(str(tmp_path / "best_model.pth"))
    assert result is True


def test_is_actor_critic_false_for_zip_without_trainer_type(tmp_path):
    from backend.evaluator.benchmark import _is_actor_critic

    result = _is_actor_critic(str(tmp_path / "best_model.zip"))
    assert result is False


def test_is_actor_critic_trainer_type_txt_takes_precedence_over_extension(tmp_path):
    from backend.evaluator.benchmark import _is_actor_critic

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "trainer_type.txt").write_text("actor_critic")
    # Even a .zip file should return True when trainer_type.txt says actor_critic
    result = _is_actor_critic(str(ckpt_dir / "best_model.zip"))
    assert result is True


def test_nlp_loss_eval_missing_checkpoint():
    from backend.evaluator.benchmark import _nlp_loss_eval

    result = _nlp_loss_eval("/does/not/exist/checkpoint")
    assert result["eval_loss"] == 999.0
    assert result["perplexity"] == 999.0


def test_nlp_loss_eval_reads_metadata(tmp_path):
    import json

    from backend.evaluator.benchmark import _nlp_loss_eval

    ckpt = tmp_path / "adapters"
    ckpt.mkdir()
    (ckpt / "checkpoint_metadata.json").write_text(json.dumps({"eval_loss": 1.25}))
    result = _nlp_loss_eval(str(ckpt))
    assert result["eval_loss"] == 1.25


def test_load_player_none_for_missing(tmp_path):
    from backend.evaluator.benchmark import load_player

    model, kind = load_player(str(tmp_path / "missing.zip"))
    assert model is None
    assert kind == "none"
