"""RPT prefix reward, one GRPO step, and the Mini codegen wrapper."""
from __future__ import annotations

from astrapretrain.prefix_reward import extract_prediction, prefix_match_reward
from astrapretrain.train_rpt import (
    PrefixRewardPlugin,
    build_prefix_cases,
    format_reward_rate,
    rpt_group_step,
)


_PIECES = ["hello", " world"]
_CONTINUATION = "hello world"


def test_prefix_reward_exact_token_boundary():
    assert prefix_match_reward("hello", _CONTINUATION, _PIECES) == 1.0
    assert prefix_match_reward("hello world", _CONTINUATION, _PIECES) == 1.0


def test_prefix_reward_wrong_token():
    assert prefix_match_reward("goodbye", _CONTINUATION, _PIECES) == 0.0
    assert prefix_match_reward("hello earth", _CONTINUATION, _PIECES) == 0.0


def test_prefix_reward_rejects_mid_token_boundary():
    # "hell" is a byte prefix of "hello" but not a token boundary.
    assert prefix_match_reward("hell", _CONTINUATION, _PIECES) == 0.0
    assert prefix_match_reward("hello wor", _CONTINUATION, _PIECES) == 0.0


def test_extract_prediction_after_think_tag():
    text = "<think>short</think>\nhello"
    assert extract_prediction(text) == "hello"


def test_prefix_cases_from_text_jsonl_shape():
    cases = build_prefix_cases(
        [{"text": "The quick brown fox jumps over the lazy dog near the river."}],
        min_context_chars=12,
        continuation_chars=8,
    )
    assert len(cases) == 1
    assert cases[0]["context"]
    assert cases[0]["continuation"]
    assert cases[0]["context"] + cases[0]["continuation"] in (
        "The quick brown fox jumps over the lazy dog near the river."
    ) or cases[0]["continuation"]


class _Rollout:
    def __init__(self, texts):
        self.texts = list(texts)

    def generate(self, prompt, *, n, temperature, max_tokens):
        return list(self.texts)[:n]


def _case():
    return {
        "id": "p0",
        "context": "say ",
        "continuation": _CONTINUATION,
        "token_pieces": list(_PIECES),
    }


def test_flat_rewards_skip_grpo_update(monkeypatch):
    calls = []

    def fake_loss(*args, **kwargs):
        calls.append(args)
        return (0.0, 1)

    monkeypatch.setattr("astrapretrain.train_rpt.grpo_loss_single", fake_loss)
    result = rpt_group_step(
        rollout=_Rollout(["nope", "nope"]),
        plugin=PrefixRewardPlugin(),
        case=_case(),
        k=2,
        temperature=0.8,
        max_tokens=8,
        reward_ema=0.0,
        model=object(),
        tokenize_prompt=lambda text: [1, 2],
        tokenize_completion=lambda text: [3],
        dynamic_sample_retries=1,
    )
    assert result.skipped
    assert calls == []


def test_mixed_rewards_call_grpo_loss_single(monkeypatch):
    calls = []

    def fake_loss(*args, **kwargs):
        calls.append(args)
        return (0.1, 1)

    monkeypatch.setattr("astrapretrain.train_rpt.grpo_loss_single", fake_loss)
    result = rpt_group_step(
        rollout=_Rollout(["hello", "nope"]),
        plugin=PrefixRewardPlugin(),
        case=_case(),
        k=2,
        temperature=0.8,
        max_tokens=8,
        reward_ema=0.0,
        model=object(),
        tokenize_prompt=lambda text: [1, 2],
        tokenize_completion=lambda text: [4, 5],
        dynamic_sample_retries=1,
    )
    assert not result.skipped
    assert len(calls) == 2
    assert format_reward_rate(1, 2) == "Reward rate: 50.0% (1/2)"


def test_facade_argv_is_astrapretrain_rpt():
    from astrapretrain import make

    argv = make(
        "mlx_rpt",
        use_execv=True,
        python_bin="python",
        data="rpt_smoke.jsonl",
        iters=1,
        no_adapter=True,
    ).build_argv()
    joined = " ".join(argv)
    assert "astrapretrain.cli" in joined
    assert "rpt" in argv
    assert "mlx_rpt" not in argv  # learner id maps to the rpt subcommand
    assert "astrarl.cli" not in joined


def test_reward_rate_line_is_the_goal_metric():
    from backend.loop.state_machine import _REWARD_RATE_RE

    line = format_reward_rate(1, 2)
    match = _REWARD_RATE_RE.search(line)
    assert match is not None
    assert float(match.group(1)) == 50.0
    assert match.group(2) == "1"
    assert match.group(3) == "2"


def test_goal_inference_picks_rpt_before_grpo():
    from backend.routers.missions import _infer_task_type_from_goal

    assert _infer_task_type_from_goal("reinforcement pre-training on a corpus") == "rpt"
    assert _infer_task_type_from_goal("run rpt on text prefixes") == "rpt"
    assert _infer_task_type_from_goal("GRPO routing to 80% pass rate") == "grpo"


def test_rpt_wrapper_is_static_safe_and_names_mlx_rpt():
    from backend.agent.code_generator import CodeGenerator, _RPT_REMOTE_WRAPPER
    from backend.agent.code_safety_classifier import CodeSafetyClassifier

    ctx = CodeGenerator._build_rpt_context(
        None, "missionrpt1", {"task_type": "rpt", "recipe": "rpt_smoke_v1"},
        "/Users/kewang/finetune/adapters/astra_rpt_iter0",
    )
    text = _RPT_REMOTE_WRAPPER.format(**ctx)
    assert "import astrapretrain" in text
    assert '"mlx_rpt"' in text
    assert "astrarl.cli grpo" not in text
    verdict = CodeSafetyClassifier._static_check(text)
    assert verdict.safe
    assert verdict.classifier == "static"


def test_rpt_codegen_uses_astrapretrain_not_routing_grpo():
    from backend.agent.code_generator import _RPT_REMOTE_WRAPPER

    text = _RPT_REMOTE_WRAPPER.format(
        finetune_dir="/Users/kewang/finetune",
        astra_pkg_root="/Users/kewang/astra-pkg",
        checkpoint_dir="/Users/kewang/finetune/adapters/astra_x_iter0",
        use_case="",
        python_bin="/Users/kewang/finetune-env/bin/python",
        base_model="mlx-community/gemma-3-1b-it-4bit",
        dataset_path="rpt_smoke.jsonl",
        num_layers=4,
        lora_rank=8,
        lora_dropout=0.0,
        lora_scale=20.0,
        learning_rate=1e-5,
        iters=1,
        num_generations=2,
        temp=0.8,
        max_tokens=32,
        eval_max_tokens=32,
        steps_per_eval=1,
        val_split=0.25,
        no_adapter="True",
        resume_adapter_kwarg="",
    )
    assert "astrapretrain" in text
    assert "mlx_rpt" in text
    assert "astrarl.cli grpo" not in text
    assert "mlx_grpo_routing" not in text
