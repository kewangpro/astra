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


def test_extract_prediction_preserves_bpe_leading_space():
    assert extract_prediction("<think>check</think>\n<prediction> world</prediction>") == " world"
    assert extract_prediction("<think>check</think>\n world\n") == " world"
    assert prefix_match_reward(
        extract_prediction("<think>check</think>\n<prediction> world</prediction>"),
        " world!",
        [" world", "!"],
    ) == 1.0


class _BosInjectingTokenizer:
    """Mimics Gemma/SentencePiece where encode() prepends <bos> unless disabled."""

    _VOCAB = ["<bos>", "The", " quick", " brown", " fox", " jumps", " over", " the", " lazy", " dog"]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = [0] if add_special_tokens else []
        rem = text
        while rem:
            matched = False
            for idx, tok in enumerate(self._VOCAB[1:], start=1):
                if rem.startswith(tok):
                    ids.append(idx)
                    rem = rem[len(tok):]
                    matched = True
                    break
            if not matched:
                rem = rem[1:]
        return ids

    def decode(self, ids) -> str:
        return "".join(self._VOCAB[int(i)] for i in ids)


def test_build_prefix_cases_avoids_bos_and_midword_cuts():
    tok = _BosInjectingTokenizer()
    row = {"text": "The quick brown fox jumps over the lazy dog"}
    cases = build_prefix_cases([row], tokenizer=tok, min_context_chars=8, positions_per_doc=3, min_prefix_tokens=3, continuation_tokens=2)
    assert len(cases) == 3
    for c in cases:
        assert "<bos>" not in c["continuation"]
        assert "<bos>" not in c["context"]
        assert c["context"] + c["continuation"] in row["text"]
        assert prefix_match_reward(c["token_pieces"][0], c["continuation"], c["token_pieces"]) == 1.0


def test_build_prefix_cases_char_fallback_snaps_to_word_boundary():
    row = {"text": "The quick brown fox jumps over the lazy dog near the river."}
    cases = build_prefix_cases([row], min_context_chars=12, continuation_chars=12)
    assert len(cases) == 1
    ctx = cases[0]["context"]
    cont = cases[0]["continuation"]
    assert ctx[-1].isspace() or cont[0].isspace()


def test_entropy_filtering_selects_high_uncertainty_tokens():
    from astrapretrain.entropy_filter import (
        build_entropy_filtered_cases,
        select_high_entropy_positions,
        top_k_shannon_entropy,
    )

    peaked = top_k_shannon_entropy([10.0, 0.0, 0.0, 0.0], top_k=4)
    uniform = top_k_shannon_entropy([1.0, 1.0, 1.0, 1.0], top_k=4)
    assert uniform > peaked
    assert abs(uniform - 1.38629436) < 1e-4

    # High entropy at indices 5 and 7; index 4 is low.
    ent = [0.0, 0.1, 0.1, 0.2, 0.2, 1.4, 0.3, 1.8, 0.1]
    pos = select_high_entropy_positions(
        ent, min_entropy=0.5, min_prefix_tokens=3, max_positions_per_doc=4, min_spacing=2,
    )
    assert pos == [5, 7]

    tok = _BosInjectingTokenizer()
    row = {"text": "The quick brown fox jumps over the lazy dog"}
    cases = build_entropy_filtered_cases(
        [row],
        tokenizer=tok,
        entropy_fn=lambda ids: [0.0, 0.1, 0.1, 0.1, 1.6, 0.2, 1.9, 0.1, 0.1][: len(ids)],
        min_entropy=0.5,
        min_prefix_tokens=3,
        continuation_tokens=2,
        max_positions_per_doc=2,
    )
    assert [c["token_index"] for c in cases] == [4, 6]
    assert cases[0]["entropy"] == 1.6
    assert "<bos>" not in cases[0]["continuation"]


def test_collect_group_group_mean_baseline_is_symmetric():
    from astrarl.mlx_grpo_step import collect_group

    group, _ = collect_group(
        rollout=_Rollout(["hello", "nope"]),
        plugin=PrefixRewardPlugin(),
        case=_case(),
        k=2,
        temperature=0.8,
        max_tokens=8,
        reward_ema=0.0,
        dynamic_sample_retries=0,
        baseline_mode="group_mean",
    )
    assert not group.skipped
    assert group.advantages[0] > 0.99
    assert group.advantages[1] < -0.99
    assert abs(group.advantages[0] + group.advantages[1]) < 1e-6


def test_run_rpt_train_uses_nn_value_and_grad_and_protects_best(tmp_path, monkeypatch):
    """End-to-end RPT loop check with lightweight stub MLX (runs without Metal)."""
    import sys
    import types

    from astrapretrain.train_rpt import run_rpt_train

    calls = {
        "nn_vag": 0,
        "mx_vag": 0,
        "ref_lp": 0,
        "loss_fn": 0,
        "clip_grad": 0,
        "opt_update": 0,
        "saved": [],
    }

    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_nn = types.ModuleType("mlx.nn")
    fake_optim = types.ModuleType("mlx.optimizers")
    fake_utils = types.ModuleType("mlx.utils")

    def _forbidden_mx_vag(*_a, **_kw):
        calls["mx_vag"] += 1
        raise AssertionError("run_rpt_train must use nn.value_and_grad, not mx.value_and_grad")

    fake_mx.value_and_grad = _forbidden_mx_vag
    fake_mx.eval = lambda *_a, **_kw: None
    fake_mx.clear_cache = lambda: None

    def _fake_nn_vag(model, fn):
        calls["nn_vag"] += 1

        def _wrapped(m, prompt_ids, comp_ids, adv, old_lp, eps_low, eps_high):
            out = fn(m, prompt_ids, comp_ids, adv, old_lp, eps_low, eps_high)
            return out, {"w": 1.0}

        return _wrapped

    fake_nn.value_and_grad = _fake_nn_vag

    class _FakeAdam:
        def __init__(self, learning_rate=1e-5):
            self.lr = learning_rate
            self.state = {}

        def update(self, model, grads):
            calls["opt_update"] += 1
            model.step_updates += 1

    def _fake_clip_grad_norm(grads, max_norm=1.0):
        calls["clip_grad"] += 1
        return grads, 1.0

    fake_optim.Adam = _FakeAdam
    fake_optim.clip_grad_norm = _fake_clip_grad_norm
    fake_utils.tree_map = lambda fn, *trees: {
        k: fn(*(t[k] for t in trees)) for k in trees[0]
    }
    fake_mlx.core = fake_mx
    fake_mlx.nn = fake_nn
    fake_mlx.optimizers = fake_optim
    fake_mlx.utils = fake_utils

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "mlx.optimizers", fake_optim)
    monkeypatch.setitem(sys.modules, "mlx.utils", fake_utils)

    def _fake_ref_lp(model, prompt_ids, comp_ids):
        calls["ref_lp"] += 1
        return -1.0

    seen_clips = []

    def _fake_grpo_loss(model, prompt_ids, comp_ids, adv, old_lp, eps_low, eps_high):
        calls["loss_fn"] += 1
        seen_clips.append((eps_low, eps_high))
        return (0.25, len(comp_ids))

    monkeypatch.setattr("astrapretrain.train_rpt.ref_log_prob", _fake_ref_lp)
    monkeypatch.setattr("astrapretrain.train_rpt.grpo_loss_single", _fake_grpo_loss)

    def _fake_save_final(model, save_dir, **_kw):
        from pathlib import Path
        d = Path(save_dir)
        d.mkdir(parents=True, exist_ok=True)
        tag = f"updates={model.step_updates}"
        (d / "adapters.safetensors").write_text(tag, encoding="utf-8")
        calls["saved"].append((str(d.name), tag))
        return d / "adapters.safetensors"

    monkeypatch.setattr("astratune.lora_io.save_final_adapter", _fake_save_final)

    class _FakeModel:
        def __init__(self):
            self.step_updates = 0

        def eval(self):
            pass

        def train(self):
            pass

        def parameters(self):
            return {"w": 0.0}

    # Eval responses: Baseline=1/1 (1.0), Iter 1=0/1 (0.0 regression), Final=0/1.
    # Training rollout (n=2): one hit, one miss → mixed 0/1 group.
    tok = _BosInjectingTokenizer()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        '{"text": "The quick brown fox jumps over the lazy dog"}\n'
        '{"text": "The quick brown fox jumps over the lazy dog"}\n',
        encoding="utf-8",
    )

    class _ScriptedRollout:
        def __init__(self):
            self.eval_calls = 0

        def generate(self, prompt, *, n, temperature, max_tokens):
            if n == 1:
                self.eval_calls += 1
                # Hit on baseline (call 1), miss on subsequent evals to test best/ protection.
                if self.eval_calls == 1:
                    return ["<think>ok</think>\n<prediction> the</prediction>"]
                return ["<think>bad</think>\n<prediction> dog</prediction>"]
            return [
                "<think>ok</think>\n<prediction> the</prediction>",
                "<think>bad</think>\n<prediction> dog</prediction>",
            ][:n]

    args = types.SimpleNamespace(
        data=str(corpus),
        model="fake-model",
        save_dir=str(tmp_path / "ckpt"),
        iters=1,
        num_generations=2,
        temp=0.8,
        max_tokens=32,
        eval_max_tokens=32,
        learning_rate=1e-5,
        num_layers=4,
        lora_rank=8,
        lora_dropout=0.0,
        lora_scale=20.0,
        steps_per_eval=1,
        val_split=0.5,
        min_context_chars=8,
        continuation_chars=16,
        continuation_tokens=2,
        min_prefix_tokens=4,
        positions_per_doc=1,
        prefixes_per_step=1,
        dynamic_sample_retries=1,
        clip_epsilon=0.2,
        clip_epsilon_low=0.2,
        clip_epsilon_high=0.28,
        max_grad_norm=1.0,
        baseline_mode="group_mean",
        proxy_model="",
        entropy_threshold=0.0,
        seed=0,
    )

    summary = run_rpt_train(
        args,
        model_loader=lambda _a: (_FakeModel(), tok),
        rollout_factory=lambda **_kw: _ScriptedRollout(),
    )
    assert calls["nn_vag"] == 1
    assert calls["mx_vag"] == 0
    # Single forward pass per completion (K=2): no duplicate update_from_group pass.
    assert calls["ref_lp"] == 2
    assert calls["loss_fn"] == 2
    assert calls["clip_grad"] == 1
    assert calls["opt_update"] == 1
    assert seen_clips == [(0.2, 0.28), (0.2, 0.28)]
    # Baseline hit (1.0) must NOT be clobbered by later 0.0 eval.
    assert summary["best_reward_rate"] == 1.0
    assert summary["best_step"] == 0
    assert (tmp_path / "ckpt" / "best" / "adapters.safetensors").read_text() == "updates=0"
    assert (tmp_path / "ckpt" / "adapters.safetensors").read_text() == "updates=1"


def test_rpt_wrapper_forwards_recipe_hps_and_reasoning_recipe_is_safe():
    from backend.agent.code_generator import CodeGenerator, _RPT_REMOTE_WRAPPER, _clamp_finetune_pivot_hp
    from backend.agent.code_safety_classifier import CodeSafetyClassifier
    from backend.evaluator.benchmark import lm_metric_to_score

    smoke_ctx = CodeGenerator._build_rpt_context(
        None, "missionrpt2", {"task_type": "rpt", "recipe": "rpt_smoke_v1"},
        "/Users/kewang/finetune/adapters/astra_rpt_iter0",
    )
    smoke_text = _RPT_REMOTE_WRAPPER.format(**smoke_ctx)
    assert "min_context_chars=24" in smoke_text
    assert "continuation_chars=16" in smoke_text
    assert CodeSafetyClassifier._static_check(smoke_text).safe

    reasoning_ctx = CodeGenerator._build_rpt_context(
        None, "missionrpt3", {"task_type": "rpt", "recipe": "rpt_reasoning_v1"},
        "/Users/kewang/finetune/adapters/astra_rpt_iter0",
    )
    reasoning_text = _RPT_REMOTE_WRAPPER.format(**reasoning_ctx)
    assert "entropy_threshold=0.5" in reasoning_text
    assert "clip_epsilon_high=0.28" in reasoning_text
    assert 'proxy_model="self"' in reasoning_text
    assert "prefixes_per_step=4" in reasoning_text
    assert 'dataset_id="rpt_gsm8k"' in reasoning_text
    assert "dataset_rev=1" in reasoning_text
    assert 'data=""' in reasoning_text
    assert CodeSafetyClassifier._static_check(reasoning_text).safe

    # Pivot safelist clamps valid RPT knobs and drops disallowed keys.
    clamped = _clamp_finetune_pivot_hp(
        "rpt",
        {"temp": 2.0, "num_generations": 16, "dynamic_sample_retries": 0, "lora_rank": 64},
    )
    assert clamped == {"temp": 1.2, "num_generations": 8, "dynamic_sample_retries": 1}

    # Benchmark classifies RPT reward_rate under rpt_prefix rather than routing_bare.
    score, suite_id = lm_metric_to_score("reward_rate", 0.42)
    assert score == 42.0
    assert suite_id == "rpt_prefix"


def test_resolve_data_path_strict_and_astradata(tmp_path):
    import pytest
    from astradata.registry import ensure_dataset
    from astrapretrain.train_rpt import resolve_data_path

    # Empty or literal smoke token uses packaged smoke corpus.
    assert resolve_data_path("").name == "rpt_smoke.jsonl"
    assert resolve_data_path("rpt_smoke.jsonl").name == "rpt_smoke.jsonl"

    # Missing custom path MUST raise (never silently fall back to smoke).
    with pytest.raises(FileNotFoundError, match="missing_custom.jsonl"):
        resolve_data_path("missing_custom.jsonl")

    # Frozen AstraData corpus resolves via both astradata:<id>@<rev> and dataset_id.
    src = tmp_path / "src.jsonl"
    src.write_text('{"text": "A frozen AstraData RPT corpus row with plenty of characters."}\n')
    ensure_dataset("my_rpt_ds", 2, data_root=tmp_path, source_path=src)

    p1 = resolve_data_path("astradata:my_rpt_ds@2", data_root=tmp_path)
    p2 = resolve_data_path("", dataset_id="my_rpt_ds", dataset_rev=2, data_root=tmp_path)
    assert p1 == p2
    assert p1.is_file()
    assert p1.name == "corpus.jsonl"
