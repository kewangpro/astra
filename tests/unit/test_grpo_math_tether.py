"""GRPO advantage / Schulman k3 KL / generic & traj behavioral tests (no Metal needed)."""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

from astrarl.grpo_math import compute_advantages, grpo_loss_single, kl_k3_scalar


def test_group_mean_flat_rewards_near_zero_adv():
    rewards = [1.0, 1.0, 1.0]
    mean = sum(rewards) / len(rewards)
    adv = compute_advantages(rewards, baseline=mean)
    assert all(abs(a) < 1e-6 for a in adv)


def test_group_mean_split_on_mixed_rewards():
    rewards = [1.0, 0.0]
    mean = sum(rewards) / len(rewards)
    adv = compute_advantages(rewards, baseline=mean)
    assert adv[0] > 0
    assert adv[1] < 0


def test_grpo_loss_kl_term_signature_accepts_none():
    """kl_beta=0 with frozen_ref=None must match legacy 7-arg call shape."""
    import inspect

    sig = inspect.signature(grpo_loss_single)
    assert "kl_beta" in sig.parameters
    assert "frozen_ref_log_prob" in sig.parameters
    assert sig.parameters["kl_beta"].default == 0.0


def test_kl_k3_is_nonnegative_and_pulls_both_directions(monkeypatch):
    """Schulman k3 KL penalty must be 0 at new==ref and strictly > 0 on BOTH sides."""
    assert kl_k3_scalar(-2.0, -2.0) == 0.0
    assert kl_k3_scalar(-3.0, -2.0) > 0.0  # new < ref must penalize, NOT reward
    assert kl_k3_scalar(-1.0, -2.0) > 0.0  # new > ref must also penalize

    # Exercise grpo_loss_single numerically with a pure-Python stub for mlx.core
    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.array = lambda v: float(v)
    fake_mx.exp = lambda v: math.exp(float(v))
    fake_mx.clip = lambda v, lo, hi: max(float(lo), min(float(hi), float(v)))
    fake_mx.minimum = lambda a, b: min(float(a), float(b))
    fake_mlx.core = fake_mx
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    def _loss_at(new_lp: float, ref_lp: float, kl_beta: float) -> float:
        monkeypatch.setattr("astrarl.grpo_math.seq_log_prob", lambda *_a: new_lp)
        loss, _ = grpo_loss_single(
            object(), [1], [2], 0.0, new_lp, 0.2, 0.2,
            kl_beta=kl_beta, frozen_ref_log_prob=ref_lp,
        )
        return float(loss)

    assert abs(_loss_at(-2.0, -2.0, 0.05)) < 1e-12
    assert _loss_at(-3.0, -2.0, 0.05) > 0.0
    assert _loss_at(-1.0, -2.0, 0.05) > 0.0


def test_traj_samples_task_once_outside_k_loop():
    """Static check: train_grpo_traj must not random.choice inside the K loop."""
    src = Path(__file__).resolve().parents[2] / "astrarl" / "train_grpo_traj.py"
    text = src.read_text(encoding="utf-8")
    assert text.count("random.choice(e2e_cases)") == 1
    assert "for _ in range(args.num_generations):\n            if e2e_cases:" not in text


def test_generic_grpo_no_case_mutation_skips_empty_and_batches_kl_swap(tmp_path, monkeypatch):
    """End-to-end train_grpo_generic check with stub MLX (runs without Metal)."""
    from astrarl.train_grpo_generic import run_grpo_generic_train

    calls = {
        "snapshots": 0,
        "installs": 0,
        "loss_calls": 0,
        "opt_updates": 0,
        "saved": [],
    }

    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_nn = types.ModuleType("mlx.nn")
    fake_optim = types.ModuleType("mlx.optimizers")
    fake_utils = types.ModuleType("mlx.utils")

    fake_mx.array = lambda v: v
    fake_mx.eval = lambda *_a, **_kw: None
    fake_mx.clear_cache = lambda: None

    def _fake_nn_vag(model, fn):
        def _wrapped(m, pids, cids, adv, old_lp, el, eh, kb, frz):
            assert len(cids) > 0, "empty comp_ids must be skipped before loss_and_grad_fn"
            assert frz is not None, "kl_beta>0 must compute frozen_ref_log_prob"
            calls["loss_calls"] += 1
            return (0.1, len(cids)), {"w": 1.0}
        return _wrapped

    fake_nn.value_and_grad = _fake_nn_vag

    class _FakeAdam:
        def __init__(self, learning_rate=1e-5):
            self.state = {}

        def update(self, model, grads):
            calls["opt_updates"] += 1
            model.w += 1

    fake_optim.Adam = _FakeAdam
    fake_optim.clip_grad_norm = lambda g, max_norm=1.0: (g, 1.0)
    fake_utils.tree_map = lambda fn, *ts: {k: fn(*(t[k] for t in ts)) for k in ts[0]}
    fake_utils.tree_flatten = lambda tree: list(tree.items())
    fake_mlx.core = fake_mx
    fake_mlx.nn = fake_nn
    fake_mlx.optimizers = fake_optim
    fake_mlx.utils = fake_utils

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "mlx.optimizers", fake_optim)
    monkeypatch.setitem(sys.modules, "mlx.utils", fake_utils)

    monkeypatch.setattr("astrarl.train_grpo_generic.ref_log_prob", lambda m, p, c: -1.0 - 0.1 * m.w)

    def _fake_snap(model):
        calls["snapshots"] += 1
        return [("w", model.w)]

    def _fake_install(model, snap):
        calls["installs"] += 1
        model.w = snap[0][1]

    monkeypatch.setattr("astratune.lora_io.snapshot_trainable", _fake_snap)
    monkeypatch.setattr("astratune.lora_io.install_trainable", _fake_install)

    class _FakeRollout:
        def generate(self, prompt, *, n, temperature, max_tokens):
            # Include one empty string to verify empty-completion NaN guard
            return ["good", "", "bad"][:n]

    monkeypatch.setattr("astrarl.train_grpo_generic.make_rollout_backend", lambda *_a, **_kw: _FakeRollout())

    class _FakeModel:
        def __init__(self):
            self.w = 0

        def eval(self):
            pass

        def train(self):
            pass

        def parameters(self):
            return {"w": self.w}

        def trainable_parameters(self):
            return {"w": self.w}

    shared_case = {"id": "c0", "prompt": "p"}
    eval_scores = iter([0.8, 0.5])  # baseline=0.8, iter1=0.5 (regression must not overwrite best/)

    class _Plugin:
        def build_prompt(self, case):
            return case["prompt"]

        def score(self, comp, case):
            return 1.0 if comp == "good" else 0.0

    hooks = types.SimpleNamespace(
        mlx_load=lambda _m: (_FakeModel(), object()),
        apply_lora=lambda *_a, **_kw: None,
        warm_start_lora=lambda *_a, **_kw: None,
        write_adapter_config=lambda *_a, **_kw: None,
        save_final_adapter=lambda m, d, _a: (
            Path(d).mkdir(parents=True, exist_ok=True),
            (Path(d) / "adapters.safetensors").write_text(f"w={m.w}"),
            calls["saved"].append((Path(d).name, m.w)),
        ),
        save_checkpoint=lambda *_a, **_kw: None,
        tokenize_prompt=lambda _t, s: [1, 2],
        tokenize_completion=lambda _t, s: [3] if s else [],
        make_reward_plugin=lambda _a: _Plugin(),
        load_cases=lambda _a: [shared_case],  # single case drawn twice when prompts_per_step=2
        maybe_eval=lambda _m, _t, _a, _s: next(eval_scores),
        # Deliberately NO snapshot_trainable/install_trainable on hooks: must use lora_io defaults!
    )

    args = types.SimpleNamespace(
        model="fake",
        save_dir=str(tmp_path / "ckpt"),
        num_layers=4,
        lora_rank=8,
        lora_dropout=0.0,
        lora_scale=20.0,
        clip_epsilon=0.2,
        learning_rate=1e-5,
        baseline_mode="group_mean",
        prompts_per_step=2,
        ppo_epochs=2,
        kl_beta=0.05,
        dynamic_sample_retries=0,
        iters=1,
        num_generations=3,
        temp=0.8,
        max_tokens=16,
        max_grad_norm=1.0,
        steps_per_report=1,
        steps_per_eval=1,
        save_every=10,
    )

    summary = run_grpo_generic_train(args, hooks)
    # 1) Shared case dict was NOT mutated with _old/_frz keys
    assert set(shared_case.keys()) == {"id", "prompt"}
    # 2) 2 prompts * 2 non-empty completions (1 empty skipped) * 2 ppo_epochs = 8 loss calls
    assert calls["loss_calls"] == 8
    assert calls["opt_updates"] == 2
    # 3) Batched KL swap: 1 initial ref_snap + 1 step snapshot = 2 snapshots; 1 install ref + 1 restore = 2 installs
    assert calls["snapshots"] == 2
    assert calls["installs"] == 2
    # 4) best/ kept baseline w=0 despite iter-1 regression (0.5 < 0.8)
    assert summary["best_score"] == 0.8
    assert (tmp_path / "ckpt" / "best" / "adapters.safetensors").read_text() == "w=0"
    assert (tmp_path / "ckpt" / "adapters.safetensors").read_text() == "w=2"


def test_mlx_grpo_generic_static_safe_and_recipe_pin_beats_plan_override(tmp_path, monkeypatch):
    from backend.agent.code_generator import _resolve_hyperparams
    from backend.agent.code_safety_classifier import CodeSafetyClassifier

    wrapper = (
        'import astrarl\n'
        'learner = astrarl.make("mlx_grpo_generic", use_execv=True, model="m")\n'
        'learner.learn()\n'
    )
    verdict = CodeSafetyClassifier._static_check(wrapper)
    assert verdict.safe and verdict.classifier == "static"

    # Recipe-pinned no_auto_cases/kl_beta must NOT be overridden by plan_hp.
    recipe_file = tmp_path / "pinned_grpo_v1.yaml"
    recipe_file.write_text(
        "name: pinned_grpo_v1\n"
        "task_type: grpo\n"
        "hyperparameters:\n"
        "  no_auto_cases: true\n"
        "  kl_beta: 0.03\n"
        "  ppo_epochs: 2\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("backend.services.recipe_paths.find_recipe_file", lambda _name: recipe_file)
    resolved = _resolve_hyperparams(
        "pinned_grpo_v1",
        {"no_auto_cases": False, "kl_beta": 0.0, "ppo_epochs": 1, "prompts_per_step": 4},
    )
    assert resolved["no_auto_cases"] is True
    assert resolved["kl_beta"] == 0.03
    assert resolved["ppo_epochs"] == 2
    assert resolved["prompts_per_step"] == 4  # unpinned key still accepted
