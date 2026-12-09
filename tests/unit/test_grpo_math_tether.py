"""GRPO advantage / KL / traj same-task unit tests (no MLX weight load)."""
from __future__ import annotations

from astrarl.grpo_math import compute_advantages, grpo_loss_single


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


def test_traj_samples_task_once_outside_k_loop():
    """Static check: train_grpo_traj must not random.choice inside the K loop."""
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "astrarl" / "train_grpo_traj.py"
    text = src.read_text(encoding="utf-8")
    # After the fix, random.choice(e2e_cases) appears once before the K loop.
    assert text.count("random.choice(e2e_cases)") == 1
    assert "for _ in range(args.num_generations):\n            if e2e_cases:" not in text
