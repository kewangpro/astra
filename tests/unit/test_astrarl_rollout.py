"""Unit tests for astrarl rollout backends + DAPO-lite helpers (no MLX weights)."""
from __future__ import annotations

import json
from unittest.mock import patch

from astrarl.grpo_math import compute_advantages
from astrarl.mlx_grpo_step import collect_group
from astrarl.rollout import (
    OpenAICompatRolloutBackend,
    asymmetric_clip_ratio,
    make_rollout_backend,
    resolve_clip_epsilons,
    rewards_are_flat,
)


class _DummyPlugin:
    def build_prompt(self, case: dict) -> str:
        return f"P:{case['id']}"

    def score(self, completion: str, case: dict) -> float:
        return float(completion) if completion else 0.0


class _StubRollout:
    def __init__(self, batches: list[list[str]]):
        self.batches = list(batches)
        self.calls = 0

    def generate(self, prompt, *, n, temperature, max_tokens):
        out = self.batches[min(self.calls, len(self.batches) - 1)]
        self.calls += 1
        return list(out)[:n]


def test_asymmetric_clip():
    assert asymmetric_clip_ratio(0.5, 0.2, 0.28) == 0.8
    assert asymmetric_clip_ratio(1.5, 0.2, 0.28) == 1.28
    assert asymmetric_clip_ratio(1.0, 0.2, 0.28) == 1.0


def test_resolve_clip_defaults():
    assert resolve_clip_epsilons(0.1) == (0.1, 0.1)
    assert resolve_clip_epsilons(0.1, 0.2, 0.28) == (0.2, 0.28)
    assert resolve_clip_epsilons(0.1, None, 0.28) == (0.1, 0.28)


def test_rewards_are_flat():
    assert rewards_are_flat([0.0, 0.0, 0.0])
    assert rewards_are_flat([1.0, 1.0])
    assert not rewards_are_flat([0.0, 1.0])
    assert rewards_are_flat([])


def test_compute_advantages():
    adv = compute_advantages([0.0, 1.0], baseline=0.5)
    assert len(adv) == 2
    assert adv[0] < 0 < adv[1]


def test_openai_completions_path():
    backend = OpenAICompatRolloutBackend("http://example.test/v1", model="m")

    def fake_urlopen(req, timeout=0):
        class Resp:
            def read(self):
                return json.dumps({
                    "choices": [{"text": "a"}, {"text": "b"}],
                }).encode()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return Resp()

    with patch("astrarl.rollout.urllib.request.urlopen", fake_urlopen):
        out = backend.generate("prompt", n=2, temperature=1.0, max_tokens=16)
    assert out == ["a", "b"]


def test_factory_requires_url():
    try:
        make_rollout_backend("openai", base_url="")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_collect_group_dynamic_resample_then_skip():
    rollout = _StubRollout([["0", "0"], ["0", "0"], ["0", "0"]])
    group, ema = collect_group(
        rollout=rollout,
        plugin=_DummyPlugin(),
        case={"id": "c1"},
        k=2,
        temperature=1.0,
        max_tokens=8,
        reward_ema=0.0,
        dynamic_sample_retries=2,
    )
    assert group.skipped
    assert group.skip_reason == "flat_rewards"
    assert group.dynamic_resamples == 2
    assert rollout.calls == 3  # initial + 2 retries


def test_collect_group_resamples_until_variance():
    rollout = _StubRollout([["1", "1"], ["0", "1"]])
    group, ema = collect_group(
        rollout=rollout,
        plugin=_DummyPlugin(),
        case={"id": "c1"},
        k=2,
        temperature=1.0,
        max_tokens=8,
        reward_ema=0.0,
        dynamic_sample_retries=3,
    )
    assert not group.skipped
    assert group.dynamic_resamples == 1
    assert len(group.advantages) == 2


# ── MLXRolloutBackend batched + KV-cache prefix reuse (stubbed MLX) ───────────

class _FakeCache:
    def __init__(self, state=None, meta_state=None):
        self.state = state if state is not None else ["init"]
        self.meta_state = meta_state if meta_state is not None else {"offset": 0}

    @classmethod
    def from_state(cls, state, meta_state):
        return cls(list(state), dict(meta_state))


class _FakeTokenizer:
    eos_token_ids = {2}

    def encode(self, prompt: str) -> list[int]:
        return [10, 11, 12, 13]


def _install_mlx_stubs(monkeypatch, *, batch_generate=None, generate_fn=None, has_cache=True):
    import sys
    import types

    mx = types.ModuleType("mlx.core")
    mx.array = lambda x: x
    mx.eval = lambda *a, **k: None
    mx.clear_cache = lambda: None

    mlx_pkg = types.ModuleType("mlx")
    mlx_pkg.core = mx

    gen_mod = types.ModuleType("mlx_lm.generate")
    gen_mod.generate = generate_fn or (lambda *a, **k: "serial")
    if batch_generate is not None:
        gen_mod.batch_generate = batch_generate

    sample_mod = types.ModuleType("mlx_lm.sample_utils")
    sample_mod.make_sampler = lambda temp=1.0: ("sampler", temp)

    cache_mod = types.ModuleType("mlx_lm.models.cache")
    if has_cache:
        cache_mod.make_prompt_cache = lambda model: [_FakeCache(), _FakeCache()]

    models_pkg = types.ModuleType("mlx_lm.models")
    models_pkg.cache = cache_mod

    mlx_lm_pkg = types.ModuleType("mlx_lm")
    mlx_lm_pkg.generate = gen_mod
    mlx_lm_pkg.sample_utils = sample_mod
    mlx_lm_pkg.models = models_pkg

    for name, mod in [
        ("mlx", mlx_pkg),
        ("mlx.core", mx),
        ("mlx_lm", mlx_lm_pkg),
        ("mlx_lm.generate", gen_mod),
        ("mlx_lm.sample_utils", sample_mod),
        ("mlx_lm.models", models_pkg),
        ("mlx_lm.models.cache", cache_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)


def test_mlx_rollout_batched_with_shared_prompt_kv_cache(monkeypatch):
    from astrarl.rollout import MLXRolloutBackend

    prefill_calls: list[list[list[int]]] = []

    def fake_model(tokens, cache=None):
        prefill_calls.append(tokens)
        if cache is not None:
            for layer in cache:
                layer.state = ["prefilled", len(tokens[0])]
                layer.meta_state = {"offset": len(tokens[0])}

    batch_calls: list[dict] = []

    def fake_batch_generate(model, tokenizer, prompts, **kwargs):
        batch_calls.append({"prompts": prompts, "kwargs": kwargs})
        return type("BatchResp", (), {"texts": [" c0 ", "c1", "c2", "c3"]})()

    _install_mlx_stubs(monkeypatch, batch_generate=fake_batch_generate)
    backend = MLXRolloutBackend(fake_model, _FakeTokenizer())
    out = backend.generate("hello world", n=4, temperature=0.8, max_tokens=32)

    assert out == ["c0", "c1", "c2", "c3"]
    # Prefix [10, 11, 12] prefilled ONCE (final token 13 left for batch_generate)
    assert prefill_calls == [[[10, 11, 12]]]
    assert len(batch_calls) == 1
    assert batch_calls[0]["prompts"] == [[13], [13], [13], [13]]
    caches = batch_calls[0]["kwargs"]["prompt_caches"]
    assert len(caches) == 4
    # Each rollout receives an independent cloned cache with prefilled state
    assert caches[0][0] is not caches[1][0]
    assert caches[0][0].meta_state == {"offset": 3}


def test_mlx_rollout_batch_retries_uncached_when_cache_rejected(monkeypatch):
    from astrarl.rollout import MLXRolloutBackend

    def fake_model(tokens, cache=None):
        pass

    seen_prompts: list[list[list[int]]] = []

    def flaky_batch_generate(model, tokenizer, prompts, **kwargs):
        seen_prompts.append(prompts)
        if "prompt_caches" in kwargs:
            raise RuntimeError("hybrid cache not mergeable")
        return type("BatchResp", (), {"texts": ["a", "b", "c"]})()

    _install_mlx_stubs(monkeypatch, batch_generate=flaky_batch_generate)
    backend = MLXRolloutBackend(fake_model, _FakeTokenizer())
    out = backend.generate("hello", n=3, temperature=0.7, max_tokens=16)

    assert out == ["a", "b", "c"]
    assert seen_prompts[0] == [[13], [13], [13]]
    assert seen_prompts[1] == [[10, 11, 12, 13]] * 3


def test_mlx_rollout_serial_prompt_cache_fallback_without_batch_generate(monkeypatch):
    from astrarl.rollout import MLXRolloutBackend

    prefill_calls: list[list[list[int]]] = []

    def fake_model(tokens, cache=None):
        prefill_calls.append(tokens)

    gen_calls: list[dict] = []

    def fake_generate(model, tokenizer, prompt, **kwargs):
        gen_calls.append({"prompt": prompt, "kwargs": kwargs})
        return f"gen-{len(gen_calls)}"

    _install_mlx_stubs(monkeypatch, batch_generate=None, generate_fn=fake_generate)
    backend = MLXRolloutBackend(fake_model, _FakeTokenizer())
    out = backend.generate("hello", n=3, temperature=0.7, max_tokens=16)

    assert out == ["gen-1", "gen-2", "gen-3"]
    assert prefill_calls == [[[10, 11, 12]]]
    assert len(gen_calls) == 3
    assert all(c["prompt"] == [13] and "prompt_cache" in c["kwargs"] for c in gen_calls)
    assert gen_calls[0]["kwargs"]["prompt_cache"][0] is not gen_calls[1]["kwargs"]["prompt_cache"][0]


def test_mlx_rollout_plain_serial_fallback_when_no_batch_or_cache(monkeypatch):
    from astrarl.rollout import MLXRolloutBackend

    gen_calls: list[dict] = []

    def fake_generate(model, tokenizer, prompt, **kwargs):
        gen_calls.append({"prompt": prompt, "kwargs": kwargs})
        return " plain "

    _install_mlx_stubs(monkeypatch, batch_generate=None, generate_fn=fake_generate, has_cache=False)
    backend = MLXRolloutBackend(object(), _FakeTokenizer())
    out = backend.generate("hello", n=2, temperature=0.9, max_tokens=16)

    assert out == ["plain", "plain"]
    assert [c["prompt"] for c in gen_calls] == ["hello", "hello"]
    assert all("prompt_cache" not in c["kwargs"] for c in gen_calls)
