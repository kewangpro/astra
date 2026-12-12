"""Unit tests for astrarl rollout backends + DAPO-lite helpers (no MLX weights)."""
from __future__ import annotations

import json
from unittest.mock import patch

from astrarl.grpo_math import compute_advantages
from astrarl.mlx_grpo_step import AsyncGroupPrefetcher, collect_group, collect_groups
from astrarl.rollout import (
    OpenAICompatRolloutBackend,
    asymmetric_clip_ratio,
    generate_many,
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


def test_mlx_generate_many_packs_multi_prompt_times_k(monkeypatch):
    from astrarl.rollout import MLXRolloutBackend

    class _Tok(_FakeTokenizer):
        def encode(self, prompt: str) -> list[int]:
            # Distinct ids per prompt so packed shapes are observable.
            base = 100 if "A" in prompt else 200
            return [base, base + 1, base + 2]

    batch_calls: list[list[list[int]]] = []

    def fake_batch_generate(model, tokenizer, prompts, **kwargs):
        batch_calls.append(list(prompts))
        # 2 prompts × K=3 → 6 texts
        return type("BatchResp", (), {"texts": [f"t{i}" for i in range(len(prompts))]})()

    _install_mlx_stubs(monkeypatch, batch_generate=fake_batch_generate)
    backend = MLXRolloutBackend(lambda *a, **k: None, _Tok(), reuse_prompt_cache=False)
    out = backend.generate_many(["prompt A", "prompt B"], n_per_prompt=3, temperature=0.7, max_tokens=16)

    assert len(out) == 2
    assert out[0] == ["t0", "t1", "t2"]
    assert out[1] == ["t3", "t4", "t5"]
    assert len(batch_calls) == 1
    assert len(batch_calls[0]) == 6  # prompts_per_step × K
    assert batch_calls[0][:3] == [[100, 101, 102]] * 3
    assert batch_calls[0][3:] == [[200, 201, 202]] * 3


def test_collect_groups_packed_shapes_and_empty_comp_nan_guard():
    class _PackedRollout:
        def __init__(self):
            self.generate_many_calls = 0
            self.generate_calls = 0

        def generate(self, prompt, *, n, temperature, max_tokens):
            self.generate_calls += 1
            return ["1", "0"][:n]

        def generate_many(self, prompts, *, n_per_prompt, temperature, max_tokens):
            self.generate_many_calls += 1
            # Second prompt returns all-empty → empty_completions skip
            rows = []
            for i, _p in enumerate(prompts):
                if i == 1:
                    rows.append([""] * n_per_prompt)
                else:
                    rows.append([str(j % 2) for j in range(n_per_prompt)])
            return rows

    rollout = _PackedRollout()
    cases = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    paired, ema = collect_groups(
        rollout=rollout,
        plugin=_DummyPlugin(),
        cases=cases,
        k=2,
        temperature=1.0,
        max_tokens=8,
        reward_ema=0.0,
        baseline_mode="group_mean",
    )
    assert rollout.generate_many_calls == 1
    assert len(paired) == 3
    assert not paired[0][1].skipped
    assert paired[1][1].skipped and paired[1][1].skip_reason == "empty_completions"
    assert not paired[2][1].skipped
    assert len(paired[0][1].advantages) == 2
    assert ema > 0.0


def test_generate_many_fallback_without_method():
    class _OnlyGenerate:
        def generate(self, prompt, *, n, temperature, max_tokens):
            return [f"{prompt}-{i}" for i in range(n)]

    out = generate_many(
        _OnlyGenerate(),  # type: ignore[arg-type]
        ["p0", "p1"],
        n_per_prompt=2,
        temperature=1.0,
        max_tokens=8,
    )
    assert out == [["p0-0", "p0-1"], ["p1-0", "p1-1"]]


def test_async_group_prefetcher_bounded_queue():
    calls = {"n": 0}

    def collect_fn():
        calls["n"] += 1
        return {"batch": calls["n"]}

    pref = AsyncGroupPrefetcher(collect_fn, enabled=True, max_pending=1)
    pref.start()
    first = pref.take()
    second = pref.take()
    pref.close()
    assert first == {"batch": 1}
    assert second == {"batch": 2}
    assert calls["n"] >= 2


def test_async_group_prefetcher_disabled_is_sync():
    calls = {"n": 0}

    def collect_fn():
        calls["n"] += 1
        return calls["n"]

    pref = AsyncGroupPrefetcher(collect_fn, enabled=False)
    assert pref.take() == 1
    assert pref.take() == 2
    pref.close()
    assert calls["n"] == 2


def test_async_group_prefetcher_max_steps_and_manual_resubmit():
    calls = {"n": 0}

    def collect_fn():
        calls["n"] += 1
        return calls["n"]

    pref = AsyncGroupPrefetcher(
        collect_fn,
        enabled=True,
        max_pending=1,
        max_steps=2,
        auto_resubmit=False,
    )
    pref.start()
    assert pref.take() == 1
    pref.prefetch_next()
    assert pref.take() == 2
    # Exceeding max_steps must not schedule a wasted 3rd job.
    pref.prefetch_next()
    pref.close(wait=True)
    assert calls["n"] == 2


def test_mlx_rollout_packed_multi_prompt_reuses_per_prompt_kv_cache(monkeypatch):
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
        return type("BatchResp", (), {"texts": ["a0", "a1", "b0", "b1"]})()

    class _DiffTokenizer:
        eos_token_ids = {2}

        def encode(self, prompt: str) -> list[int]:
            return [1, 2, 3] if prompt == "P0" else [4, 5, 6, 7]

    _install_mlx_stubs(monkeypatch, batch_generate=fake_batch_generate)
    backend = MLXRolloutBackend(fake_model, _DiffTokenizer())
    out = backend.generate_many(["P0", "P1"], n_per_prompt=2, temperature=0.8, max_tokens=16)

    assert out == [["a0", "a1"], ["b0", "b1"]]
    # Each unique prompt prefilled ONCE (2 prefills instead of 4)
    assert prefill_calls == [[[1, 2]], [[4, 5, 6]]]
    assert len(batch_calls) == 1
    assert batch_calls[0]["prompts"] == [[3], [3], [7], [7]]
    caches = batch_calls[0]["kwargs"]["prompt_caches"]
    assert len(caches) == 4
    assert caches[0][0] is not caches[1][0]
    assert caches[0][0].meta_state == {"offset": 2}
    assert caches[2][0].meta_state == {"offset": 3}


def test_mlx_trainer_modules_defer_mlx_core_import():
    """Importing MLX trainer modules must not eagerly load mlx.core (Metal abort in sandboxes)."""
    import subprocess
    import sys

    code = (
        "import importlib, sys\n"
        "for m in ("
        "'astrarl.train_grpo_routing', 'astrarl.train_grpo_generic', "
        "'astrarl.train_grpo_traj', 'astrarl.train_opd', "
        "'astratune.train_dpo', 'astratune.train_rlcd', 'astrapretrain.train_rpt'"
        "):\n"
        "    importlib.import_module(m)\n"
        "assert 'mlx.core' not in sys.modules, 'mlx.core imported eagerly!'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr={proc.stderr}"
