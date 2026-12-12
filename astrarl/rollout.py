"""Pluggable rollout backends for online LM RL (MLX local | OpenAI-compatible HTTP).

Platform-owned: Use cases import from ``astrarl.rollout``.
"""
from __future__ import annotations

import copy
import importlib
import json
import urllib.error
import urllib.request
from typing import Any, Optional, Protocol, runtime_checkable


@runtime_checkable
class RolloutBackend(Protocol):
    def generate(
        self,
        prompt: str,
        *,
        n: int,
        temperature: float,
        max_tokens: int,
    ) -> list[str]:
        ...

    def generate_many(
        self,
        prompts: list[str],
        *,
        n_per_prompt: int,
        temperature: float,
        max_tokens: int,
    ) -> list[list[str]]:
        """Generate ``n_per_prompt`` completions for each prompt.

        Default implementations may fall back to per-prompt ``generate``.
        Packed backends should override to batch ``len(prompts) × n_per_prompt``
        into one (or few) Metal/HTTP calls.
        """
        ...


def _clone_prompt_cache(cache: list[Any]) -> Optional[list[Any]]:
    """Clone a per-layer MLX prompt cache so each rollout has independent state.

    Returns ``None`` if any layer cache cannot be cloned safely (for example an
    exotic hybrid cache without ``from_state`` or deepcopy support).
    """
    cloned: list[Any] = []
    for layer_cache in cache:
        cls = type(layer_cache)
        if hasattr(cls, "from_state") and hasattr(layer_cache, "state") and hasattr(layer_cache, "meta_state"):
            try:
                cloned.append(cls.from_state(layer_cache.state, layer_cache.meta_state))
                continue
            except Exception:
                pass
        try:
            cloned.append(copy.deepcopy(layer_cache))
        except Exception:
            return None
    return cloned


def _prefill_prompt_cache(
    model: Any,
    prompt_ids: list[int],
    *,
    prefill_step_size: int = 512,
) -> Optional[list[Any]]:
    """Prefill ``prompt_ids[:-1]`` once into a fresh MLX KV cache.

    Leaves the final prompt token un-prefilled so downstream ``batch_generate``
    or ``mlx_lm.generate`` produces the exact next-token logits for position
    ``len(prompt_ids) - 1`` while reusing all preceding KV states.
    """
    if len(prompt_ids) <= 1:
        return None
    try:
        import mlx.core as mx
        cache_mod = importlib.import_module("mlx_lm.models.cache")
        make_prompt_cache = getattr(cache_mod, "make_prompt_cache", None)
        if make_prompt_cache is None:
            return None
        base_cache = make_prompt_cache(model)
        prefix = prompt_ids[:-1]
        step = max(1, int(prefill_step_size))
        for start in range(0, len(prefix), step):
            chunk = mx.array([prefix[start : start + step]])
            model(chunk, cache=base_cache)
            mx.eval([c.state for c in base_cache if hasattr(c, "state")])
        return base_cache
    except Exception:
        return None


class MLXRolloutBackend:
    """Wraps ``mlx_lm`` generation (default GRPO / RPT path).

    When generating ``n > 1`` completions for the same prompt:
    1. Prefills the shared prompt prefix KV cache once (when ``reuse_prompt_cache``
       is enabled and supported by the model/cache).
    2. Decodes all ``n`` completions in one batched Metal pass via
       ``mlx_lm.generate.batch_generate`` (when ``batched`` is enabled and
       available in ``mlx_lm``).
    3. Falls back cleanly to KV-cache-reused serial ``mlx_lm.generate`` and
       finally to plain serial ``mlx_lm.generate`` on any incompatibility.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        batched: bool = True,
        reuse_prompt_cache: bool = True,
        prefill_step_size: int = 512,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.batched = bool(batched)
        self.reuse_prompt_cache = bool(reuse_prompt_cache)
        self.prefill_step_size = max(1, int(prefill_step_size))

    def _encode_prompt(self, prompt: str) -> Optional[list[int]]:
        encode = getattr(self.tokenizer, "encode", None)
        if not callable(encode):
            return None
        try:
            ids = encode(prompt)
            return list(ids) if ids else None
        except Exception:
            return None

    def _try_batch_generate(
        self,
        prompt_ids: list[int],
        *,
        n: int,
        max_tokens: int,
        sampler: Any,
        base_cache: Optional[list[Any]],
    ) -> Optional[list[str]]:
        try:
            gen_mod = importlib.import_module("mlx_lm.generate")
        except Exception:
            return None
        batch_generate = getattr(gen_mod, "batch_generate", None)
        if batch_generate is None or not hasattr(self.tokenizer, "eos_token_ids"):
            return None

        prompt_caches: Optional[list[list[Any]]] = None
        batch_prompts: list[list[int]] = [prompt_ids] * n
        if base_cache is not None and len(prompt_ids) > 1:
            clones: list[list[Any]] = []
            for _ in range(n):
                cloned = _clone_prompt_cache(base_cache)
                if cloned is None:
                    clones = []
                    break
                clones.append(cloned)
            if len(clones) == n:
                prompt_caches = clones
                batch_prompts = [prompt_ids[-1:]] * n

        try:
            kwargs: dict[str, Any] = {
                "max_tokens": max_tokens,
                "sampler": sampler,
                "verbose": False,
            }
            if prompt_caches is not None:
                kwargs["prompt_caches"] = prompt_caches
            resp = batch_generate(
                self.model,
                self.tokenizer,
                batch_prompts,
                **kwargs,
            )
            texts = getattr(resp, "texts", None)
            if isinstance(texts, list) and len(texts) == n:
                return [(t or "").strip() for t in texts]
        except Exception:
            # If prefilled caches triggered a model-specific incompatibility,
            # retry uncached batch_generate before falling back to serial.
            if prompt_caches is not None:
                try:
                    resp = batch_generate(
                        self.model,
                        self.tokenizer,
                        [prompt_ids] * n,
                        max_tokens=max_tokens,
                        sampler=sampler,
                        verbose=False,
                    )
                    texts = getattr(resp, "texts", None)
                    if isinstance(texts, list) and len(texts) == n:
                        return [(t or "").strip() for t in texts]
                except Exception:
                    return None
        return None

    def generate(
        self,
        prompt: str,
        *,
        n: int,
        temperature: float,
        max_tokens: int,
    ) -> list[str]:
        import mlx.core as mx
        gen_mod = importlib.import_module("mlx_lm.generate")
        mlx_generate = gen_mod.generate
        from mlx_lm.sample_utils import make_sampler

        n = max(1, int(n))
        sampler = make_sampler(temp=temperature)

        prompt_ids = self._encode_prompt(prompt) if n > 1 else None
        base_cache: Optional[list[Any]] = None
        if n > 1 and prompt_ids and self.reuse_prompt_cache:
            base_cache = _prefill_prompt_cache(
                self.model,
                prompt_ids,
                prefill_step_size=self.prefill_step_size,
            )

        if n > 1 and prompt_ids and self.batched:
            batched_out = self._try_batch_generate(
                prompt_ids,
                n=n,
                max_tokens=max_tokens,
                sampler=sampler,
                base_cache=base_cache,
            )
            if batched_out is not None:
                mx.clear_cache()
                return batched_out

        completions: list[str] = []
        for _ in range(n):
            cloned_cache = (
                _clone_prompt_cache(base_cache)
                if (base_cache is not None and prompt_ids and len(prompt_ids) > 1)
                else None
            )
            try:
                if cloned_cache is not None and prompt_ids is not None:
                    try:
                        text = mlx_generate(
                            self.model,
                            self.tokenizer,
                            prompt=prompt_ids[-1:],
                            prompt_cache=cloned_cache,
                            max_tokens=max_tokens,
                            sampler=sampler,
                            verbose=False,
                        )
                    except TypeError:
                        # Older mlx_lm without prompt_cache kwarg
                        text = mlx_generate(
                            self.model,
                            self.tokenizer,
                            prompt=prompt,
                            max_tokens=max_tokens,
                            sampler=sampler,
                            verbose=False,
                        )
                else:
                    text = mlx_generate(
                        self.model,
                        self.tokenizer,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        sampler=sampler,
                        verbose=False,
                    )
                completions.append(text.strip())
            except (IndexError, KeyError):
                completions.append("")
            mx.clear_cache()
        return completions

    def _try_packed_multi_prompt(
        self,
        prompt_ids_list: list[list[int]],
        *,
        n_per_prompt: int,
        max_tokens: int,
        sampler: Any,
    ) -> Optional[list[list[str]]]:
        """Pack ``len(prompts) × K`` into one ``batch_generate`` with per-prompt KV reuse.

        Prefills each unique prompt prefix ``pids[:-1]`` once (``len(prompts)``
        prefills instead of ``len(prompts) * K``), clones each cache ``K`` times,
        and decodes all ``len(prompts) * K`` completions in one batched Metal pass.
        Falls back cleanly to uncached packed ``batch_generate`` if caches fail.
        """
        if not prompt_ids_list or n_per_prompt < 1:
            return None
        try:
            gen_mod = importlib.import_module("mlx_lm.generate")
        except Exception:
            return None
        batch_generate = getattr(gen_mod, "batch_generate", None)
        if batch_generate is None or not hasattr(self.tokenizer, "eos_token_ids"):
            return None

        full_batch_prompts: list[list[int]] = []
        for pids in prompt_ids_list:
            full_batch_prompts.extend([pids] * n_per_prompt)
        total = len(full_batch_prompts)

        prompt_caches: Optional[list[list[Any]]] = None
        batch_prompts: list[list[int]] = full_batch_prompts
        if self.reuse_prompt_cache and n_per_prompt > 1 and all(len(p) > 1 for p in prompt_ids_list):
            all_clones: list[list[Any]] = []
            tail_prompts: list[list[int]] = []
            cache_ok = True
            for pids in prompt_ids_list:
                base_cache = _prefill_prompt_cache(
                    self.model,
                    pids,
                    prefill_step_size=self.prefill_step_size,
                )
                if base_cache is None:
                    cache_ok = False
                    break
                for _ in range(n_per_prompt):
                    cloned = _clone_prompt_cache(base_cache)
                    if cloned is None:
                        cache_ok = False
                        break
                    all_clones.append(cloned)
                if not cache_ok:
                    break
                tail_prompts.extend([pids[-1:]] * n_per_prompt)
            if cache_ok and len(all_clones) == total:
                prompt_caches = all_clones
                batch_prompts = tail_prompts

        def _unpack(resp: Any) -> Optional[list[list[str]]]:
            texts = getattr(resp, "texts", None)
            if not isinstance(texts, list) or len(texts) != total:
                return None
            out: list[list[str]] = []
            for i in range(len(prompt_ids_list)):
                start = i * n_per_prompt
                chunk = [(t or "").strip() for t in texts[start : start + n_per_prompt]]
                out.append(chunk)
            return out

        try:
            kwargs: dict[str, Any] = {
                "max_tokens": max_tokens,
                "sampler": sampler,
                "verbose": False,
            }
            if prompt_caches is not None:
                kwargs["prompt_caches"] = prompt_caches
            resp = batch_generate(
                self.model,
                self.tokenizer,
                batch_prompts,
                **kwargs,
            )
            unpacked = _unpack(resp)
            if unpacked is not None:
                return unpacked
        except Exception:
            if prompt_caches is not None:
                try:
                    resp = batch_generate(
                        self.model,
                        self.tokenizer,
                        full_batch_prompts,
                        max_tokens=max_tokens,
                        sampler=sampler,
                        verbose=False,
                    )
                    return _unpack(resp)
                except Exception:
                    return None
        return None

    def generate_many(
        self,
        prompts: list[str],
        *,
        n_per_prompt: int,
        temperature: float,
        max_tokens: int,
    ) -> list[list[str]]:
        """Pack multi-prompt × K into one batched Metal pass when possible."""
        import mlx.core as mx
        from mlx_lm.sample_utils import make_sampler

        if not prompts:
            return []
        n_per_prompt = max(1, int(n_per_prompt))
        if len(prompts) == 1:
            return [
                self.generate(
                    prompts[0],
                    n=n_per_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            ]

        sampler = make_sampler(temp=temperature)
        encoded: list[Optional[list[int]]] = [self._encode_prompt(p) for p in prompts]
        if self.batched and all(e is not None and len(e) > 0 for e in encoded):
            packed = self._try_packed_multi_prompt(
                [list(e) for e in encoded if e is not None],  # type: ignore[arg-type]
                n_per_prompt=n_per_prompt,
                max_tokens=max_tokens,
                sampler=sampler,
            )
            if packed is not None:
                mx.clear_cache()
                return packed

        # Fallback: per-prompt generate (still uses same-prompt K batching).
        return [
            self.generate(p, n=n_per_prompt, temperature=temperature, max_tokens=max_tokens)
            for p in prompts
        ]


class OpenAICompatRolloutBackend:
    """HTTP OpenAI-compatible completions (``/v1/completions`` then chat fallback)."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        model: str = "default",
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "EMPTY"
        self.model = model
        self.timeout_s = timeout_s

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, headers=self._headers(), method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate(
        self,
        prompt: str,
        *,
        n: int,
        temperature: float,
        max_tokens: int,
    ) -> list[str]:
        try:
            out = self._post(
                "/v1/completions",
                {
                    "model": self.model,
                    "prompt": prompt,
                    "n": max(1, int(n)),
                    "temperature": float(temperature),
                    "max_tokens": int(max_tokens),
                },
            )
            choices = out.get("choices") or []
            texts = [(c.get("text") or "").strip() for c in choices]
            if texts:
                while len(texts) < n:
                    more = self._post(
                        "/v1/completions",
                        {
                            "model": self.model,
                            "prompt": prompt,
                            "n": 1,
                            "temperature": float(temperature),
                            "max_tokens": int(max_tokens),
                        },
                    )
                    texts.append(((more.get("choices") or [{}])[0].get("text") or "").strip())
                return texts[:n]
        except (urllib.error.HTTPError, urllib.error.URLError, KeyError, json.JSONDecodeError):
            pass

        texts = []
        for _ in range(n):
            try:
                out = self._post(
                    "/v1/chat/completions",
                    {
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": float(temperature),
                        "max_tokens": int(max_tokens),
                        "n": 1,
                    },
                )
                msg = ((out.get("choices") or [{}])[0].get("message") or {})
                texts.append((msg.get("content") or "").strip())
            except (urllib.error.HTTPError, urllib.error.URLError, KeyError, json.JSONDecodeError):
                texts.append("")
        return texts

    def generate_many(
        self,
        prompts: list[str],
        *,
        n_per_prompt: int,
        temperature: float,
        max_tokens: int,
    ) -> list[list[str]]:
        """Per-prompt generate (HTTP backends rarely accept heterogeneous batches)."""
        if not prompts:
            return []
        n_per_prompt = max(1, int(n_per_prompt))
        return [
            self.generate(p, n=n_per_prompt, temperature=temperature, max_tokens=max_tokens)
            for p in prompts
        ]


def generate_many(
    rollout: RolloutBackend,
    prompts: list[str],
    *,
    n_per_prompt: int,
    temperature: float,
    max_tokens: int,
) -> list[list[str]]:
    """Dispatch packed multi-prompt generation with a safe per-prompt fallback."""
    if not prompts:
        return []
    fn = getattr(rollout, "generate_many", None)
    if callable(fn):
        return list(
            fn(
                prompts,
                n_per_prompt=n_per_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
    return [
        list(
            rollout.generate(
                p, n=n_per_prompt, temperature=temperature, max_tokens=max_tokens,
            )
        )
        for p in prompts
    ]


def make_rollout_backend(
    kind: str,
    *,
    model: Any = None,
    tokenizer: Any = None,
    base_url: str = "",
    api_key: str = "",
    openai_model: str = "default",
    batched: bool = True,
    reuse_prompt_cache: bool = True,
) -> RolloutBackend:
    k = (kind or "mlx").lower().strip()
    if k in ("mlx", "local"):
        if model is None or tokenizer is None:
            raise ValueError("MLXRolloutBackend requires model and tokenizer")
        return MLXRolloutBackend(
            model,
            tokenizer,
            batched=batched,
            reuse_prompt_cache=reuse_prompt_cache,
        )
    if k in ("openai", "openai_compat", "http", "vllm"):
        if not base_url:
            raise ValueError("OpenAICompatRolloutBackend requires base_url")
        return OpenAICompatRolloutBackend(
            base_url, api_key=api_key, model=openai_model,
        )
    raise ValueError(f"unknown rollout backend: {kind!r}")


# ── DAPO-lite helpers (pure Python; tested without MLX) ───────────────────────

def asymmetric_clip_ratio(ratio: float, eps_low: float, eps_high: float) -> float:
    """Clip importance ratio into [1-eps_low, 1+eps_high] (DAPO clip-higher)."""
    lo = 1.0 - float(eps_low)
    hi = 1.0 + float(eps_high)
    if ratio < lo:
        return lo
    if ratio > hi:
        return hi
    return ratio


def rewards_are_flat(rewards: list[float], atol: float = 1e-9) -> bool:
    """True when a group has no relative signal (all rewards equal)."""
    if not rewards:
        return True
    return max(rewards) - min(rewards) <= atol


def resolve_clip_epsilons(
    clip_epsilon: float,
    clip_epsilon_low: Optional[float] = None,
    clip_epsilon_high: Optional[float] = None,
) -> tuple[float, float]:
    """Default both sides to clip_epsilon when asymmetric flags are unset."""
    low = float(clip_epsilon if clip_epsilon_low is None else clip_epsilon_low)
    high = float(clip_epsilon if clip_epsilon_high is None else clip_epsilon_high)
    return low, high
