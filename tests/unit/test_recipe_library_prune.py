"""Unit tests for recipe search-index orphan prune."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from backend.services.recipe_library import prune_orphan_index


def test_prune_orphan_index_deletes_ids_not_in_db():
    col = MagicMock()
    col.get.return_value = {"ids": ["alive", "ghost-train-rl", "ghost-ml"]}
    with patch("backend.services.recipe_library._get_collection", return_value=col):
        n = prune_orphan_index({"alive"})
    assert n == 2
    col.delete.assert_called_once()
    stale = set(col.delete.call_args.kwargs["ids"])
    assert stale == {"ghost-train-rl", "ghost-ml"}


def test_prune_orphan_index_noop_when_in_sync():
    col = MagicMock()
    col.get.return_value = {"ids": ["a", "b"]}
    with patch("backend.services.recipe_library._get_collection", return_value=col):
        n = prune_orphan_index({"a", "b"})
    assert n == 0
    col.delete.assert_not_called()


def test_prune_orphan_index_clears_all_when_db_empty():
    col = MagicMock()
    col.get.return_value = {"ids": ["train_rl_v1", "train_ml_v1"]}
    with patch("backend.services.recipe_library._get_collection", return_value=col):
        n = prune_orphan_index(set())
    assert n == 2
    col.delete.assert_called_once()


def test_embedding_loaders_prefer_local_cache_and_latch_failure(monkeypatch):
    import pytest
    from backend.services import recipe_library, vector_memory

    for mod in (vector_memory, recipe_library):
        monkeypatch.setattr(mod, "_model", None)
        monkeypatch.setattr(mod, "_model_load_failed", False)
        calls = []

        def fake_st(name, device="cpu", **kw):
            calls.append(kw)
            return f"cached:{name}"

        monkeypatch.setattr(mod, "SentenceTransformer", fake_st)
        assert mod._get_embedding_model() == "cached:all-MiniLM-L6-v2"
        assert calls == [{"local_files_only": True}]

        # If both local cache and fallback fail, later calls fail fast without re-probing.
        monkeypatch.setattr(mod, "_model", None)
        monkeypatch.setattr(mod, "_model_load_failed", False)
        fail_calls = []

        def broken_st(name, device="cpu", **kw):
            fail_calls.append(kw)
            raise OSError("offline")

        monkeypatch.setattr(mod, "SentenceTransformer", broken_st)
        with pytest.raises(OSError):
            mod._get_embedding_model()
        assert len(fail_calls) == 2
        with pytest.raises(RuntimeError):
            mod._get_embedding_model()
        assert len(fail_calls) == 2


async def test_canned_wrapper_skips_vector_memory_lesson_query(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from backend.agent.code_generator import CodeGenerator

    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.sandbox_host", "mac-mini.local")
    gen = CodeGenerator(AsyncMock())
    with patch.object(CodeGenerator, "_query_lessons", side_effect=AssertionError("should not query")):
        await gen.generate_training_script(
            "mission-sft-fast",
            {
                "task_type": "sft",
                "target_metric": {"eval_loss": 1.2},
                "hyperparameters": {
                    "base_model": "mlx-community/Llama-3.2-1B-Instruct-4bit",
                    "dataset_path": "data/datasets/train.jsonl",
                },
            },
        )

