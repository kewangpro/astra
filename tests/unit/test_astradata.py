"""Unit tests for AstraData registry + FailSlice."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from astradata.fail_slice import FailSlice, FailSliceStore
from astradata.hstu_ml1m import materialize_hstu_ml1m
from astradata.spy_daily import materialize_spy_daily
from astradata.registry import ensure_dataset, parse_ref, resolve
from astradata.splits import assert_disjoint, leave_one_out_user_split


def test_parse_ref():
    assert parse_ref("hstu_ml1m@3") == ("hstu_ml1m", 3)
    assert parse_ref("hstu_ml1m") == ("hstu_ml1m", 1)


def test_fail_slice_round_trip(tmp_path: Path):
    store = FailSliceStore(bank_root=tmp_path)
    slice_ = FailSlice(
        suite_id="routing_bare",
        suite_rev=5,
        case_ids=["a", "b", "c"],
        primary=0.72,
        mission_id="abcd1234-ffff",
        population_fingerprint="deadbeef",
    )
    path = store.write(slice_)
    loaded = store.read(path)
    assert loaded.suite_id == "routing_bare"
    assert loaded.suite_rev == 5
    assert loaded.case_ids == ["a", "b", "c"]
    assert store.focus_cases_csv() == "a,b,c"
    assert store.latest(suite_id="routing_bare") is not None


def test_routing_focus_bank(tmp_path: Path):
    handle = ensure_dataset("routing_focus", 1, data_root=tmp_path)
    assert handle.ref == "routing_focus@1"
    assert handle.content_hash
    again = resolve("routing_focus", 1, data_root=tmp_path)
    assert again.content_hash == handle.content_hash


def test_hstu_ml1m_materialize_synthetic_style(tmp_path: Path):
    """Materialize without network: write a tiny ratings.dat then freeze."""
    cache = tmp_path / "dl"
    ml = cache / "ml-1m"
    ml.mkdir(parents=True)
    # uid::iid::rating::ts — enough for min_len=3
    lines = []
    for u in range(1, 6):
        for i, item in enumerate([10, 20, 30, 40]):
            lines.append(f"{u}::{item}::5::{1000 + u * 10 + i}")
    (ml / "ratings.dat").write_text("\n".join(lines) + "\n")

    rev_root = tmp_path / "hstu_ml1m" / "1"
    meta = materialize_hstu_ml1m(rev_root, rev=1, min_len=3, download_cache=cache)
    assert meta["n_users"] == 5
    assert meta["n_items"] == 4
    assert (rev_root / "item_map.json").is_file()
    assert (rev_root / "sequences.json").is_file()

    # ensure_dataset reuses frozen hash (no re-download)
    handle = ensure_dataset(
        "hstu_ml1m", 1, data_root=tmp_path, download_cache=cache, min_len=3
    )
    assert handle.content_hash == meta["content_hash"]
    same = ensure_dataset(
        "hstu_ml1m", 1, data_root=tmp_path, download_cache=cache, min_len=3
    )
    assert same.content_hash == handle.content_hash


def test_spy_daily_materialize_from_local_csv(tmp_path: Path):
    """Freeze a tiny SPY-like CSV with no network."""
    src = tmp_path / "spy.csv"
    lines = ["Date,Close"]
    close = 100.0
    # Weekday-like daily rows covering the pinned split boundaries.
    from datetime import date, timedelta

    day = date(2019, 12, 1)
    end = date(2023, 1, 20)
    while day <= end:
        close *= 1.001
        lines.append(f"{day.isoformat()},{close:.4f}")
        day += timedelta(days=1)
    src.write_text("\n".join(lines) + "\n")

    rev_root = tmp_path / "spy_daily" / "1"
    meta = materialize_spy_daily(
        rev_root,
        rev=1,
        end_date="2023-01-20",
        train_end="2019-12-31",
        val_end="2022-12-31",
        source_path=src,
    )
    assert meta["n_rows"] > 64
    assert meta["splits"]["train"] > 0
    assert meta["splits"]["val"] > 0
    assert meta["splits"]["test"] > 0
    assert (rev_root / "series.csv").is_file()

    handle = ensure_dataset(
        "spy_daily",
        1,
        data_root=tmp_path,
        end_date="2023-01-20",
        train_end="2019-12-31",
        val_end="2022-12-31",
        source_path=src,
    )
    assert handle.content_hash == meta["content_hash"]
    again = ensure_dataset("spy_daily", 1, data_root=tmp_path, source_path=src)
    assert again.content_hash == handle.content_hash


def test_splits_disjoint():
    assert_disjoint([1, 2], [3, 4], label="ok")
    with pytest.raises(ValueError):
        assert_disjoint([1, 2], [2, 3], label="leak")
    split = leave_one_out_user_split({1: [1, 2, 3], 2: [4]})
    assert 1 in split["train"]
    assert 2 not in split["train"]  # too short


def test_pretrain_corpus_local_dir_and_jsonl(tmp_path: Path):
    src = tmp_path / "raw_docs"
    src.mkdir()
    (src / "a.md").write_text("Astra pretraining corpus document number one with enough characters to keep.\n")
    (src / "b.jsonl").write_text(
        json.dumps({"text": "Duplicate doc content that exceeds thirty-two characters easily."}) + "\n"
        + json.dumps({"text": "Duplicate doc content that exceeds thirty-two characters easily."}) + "\n"
        + json.dumps({"question": "What is 6 * 7?", "answer": "6 * 7 = 42. #### 42"}) + "\n",
        encoding="utf-8",
    )

    data_root = tmp_path / "astradata"
    handle = ensure_dataset(
        "pretrain_local", 1, data_root=data_root, source_path=src, min_chars=20,
    )
    assert handle.ref == "pretrain_local@1"
    assert handle.meta["kind"] == "pretrain_corpus"
    assert handle.meta["n_docs"] == 3  # deduped
    corpus = handle.path("corpus.jsonl")
    rows = [json.loads(ln) for ln in corpus.read_text().splitlines() if ln.strip()]
    assert len(rows) == 3
    assert any("Problem: What is 6 * 7?" in r["text"] for r in rows)

    # Re-calling reuses frozen hash without re-reading deleted source.
    again = ensure_dataset("pretrain_local", 1, data_root=data_root)
    assert again.content_hash == handle.content_hash


def test_pretrain_corpus_hf_gsm8k_and_wikitext_with_stub_fetcher(tmp_path: Path):
    def fake_gsm8k(url: str) -> dict:
        assert "openai%2Fgsm8k" in url or "openai/gsm8k" in url
        return {
            "rows": [
                {"row": {"question": "If x + 3 = 10, find x.", "answer": "Subtract 3 from both sides: x = 7. #### 7"}},
                {"row": {"question": "Compute 12 + 15.", "answer": "12 + 15 = 27. #### 27"}},
            ]
        }

    h1 = ensure_dataset("rpt_gsm8k", 1, data_root=tmp_path, max_docs=2, fetcher=fake_gsm8k)
    assert h1.meta["n_docs"] == 2
    lines = [json.loads(ln) for ln in h1.path("corpus.jsonl").read_text().splitlines()]
    assert lines[0]["text"].startswith("Problem: If x + 3 = 10")

    def fake_wiki(url: str) -> dict:
        assert "wikitext" in url
        return {
            "rows": [
                {"row": {"text": "= Alpha Article ="}},
                {"row": {"text": "This is the first encyclopedia paragraph with plenty of words to exceed eighty characters easily."}},
                {"row": {"text": "= Beta Article ="}},
                {"row": {"text": "This is the second encyclopedia paragraph also exceeding eighty characters for CPT training."}},
            ]
        }

    h2 = ensure_dataset("cpt_wikitext", 1, data_root=tmp_path, max_docs=2, fetcher=fake_wiki)
    assert h2.meta["n_docs"] == 2
    wiki_lines = [json.loads(ln) for ln in h2.path("corpus.jsonl").read_text().splitlines()]
    assert wiki_lines[0]["text"].startswith("= Alpha Article =")
    assert wiki_lines[1]["text"].startswith("= Beta Article =")
