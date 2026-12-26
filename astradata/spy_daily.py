"""SPY daily series materializer for ``spy_daily@rev``."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Rev 1 is pinned so a later download cannot silently extend the series.
END_DATE_V1 = "2026-12-24"
TRAIN_END_V1 = "2019-12-31"
VAL_END_V1 = "2022-12-31"
# Yahoo chart API, public and keyless. period2 is the day after END_DATE_V1.
YAHOO_CHART_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/SPY"
    "?period1=728317800&period2=1798243200&interval=1d"
)


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_yahoo(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "spy_yahoo.csv"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(YAHOO_CHART_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    result = (payload.get("chart") or {}).get("result") or []
    if not result:
        raise ValueError("Yahoo chart response had no SPY result")
    block = result[0]
    stamps = block.get("timestamp") or []
    indicators = block.get("indicators") or {}
    adj = ((indicators.get("adjclose") or [{}])[0] or {}).get("adjclose")
    closes = adj or ((indicators.get("quote") or [{}])[0] or {}).get("close") or []
    if len(stamps) != len(closes) or not stamps:
        raise ValueError("Yahoo chart timestamps and closes are misaligned")

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Date", "Close"])
    for stamp, close in zip(stamps, closes):
        if close is None:
            continue
        date = dt.datetime.fromtimestamp(int(stamp), dt.timezone.utc).date().isoformat()
        writer.writerow([date, f"{float(close):.6f}"])
    dest.write_text(buf.getvalue(), encoding="utf-8")
    return dest


def parse_close_csv(path: Path, *, end_date: str) -> List[Tuple[str, float]]:
    """Return sorted ``(date, close)`` rows on or before ``end_date``."""
    rows: List[Tuple[str, float]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"empty CSV: {path}")
        fields = {name.strip().lower(): name for name in reader.fieldnames}
        date_key = fields.get("date")
        close_key = fields.get("close")
        if not date_key or not close_key:
            raise ValueError(f"CSV {path} needs Date and Close columns")
        for raw in reader:
            date = str(raw.get(date_key) or "").strip()
            close_s = str(raw.get(close_key) or "").strip()
            if not date or not close_s or date > end_date:
                continue
            close = float(close_s)
            if close <= 0:
                continue
            rows.append((date, close))
    rows.sort(key=lambda item: item[0])
    # Drop duplicate dates, keeping the last print.
    dedup: Dict[str, float] = {}
    for date, close in rows:
        dedup[date] = close
    return [(date, dedup[date]) for date in sorted(dedup)]


def closes_to_returns(closes: List[Tuple[str, float]]) -> List[Tuple[str, float, float]]:
    """``(date, close, log_return)`` starting at the second close."""
    out: List[Tuple[str, float, float]] = []
    for i in range(1, len(closes)):
        prev = closes[i - 1][1]
        date, close = closes[i]
        out.append((date, close, math.log(close / prev)))
    return out


def split_for_date(date: str, *, train_end: str, val_end: str) -> str:
    if date <= train_end:
        return "train"
    if date <= val_end:
        return "val"
    return "test"


def materialize_spy_daily(
    rev_root: Path,
    *,
    rev: int,
    end_date: str = END_DATE_V1,
    train_end: str = TRAIN_END_V1,
    val_end: str = VAL_END_V1,
    download_cache: Optional[Path] = None,
    source_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Freeze SPY closes and log returns under ``rev_root``."""
    rev_root.mkdir(parents=True, exist_ok=True)
    if source_path is not None:
        csv_path = Path(source_path)
    else:
        cache = Path(download_cache) if download_cache is not None else (rev_root / "_download")
        csv_path = _download_yahoo(cache)

    closes = parse_close_csv(csv_path, end_date=end_date)
    series = closes_to_returns(closes)
    if len(series) < 64:
        raise ValueError(f"spy_daily@{rev} needs at least 64 return rows, got {len(series)}")

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["date", "close", "log_return", "split"])
    counts = {"train": 0, "val": 0, "test": 0}
    for date, close, ret in series:
        split = split_for_date(date, train_end=train_end, val_end=val_end)
        counts[split] += 1
        writer.writerow([date, f"{close:.6f}", f"{ret:.10f}", split])
    if min(counts.values()) < 1:
        raise ValueError(f"spy_daily@{rev} split is empty: {counts}")

    series_bytes = buf.getvalue().encode("utf-8")
    series_path = rev_root / "series.csv"
    series_path.write_bytes(series_bytes)

    return {
        "dataset_id": "spy_daily",
        "rev": rev,
        "content_hash": _hash_bytes(series_bytes),
        "n_rows": len(series),
        "end_date": end_date,
        "train_end": train_end,
        "val_end": val_end,
        "splits": counts,
        "series": "series.csv",
        "source": "yahoo:SPY" if source_path is None else str(source_path),
    }


def load_frozen_series(handle_root: Path) -> List[Dict[str, Any]]:
    """Load frozen ``series.csv`` rows."""
    path = Path(handle_root) / "series.csv"
    rows: List[Dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            rows.append(
                {
                    "date": raw["date"],
                    "close": float(raw["close"]),
                    "log_return": float(raw["log_return"]),
                    "split": raw["split"],
                }
            )
    if not rows:
        raise ValueError(f"empty frozen series: {path}")
    return rows
