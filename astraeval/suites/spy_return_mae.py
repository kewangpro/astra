"""Authoritative held-out MAE suite for SPY LSTM checkpoints."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from astraeval.protocol import SuiteResult

# Ceiling is the worst allowed target (lower is better). Matches the recipe.
# Frozen-split measurement (spy_daily@1 test, 2026-12-26): mae 0.006716,
# naive last-value mae 0.009818, mae_ratio 0.684, zero-return mae 0.006748.
_CEILING_V1 = {"mae": 0.012, "mae_ratio": 1.20}


class SpyReturnMaeSuite:
    suite_id = "spy_return_mae"
    suite_rev = 1
    primary_metric = "mae"
    ceiling: Dict[str, float] = dict(_CEILING_V1)

    def __init__(self, suite_rev: int = 1) -> None:
        self.suite_rev = int(suite_rev)
        if self.suite_rev == 1:
            self.ceiling = dict(_CEILING_V1)

    def run(self, ckpt: Any, **kwargs: Any) -> SuiteResult:
        """Score an LSTM checkpoint.

        ``ckpt`` may be:
        - path to ``best.pt`` / ``last.pt``
        - dict already containing ``mae``
        - float primary (tests)
        """
        primary: Optional[float] = None
        diagnostics: Dict[str, Any] = {}

        if isinstance(ckpt, (int, float)):
            primary = float(ckpt)
        elif isinstance(ckpt, dict) and "mae" in ckpt:
            primary = float(ckpt["mae"])
            diagnostics = {
                k: ckpt[k]
                for k in ("mae_ratio", "naive_mae", "rmse", "directional_acc", "zero_mae", "n_test")
                if k in ckpt
            }
        else:
            path = Path(str(ckpt))
            if path.is_dir():
                for name in ("best.pt", "last.pt"):
                    cand = path / name
                    if cand.is_file():
                        path = cand
                        break
            if path.is_file() and path.suffix == ".pt":
                primary, diagnostics = self._score_pt(path, **kwargs)
            elif path.is_file():
                import json

                data = json.loads(path.read_text())
                primary = float(data["mae"])
                diagnostics = {k: data[k] for k in data if k != "mae"}

        if primary is None or math.isnan(primary):
            raise ValueError(f"SpyReturnMaeSuite could not score ckpt={ckpt!r}")

        return SuiteResult(
            primary=float(primary),
            primary_metric=self.primary_metric,
            case_ids=[],
            diagnostics=diagnostics,
            population_fingerprint=f"spy_return_mae@r{self.suite_rev}",
            suite_id=self.suite_id,
            suite_rev=self.suite_rev,
        )

    def _score_pt(self, path: Path, **kwargs: Any) -> Tuple[float, Dict[str, Any]]:
        import torch

        blob = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(blob, dict) and "mae" in blob:
            diagnostics = {
                k: blob[k]
                for k in ("mae_ratio", "naive_mae", "rmse", "directional_acc", "zero_mae", "n_test")
                if k in blob
            }
            return float(blob["mae"]), diagnostics

        data_root = kwargs.get("dataset_root")
        if data_root is None or "model" not in blob:
            raise ValueError(f"checkpoint {path} has no mae and no re-eval context")

        from astradata.spy_daily import load_frozen_series
        from backend.trainers.lstm_train import ReturnWindowDataset, evaluate_mae, LSTMForecaster
        from torch.utils.data import DataLoader

        rows = load_frozen_series(Path(data_root))
        args = blob.get("args") or {}
        lookback = int(args.get("lookback", 32))
        mean = float(blob["scaler_mean"])
        std = float(blob["scaler_std"])
        model = LSTMForecaster(
            hidden_size=int(args.get("hidden_size", 64)),
            n_layers=int(args.get("n_layers", 2)),
            dropout=float(args.get("dropout", 0.1)),
        )
        model.load_state_dict(blob["model"])
        test_ds = ReturnWindowDataset(rows, lookback, "test", mean, std)
        loader = DataLoader(test_ds, batch_size=256, shuffle=False)
        metrics = evaluate_mae(model, loader, torch.device("cpu"), std)
        return float(metrics["mae"]), metrics
