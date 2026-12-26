"""
Minimal from-scratch LSTM next-day return forecaster.

Trains a small LSTM on a frozen daily series (default ``spy_daily@1``) to
predict the next log return from a lookback window. Chronological splits
only; the scaler is fit on the train slice.

Prints ``MAE:``, ``Naive MAE:``, and ``MAE ratio:`` for Astra's log scrapers.
This is a forecasting demo, not a trading system.
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class LSTMForecaster(nn.Module):
    """LSTM over a univariate return window, then a linear next-return head."""

    def __init__(self, hidden_size: int = 64, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=self.hidden_size,
            num_layers=self.n_layers,
            batch_first=True,
            dropout=self.dropout if self.n_layers > 1 else 0.0,
        )
        self.head = nn.Linear(self.hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, 1)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class ReturnWindowDataset(Dataset):
    """Lookback windows whose target date falls in ``split``."""

    def __init__(
        self,
        rows: Sequence[Dict[str, Any]],
        lookback: int,
        split: str,
        mean: float,
        std: float,
    ) -> None:
        self.lookback = int(lookback)
        self.mean = float(mean)
        self.std = float(std) if float(std) > 1e-12 else 1.0
        rets = [float(r["log_return"]) for r in rows]
        splits = [str(r["split"]) for r in rows]
        self.samples: List[Tuple[List[float], float, float]] = []
        for i in range(self.lookback, len(rows)):
            if splits[i] != split:
                continue
            window = rets[i - self.lookback : i]
            target = rets[i]
            naive = rets[i - 1]
            self.samples.append((window, target, naive))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        window, target, naive = self.samples[idx]
        scaled = [(v - self.mean) / self.std for v in window]
        x = torch.tensor(scaled, dtype=torch.float32).unsqueeze(-1)
        y = torch.tensor((target - self.mean) / self.std, dtype=torch.float32)
        return x, y, torch.tensor(target, dtype=torch.float32), torch.tensor(naive, dtype=torch.float32)


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fit_scaler(rows: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
    train = [float(r["log_return"]) for r in rows if r["split"] == "train"]
    if not train:
        raise ValueError("train split is empty")
    mean = sum(train) / len(train)
    var = sum((v - mean) ** 2 for v in train) / max(len(train), 1)
    std = math.sqrt(var) if var > 0 else 1.0
    return mean, std


@torch.no_grad()
def evaluate_mae(
    model: LSTMForecaster,
    loader: DataLoader,
    device: torch.device,
    std: float,
) -> Dict[str, float]:
    model.eval()
    abs_err = 0.0
    sq_err = 0.0
    naive_abs = 0.0
    zero_abs = 0.0
    direction_hits = 0
    n = 0
    scale = float(std) if float(std) > 1e-12 else 1.0
    for batch in loader:
        x, _y_scaled, y_raw, naive = batch
        x = x.to(device)
        pred_scaled = model(x).cpu()
        pred_raw = pred_scaled * scale + loader.dataset.mean  # type: ignore[attr-defined]
        y = y_raw
        err = pred_raw - y
        abs_err += float(err.abs().sum().item())
        sq_err += float((err ** 2).sum().item())
        naive_abs += float((naive - y).abs().sum().item())
        zero_abs += float(y.abs().sum().item())
        direction_hits += int(((pred_raw >= 0) == (y >= 0)).sum().item())
        n += int(y.numel())
    n = max(n, 1)
    mae = abs_err / n
    naive_mae = naive_abs / n
    return {
        "mae": mae,
        "naive_mae": naive_mae,
        "mae_ratio": mae / naive_mae if naive_mae > 0 else float("inf"),
        "rmse": math.sqrt(sq_err / n),
        "directional_acc": direction_hits / n,
        "zero_mae": zero_abs / n,
        "n_test": float(n),
    }


def _synthetic_rows(n: int = 400, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    close = 100.0
    for i in range(n):
        ret = rng.gauss(0.0003, 0.01)
        close *= math.exp(ret)
        if i < int(n * 0.7):
            split = "train"
        elif i < int(n * 0.85):
            split = "val"
        else:
            split = "test"
        rows.append(
            {
                "date": f"2000-01-{(i % 28) + 1:02d}",
                "close": close,
                "log_return": ret,
                "split": split,
            }
        )
    return rows


def load_series(
    data_dir: Path,
    *,
    dataset_id: str = "spy_daily",
    dataset_rev: int = 1,
) -> List[Dict[str, Any]]:
    from astradata.registry import ensure_dataset
    from astradata.spy_daily import load_frozen_series

    data_root = Path(data_dir)
    if data_root.name.isdigit() and data_root.parent.name == dataset_id:
        astradata_root = data_root.parent.parent
    elif data_root.name == dataset_id:
        astradata_root = data_root.parent
    else:
        astradata_root = Path("data/astradata")

    handle = ensure_dataset(dataset_id, dataset_rev, data_root=astradata_root)
    return load_frozen_series(handle.root)


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _device()
    print(f"device={device}", flush=True)

    if args.synthetic:
        rows = _synthetic_rows(n=args.synthetic_rows, seed=args.seed)
    else:
        rows = load_series(
            Path(args.data_dir),
            dataset_id=args.dataset_id,
            dataset_rev=args.dataset_rev,
        )
    print(f"rows={len(rows)}", flush=True)

    mean, std = fit_scaler(rows)
    train_ds = ReturnWindowDataset(rows, args.lookback, "train", mean, std)
    val_ds = ReturnWindowDataset(rows, args.lookback, "val", mean, std)
    test_ds = ReturnWindowDataset(rows, args.lookback, "test", mean, std)
    if min(len(train_ds), len(val_ds), len(test_ds)) < 1:
        raise ValueError(
            f"empty window split train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}"
        )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = LSTMForecaster(
        hidden_size=args.hidden_size,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_blob: Optional[Dict[str, Any]] = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, steps = 0.0, 0
        for x, y_scaled, _y_raw, _naive in train_loader:
            x, y_scaled = x.to(device), y_scaled.to(device)
            pred = model(x)
            loss = loss_fn(pred, y_scaled)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            steps += 1
        avg_loss = total_loss / max(steps, 1)
        val_metrics = evaluate_mae(model, val_loader, device, std)
        print(
            f"epoch {epoch}/{args.epochs} loss={avg_loss:.6f} "
            f"MAE: {val_metrics['mae']:.6f} Naive MAE: {val_metrics['naive_mae']:.6f} "
            f"MAE ratio: {val_metrics['mae_ratio']:.4f}",
            flush=True,
        )
        test_metrics = evaluate_mae(model, test_loader, device, std)
        blob = {
            "model": model.state_dict(),
            "scaler_mean": mean,
            "scaler_std": std,
            "dataset_id": getattr(args, "dataset_id", "spy_daily"),
            "dataset_rev": getattr(args, "dataset_rev", 1),
            "args": vars(args),
            "val_mae": val_metrics["mae"],
            **test_metrics,
        }
        torch.save(blob, out_dir / "last.pt")
        if val_metrics["mae"] < best_val:
            best_val = val_metrics["mae"]
            best_blob = blob
            torch.save(blob, out_dir / "best.pt")
            print(f"saved best checkpoint val_mae={best_val:.6f}", flush=True)

    if best_blob is None:
        raise RuntimeError("training produced no checkpoint")
    print(f"MAE: {best_blob['mae']:.6f}", flush=True)
    print(f"Naive MAE: {best_blob['naive_mae']:.6f}", flush=True)
    print(f"MAE ratio: {best_blob['mae_ratio']:.4f}", flush=True)
    print(f"done best_mae={best_blob['mae']:.6f}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a small LSTM next-day return forecaster")
    p.add_argument("--data-dir", default="data/astradata/spy_daily/1")
    p.add_argument("--dataset-id", default="spy_daily")
    p.add_argument("--dataset-rev", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--lookback", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--synthetic-rows", type=int, default=400)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
