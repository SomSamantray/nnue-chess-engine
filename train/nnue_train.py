"""From-scratch PyTorch/CUDA NNUE trainer with deterministic Colab T4/L4 presets.

Features:
  - Deterministic hardware presets (`t4`, `l4`, `smoke`, `auto`) sized to converge
    within an 8-9 hour Colab T4 wall-clock budget (faster on L4).
  - WDL + centipawn sigmoid-blended MSE loss.
  - Safe `weights_only=True` checkpoint saving and resuming (opt-in Drive mirror).
  - Automatic quantized `.nnue` export with CRC32 checksum.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from dataset import WbinBatchDataset
from export_nnue import export_quantized_nnue
from model import NNUE_SCALE, PerspectiveNNUE


@dataclass(frozen=True)
class HardwarePreset:
    name: str
    batch_size: int
    amp_dtype: str  # "float16", "bfloat16", "none"
    num_workers: int
    epochs: int
    lr: float
    min_lr: float
    weight_decay: float
    wdl_lambda: float
    max_wall_hours: float


PRESETS: Dict[str, HardwarePreset] = {
    "t4": HardwarePreset(
        name="t4",
        batch_size=16384,
        amp_dtype="float16",
        num_workers=2,
        epochs=40,
        lr=1.0e-3,
        min_lr=1.0e-5,
        weight_decay=1.0e-6,
        wdl_lambda=0.25,
        max_wall_hours=8.5,
    ),
    "l4": HardwarePreset(
        name="l4",
        batch_size=32768,
        amp_dtype="bfloat16",
        num_workers=6,
        epochs=40,
        lr=1.5e-3,
        min_lr=1.5e-5,
        weight_decay=1.0e-6,
        wdl_lambda=0.25,
        max_wall_hours=8.5,
    ),
    "smoke": HardwarePreset(
        name="smoke",
        batch_size=512,
        amp_dtype="none",
        num_workers=0,
        epochs=2,
        lr=2.0e-3,
        min_lr=1.0e-4,
        weight_decay=0.0,
        wdl_lambda=0.25,
        max_wall_hours=0.25,
    ),
}


def select_preset(preset_name: str, device: torch.device) -> HardwarePreset:
    if preset_name != "auto":
        return PRESETS[preset_name]
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device).lower()
        if "l4" in gpu_name or "a100" in gpu_name or "h100" in gpu_name:
            return PRESETS["l4"]
        return PRESETS["t4"]
    return PRESETS["smoke"]


def compute_loss(
    logits: torch.Tensor,
    scores_cp: torch.Tensor,
    wdl: torch.Tensor,
    wdl_lambda: float,
) -> torch.Tensor:
    pred_wdl = torch.sigmoid(logits)
    eval_wdl = torch.sigmoid(scores_cp / float(NNUE_SCALE))
    target_wdl = wdl_lambda * wdl + (1.0 - wdl_lambda) * eval_wdl
    return torch.mean((pred_wdl - target_wdl).square())


def save_safe_checkpoint(
    path: Path,
    model: PerspectiveNNUE,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    drive_mirror_dir: Optional[Path] = None,
) -> None:
    """Save weights and optimizer tensors strictly as primitive/tensor dict (safe for weights_only=True)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    if drive_mirror_dir is not None:
        drive_mirror_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, drive_mirror_dir / path.name)


def load_safe_checkpoint(
    path: Path,
    model: PerspectiveNNUE,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, float]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    return int(ckpt["epoch"]), float(ckpt["best_val_loss"])


def split_shards(shard_dir: Path, val_fraction: float = 0.05) -> tuple[List[Path], List[Path]]:
    shards = sorted(shard_dir.glob("*.wbin"))
    if not shards:
        raise FileNotFoundError(f"No .wbin shards found in {shard_dir}")
    if len(shards) == 1:
        return shards, shards
    val_count = max(1, int(round(len(shards) * val_fraction)))
    return shards[:-val_count], shards[-val_count:]


@torch.no_grad()
def evaluate_validation(
    model: PerspectiveNNUE,
    val_loader: DataLoader,
    device: torch.device,
    wdl_lambda: float,
) -> float:
    model.eval()
    loss_sum = 0.0
    batches = 0
    for us_idx, th_idx, offsets, scores, wdl in val_loader:
        us_idx = us_idx.to(device, non_blocking=True)
        th_idx = th_idx.to(device, non_blocking=True)
        offsets = offsets.to(device, non_blocking=True)
        scores = scores.to(device, non_blocking=True)
        wdl = wdl.to(device, non_blocking=True)
        logits = model(us_idx, th_idx, offsets)
        loss_sum += float(compute_loss(logits, scores, wdl, wdl_lambda).item())
        batches += 1
    return loss_sum / max(1, batches)


def train_nnue(
    shard_dir: Path,
    output_dir: Path,
    preset_name: str = "auto",
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    max_wall_hours_override: Optional[float] = None,
    resume_checkpoint: Optional[Path] = None,
    drive_mirror_dir: Optional[Path] = None,
    seed: int = 20261207,
) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preset = select_preset(preset_name, device)

    epochs = epochs_override if epochs_override is not None else preset.epochs
    batch_size = batch_size_override if batch_size_override is not None else preset.batch_size
    max_wall_secs = (
        (max_wall_hours_override if max_wall_hours_override is not None else preset.max_wall_hours)
        * 3600.0
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_shards, val_shards = split_shards(shard_dir)

    train_ds = WbinBatchDataset(train_shards, batch_size=batch_size, shuffle=True, seed=seed)
    val_ds = WbinBatchDataset(val_shards, batch_size=batch_size, shuffle=False, seed=seed)

    pin = device.type == "cuda"
    cpu_count = os.cpu_count() or 2
    workers = min(max(preset.num_workers, cpu_count - 1), 8) if device.type == "cuda" else 0
    loader_kwargs = {
        "batch_size": None,
        "num_workers": workers,
        "pin_memory": pin,
    }
    if workers > 0:
        loader_kwargs["prefetch_factor"] = 4
    train_loader = DataLoader(train_ds, **loader_kwargs)
    val_loader = DataLoader(
        val_ds,
        batch_size=None,
        num_workers=0,
        pin_memory=pin,
    )

    model = PerspectiveNNUE().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=preset.lr, weight_decay=preset.weight_decay)

    start_epoch = 0
    best_val_loss = float("inf")
    if resume_checkpoint is not None and resume_checkpoint.exists():
        last_epoch, best_val_loss = load_safe_checkpoint(resume_checkpoint, model, optimizer, device)
        start_epoch = last_epoch + 1

    use_amp = device.type == "cuda" and preset.amp_dtype in ("float16", "bfloat16")
    amp_dtype = torch.bfloat16 if preset.amp_dtype == "bfloat16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_time = time.monotonic()
    metrics_log = []
    best_nnue_path = output_dir / "best.nnue"
    latest_ckpt_path = output_dir / "latest_checkpoint.pt"

    for epoch in range(start_epoch, epochs):
        if (time.monotonic() - start_time) >= max_wall_secs:
            break

        # Cosine learning rate schedule
        progress = epoch / max(1, epochs - 1) if epochs > 1 else 0.0
        lr = preset.min_lr + 0.5 * (preset.lr - preset.min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        train_ds.set_epoch(epoch)
        model.train()
        ep_loss = 0.0
        ep_batches = 0
        ep_positions = 0
        ep_start = time.monotonic()

        for us_idx, th_idx, offsets, scores, wdl in train_loader:
            us_idx = us_idx.to(device, non_blocking=pin)
            th_idx = th_idx.to(device, non_blocking=pin)
            offsets = offsets.to(device, non_blocking=pin)
            scores = scores.to(device, non_blocking=pin)
            wdl = wdl.to(device, non_blocking=pin)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(us_idx, th_idx, offsets)
                loss = compute_loss(logits, scores, wdl, preset.wdl_lambda)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            model.clamp_weights_for_quantization()

            ep_loss += float(loss.item())
            ep_batches += 1
            ep_positions += int(offsets.numel())

            if (time.monotonic() - start_time) >= max_wall_secs:
                break

        train_loss = ep_loss / max(1, ep_batches)
        val_loss = evaluate_validation(model, val_loader, device, preset.wdl_lambda)
        ep_secs = max(1e-6, time.monotonic() - ep_start)
        pos_per_sec = ep_positions / ep_secs

        entry = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "positions": ep_positions,
            "pos_per_sec": round(pos_per_sec, 1),
            "elapsed_secs": round(time.monotonic() - start_time, 1),
        }
        metrics_log.append(entry)
        print(
            f"[Epoch {epoch + 1}/{epochs}] train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
            f"lr={lr:.2e} speed={pos_per_sec:,.0f} pos/s elapsed={entry['elapsed_secs']}s",
            flush=True,
        )

        save_safe_checkpoint(latest_ckpt_path, model, optimizer, epoch, min(best_val_loss, val_loss), drive_mirror_dir)
        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            export_quantized_nnue(model, best_nnue_path)
            if drive_mirror_dir is not None:
                shutil.copy2(best_nnue_path, drive_mirror_dir / best_nnue_path.name)

    if not best_nnue_path.exists():
        export_quantized_nnue(model, best_nnue_path)

    summary = {
        "preset": asdict(preset),
        "device": str(device),
        "epochs_completed": len(metrics_log),
        "best_val_loss": best_val_loss,
        "nnue_path": str(best_nnue_path),
        "checkpoint_path": str(latest_ckpt_path),
        "history": metrics_log,
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Perspective (768->512)x2->1 SCReLU NNUE.")
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--preset", choices=["auto", "t4", "l4", "smoke"], default="auto")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-wall-hours", type=float, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--drive-mirror-dir", type=Path, default=None)
    args = ap.parse_args()

    summary = train_nnue(
        shard_dir=args.shard_dir,
        output_dir=args.output_dir,
        preset_name=args.preset,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        max_wall_hours_override=args.max_wall_hours,
        resume_checkpoint=args.resume,
        drive_mirror_dir=args.drive_mirror_dir,
    )
    print(f"Training complete. Exported quantized NNUE to {summary['nnue_path']}")


if __name__ == "__main__":
    main()
