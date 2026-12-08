"""Training loop for the R3 corner model (CUDA only)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from rectify.r3.dataset import CornerDataset, FixedViewsDataset, load_records
from rectify.r3.labels import CANVAS_H, CANVAS_W, HM_STRIDE
from rectify.r3.model import CornerNet, focal_bce, soft_argmax


def cells_to_px(coords: torch.Tensor) -> torch.Tensor:
    """Soft-argmax cell coords (B,K,2) -> canvas pixel coords (B,K,2)."""
    return (coords + 0.5) * HM_STRIDE - 0.5


def corner_l2_px(pred_px: torch.Tensor, gt_px: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(pred_px - gt_px, dim=-1).mean(dim=-1)  # (B,)


def make_val_records(records: dict, val_scenes: list[str]) -> list[dict]:
    return [r for r in records["train"] if r["scene"] in val_scenes]


def run_epoch(model, loader, device, optimizer=None, scaler=None, coord_weight=2.0):
    training = optimizer is not None
    model.train(training)
    total_loss, total_px, n = 0.0, 0.0, 0
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        hm = batch["heatmaps"].to(device, non_blocking=True)
        gt = batch["corners"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            logits = model(img)
            coords, peak = soft_argmax(logits.float())
            pred_px = cells_to_px(coords)
            gt_px = gt * torch.tensor([CANVAS_W, CANVAS_H], device=device)
            loss = focal_bce(logits.float(), hm)
            loss = loss + coord_weight * torch.nn.functional.l1_loss(
                coords / torch.tensor([logits.shape[-1], logits.shape[-2]], device=device), gt)
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += float(loss.detach())
        total_px += float(corner_l2_px(pred_px.detach(), gt_px).sum())
        n += img.shape[0]
    return total_loss / max(len(loader), 1), total_px / max(n, 1)


def main(cfg: dict) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用；按约定不做 CPU 训练")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))

    records = load_records(C.RESULTS / "r3_labels.json")
    val_records = make_val_records(records, cfg["val_scenes"])
    train_records = [r for r in records["train"]
                     if r["scene"] not in cfg["val_scenes"] and r["trainable"]]
    train_ds = CornerDataset(train_records, seed=cfg["seed"])
    val_ds = FixedViewsDataset(val_records, views=cfg["val_views"], seed=cfg["seed"] + 777)
    print(f"train frames={len(train_ds)}  val frames={len(val_ds.records)} "
          f"({len(val_ds)} fixed views)")

    train_loader = DataLoader(train_ds, batch_size=cfg["batch"], shuffle=True,
                              num_workers=0, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch"], shuffle=False,
                            num_workers=0, pin_memory=True)

    model = CornerNet(pretrained=cfg["pretrained"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"],
                                                           eta_min=cfg["lr"] * 0.02)
    scaler = torch.amp.GradScaler("cuda")

    out_dir = Path(cfg["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        train_ds.epoch = epoch
        te = time.time()
        tr_loss, tr_px = run_epoch(model, train_loader, device, optimizer, scaler)
        va_loss, va_px = run_epoch(model, val_loader, device)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": round(tr_loss, 4),
               "train_px": round(tr_px, 3), "val_loss": round(va_loss, 4),
               "val_px": round(va_px, 3),
               "lr": round(optimizer.param_groups[0]["lr"], 6),
               "sec": round(time.time() - te, 1)}
        history.append(row)
        print(f"[{epoch:03d}/{cfg['epochs']}] train_loss={tr_loss:.4f} "
              f"train_px={tr_px:.2f} | val_loss={va_loss:.4f} val_px={va_px:.2f} "
              f"| lr={row['lr']:.2e} | {row['sec']}s")
        (C.RESULTS / "r3_history.json").write_text(
            json.dumps({"config": cfg, "history": history}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        ckpt = {"model": model.state_dict(), "epoch": epoch, "val_px": va_px,
                "config": cfg}
        torch.save(ckpt, out_dir / "last.pt")
        if va_px < best:
            best = va_px
            torch.save(ckpt, out_dir / "best.pt")
    print(f"done in {(time.time() - t0) / 60:.1f} min; best val median = {best:.2f} px")
