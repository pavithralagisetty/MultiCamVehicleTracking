"""Re-ID training loop on VeRi-776 (cross entropy + batch-hard triplet, PK batches)."""

from __future__ import annotations

import csv
import logging
import time
from pathlib import Path
from typing import Any

import torch

from mcvt.data.veri import VeriDataset, load_split, relabel
from mcvt.reid.losses import reid_loss
from mcvt.reid.model import ReIDNet, build_transforms
from mcvt.reid.sampler import PKSampler

log = logging.getLogger(__name__)


def make_train_loader(veri_root: Path, rcfg: dict[str, Any], seed: int, max_ids: int | None = None):
    items = load_split(veri_root, "train")
    if max_ids:  # small subset for smoke runs
        keep = sorted({it.vid for it in items})[:max_ids]
        items = [it for it in items if it.vid in set(keep)]
    label_map = relabel(items)
    ds = VeriDataset(items, build_transforms(tuple(rcfg["image_size"]), train=True), label_map)
    sampler = PKSampler(ds.labels, rcfg["p"], rcfg["k"], seed)
    loader = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=rcfg["num_workers"],
                                         persistent_workers=rcfg["num_workers"] > 0)
    return loader, len(label_map)


def train(cfg: dict[str, Any], out_dir: Path, max_steps: int | None = None,
          max_ids: int | None = None) -> Path:
    rcfg = cfg["reid"]
    device = torch.device(cfg["device"])
    loader, n_classes = make_train_loader(cfg["paths"]["veri"], rcfg, cfg["seed"], max_ids)
    log.info("training on %d identities, %d batches per epoch, device %s", n_classes, len(loader), device)

    model = ReIDNet(n_classes, rcfg["dim"], rcfg["pretrained"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=rcfg["lr"], weight_decay=rcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, rcfg["lr_milestones"], gamma=0.1)

    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = (out_dir / "train_log.csv").open("w", newline="")
    writer = csv.writer(log_f)
    writer.writerow(["step", "epoch", "loss", "ce", "triplet", "lr", "sec_per_step"])

    step, t0 = 0, time.time()
    model.train()
    for epoch in range(rcfg["epochs"]):
        for imgs, labels, _ in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            emb, logits = model(imgs)
            losses = reid_loss(emb, logits, labels, rcfg["margin"], rcfg["label_smoothing"])
            opt.zero_grad()
            losses["loss"].backward()
            opt.step()
            step += 1
            sps = (time.time() - t0) / step
            writer.writerow([step, epoch, *(round(losses[k].item(), 4) for k in ("loss", "ce", "triplet")),
                             opt.param_groups[0]["lr"], round(sps, 2)])
            if step % rcfg["log_every"] == 0 or step == 1:
                log_f.flush()
                log.info("step %d epoch %d loss %.3f (ce %.3f, tri %.3f) %.2fs/step", step, epoch,
                         losses["loss"].item(), losses["ce"].item(), losses["triplet"].item(), sps)
            if max_steps and step >= max_steps:
                break
        sched.step()
        if max_steps and step >= max_steps:
            break
    log_f.close()

    path = out_dir / "model.pt"
    torch.save({"state_dict": model.state_dict(), "num_classes": n_classes, "dim": rcfg["dim"]}, path)
    log.info("saved %s", path)
    return path
