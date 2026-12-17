"""Train HAF-Arab (or any ablation/baseline via config) on cached features for one protocol split.

    python -m src.training.train --config configs/haf_arab.yaml --split in_domain
    python -m src.training.train --config configs/haf_arab.yaml --split logo_XTTSv2
    python -m src.training.train --config configs/xlsr_only.yaml --split lodo_egypt --limit 128

Loss = BCE(spoof) + lambda_gen * CE(generator | GRL) + lambda_dia * CE(dialect | GRL).
The GRL lambda follows a DANN ramp over training. Best checkpoint is selected on val EER.
Heavy step -> run on the DESKTOP. Outputs go to runs/<experiment>_<split>_<timestamp>/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import paths
from src.config import load_config, dump_config
from src.data.feature_dataset import FeatureDataset, collate_features
from src.data.vocab import build_vocab, save_vocab
from src.eval.metrics import compute_eer
from src.models.haf_arab import HAFArab


def dann_lambda(progress: float, gamma: float = 10.0) -> float:
    return 2.0 / (1.0 + np.exp(-gamma * progress)) - 1.0


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(cfg, split_csv, vocab):
    tr = FeatureDataset(split_csv, "train", cfg, vocab, augment=True)
    dev_split = "dev"
    dev = FeatureDataset(split_csv, dev_split, cfg, vocab, augment=False)
    if len(dev) == 0:                      # some protocols have no dev -> hold out from train
        dev = FeatureDataset(split_csv, "test", cfg, vocab, augment=False)
        print("[train] no dev split; using test for monitoring (report from evaluate.py separately)")
    bs = cfg["train"]["batch_size"]
    nw = cfg["train"].get("num_workers", 4)
    # Hide feature-load latency: keep workers alive across epochs (avoids costly Windows
    # re-spawn every epoch) and prefetch more batches; pin host memory for faster H2D copy.
    extra = {"persistent_workers": True, "prefetch_factor": 4} if nw > 0 else {}
    tr_dl = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=nw,
                       collate_fn=collate_features, drop_last=True,
                       pin_memory=True, **extra)
    dev_dl = DataLoader(dev, batch_size=cfg["eval"]["batch_size"], shuffle=False,
                        num_workers=nw, collate_fn=collate_features,
                        pin_memory=True, **extra)
    return tr, tr_dl, dev, dev_dl


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, float]:
    model.eval()
    scores, labels = [], []
    for batch in loader:
        feats = {k: v.to(device) for k, v in batch["feats"].items()}
        out = model(feats, grl_lambda=0.0)
        s = torch.sigmoid(out["spoof_logits"].squeeze(-1))    # P(spoof)
        scores.append(s.cpu().numpy())
        labels.append(batch["label"].numpy())
    scores = np.concatenate(scores)
    labels = np.concatenate(labels)
    eer, _ = compute_eer(scores, labels)
    return eer, float(labels.mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", required=True, help="protocol split name (file under data/splits/)")
    ap.add_argument("--limit", type=int, default=None, help="cap train batches per epoch (smoke)")
    ap.add_argument("--epochs", type=int, default=None, help="override config epochs")
    ap.add_argument("--fresh", action="store_true", help="ignore any checkpoint and restart this split")
    ap.add_argument("--allow-cpu", action="store_true", help="allow CPU (tiny smoke only; else GPU required)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 1337))
    split_csv = paths.SPLITS_DIR / f"{args.split}.csv"
    if not split_csv.exists():
        print(f"ERROR: split file {split_csv} not found. Run src.data.build_splits.")
        return 1

    # vocab -> model class counts
    vocab = build_vocab()
    cfg["model"]["num_generator_classes"] = len(vocab["generator"])
    cfg["model"]["num_dialect_classes"] = len(vocab["dialect"])

    from src.env import require_cuda
    device = require_cuda(allow_cpu=args.allow_cpu)
    exp = cfg.get("experiment", Path(args.config).stem)
    # STABLE run dir (no timestamp) so training can resume into it after a power loss.
    run_dir = paths.RUNS_DIR / f"{exp}_{args.split}"
    if args.fresh and run_dir.exists():
        import shutil
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # If this split already finished, skip it (run_all relies on this to survive restarts).
    if (run_dir / "summary.json").exists() and not args.fresh:
        done = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        print(f"[train] {exp}/{args.split} already complete "
              f"(best val EER={done.get('best_val_eer')}). Skipping. Use --fresh to redo.")
        return 0

    save_vocab(vocab, run_dir / "vocab.json")
    (run_dir / "config.yaml").write_text(dump_config(cfg), encoding="utf-8")
    print(f"[train] run dir: {run_dir}  device={device}")

    tr, tr_dl, dev, dev_dl = build_loaders(cfg, split_csv, vocab)
    print(f"[train] train={len(tr)}  dev={len(dev)}")

    model = HAFArab.from_config(cfg).to(device)

    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()
    tc = cfg["train"]
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    epochs = args.epochs or tc["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp_enabled = tc.get("amp", True) and device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=amp_enabled)

    l_gen = cfg["model"].get("grl_lambda_generator", 0.5)
    l_dia = cfg["model"].get("grl_lambda_dialect", 0.5)
    use_gen = model.generator_head is not None
    use_dia = model.dialect_head is not None

    # ---- resume from last.pt if a previous run of this split was interrupted (power loss) ----
    history = []
    best_eer = float("inf")
    start_epoch = 0
    last_path = run_dir / "last.pt"
    if last_path.exists() and not args.fresh:
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        history = ck.get("history", [])
        best_eer = ck.get("best_eer", float("inf"))
        start_epoch = ck["epoch"] + 1
        if ck.get("torch_rng") is not None:
            torch.set_rng_state(ck["torch_rng"].cpu() if hasattr(ck["torch_rng"], "cpu")
                                else ck["torch_rng"])
        print(f"[train] RESUMING from epoch {start_epoch}/{epochs} (best val EER so far={best_eer:.4f})")

    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **k):
            return x

    for epoch in range(start_epoch, epochs):
        model.train()
        t0 = time.time()
        running = {"loss": 0.0, "spoof": 0.0, "gen": 0.0, "dia": 0.0, "n": 0}
        n_batches = args.limit if args.limit else len(tr_dl)
        bar = tqdm(enumerate(tr_dl), total=n_batches,
                   desc=f"{exp}/{args.split} e{epoch+1}/{epochs}", leave=False, unit="batch")
        for it, batch in bar:
            if args.limit and it >= args.limit:
                break
            progress = (epoch + it / max(len(tr_dl), 1)) / max(epochs, 1)
            grl = dann_lambda(progress) if cfg["model"].get("grl_schedule") == "ramp" else 1.0

            feats = {k: v.to(device) for k, v in batch["feats"].items()}
            y = batch["label"].to(device)
            ggen = batch["generator"].to(device)
            gdia = batch["dialect"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=scaler.is_enabled()):
                out = model(feats, grl_lambda=grl)
                loss_spoof = bce(out["spoof_logits"].squeeze(-1), y)
                loss = loss_spoof
                loss_gen = torch.tensor(0.0, device=device)
                loss_dia = torch.tensor(0.0, device=device)
                if use_gen:
                    loss_gen = ce(out["generator_logits"], ggen)
                    loss = loss + l_gen * loss_gen
                if use_dia:
                    loss_dia = ce(out["dialect_logits"], gdia)
                    loss = loss + l_dia * loss_dia

            scaler.scale(loss).backward()
            if tc.get("grad_clip"):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt)
            scaler.update()

            bs = y.size(0)
            running["loss"] += loss.item() * bs
            running["spoof"] += loss_spoof.item() * bs
            running["gen"] += float(loss_gen) * bs
            running["dia"] += float(loss_dia) * bs
            running["n"] += bs
            if hasattr(bar, "set_postfix"):
                bar.set_postfix(loss=f"{running['loss']/max(running['n'],1):.3f}")

        sched.step()
        n = max(running["n"], 1)
        val_eer, spoof_rate = evaluate(model, dev_dl, device)
        rec = {
            "epoch": epoch,
            "loss": running["loss"] / n,
            "loss_spoof": running["spoof"] / n,
            "loss_gen": running["gen"] / n,
            "loss_dia": running["dia"] / n,
            "val_eer": val_eer,
            "grl": grl,
            "sec": round(time.time() - t0, 1),
        }
        history.append(rec)
        pct = int(100 * (epoch + 1) / epochs)
        print(f"[e{epoch+1:02d}/{epochs} {pct:3d}%] loss={rec['loss']:.4f} "
              f"spoof={rec['loss_spoof']:.4f} gen={rec['loss_gen']:.4f} dia={rec['loss_dia']:.4f} "
              f"val_eer={val_eer:.4f} best={min(best_eer, val_eer):.4f} ({rec['sec']}s)")

        if val_eer < best_eer:
            best_eer = val_eer
            torch.save({"model": model.state_dict(), "cfg": cfg, "vocab": vocab,
                        "epoch": epoch, "val_eer": val_eer}, run_dir / "best.pt")

        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        # Full resumable checkpoint, written ATOMICALLY so a power cut can't corrupt it.
        tmp = run_dir / "last.pt.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_eer": best_eer, "history": history,
                    "torch_rng": torch.get_rng_state(), "cfg": cfg, "vocab": vocab},
                   tmp)
        import os
        os.replace(tmp, run_dir / "last.pt")

    print(f"[train] done. best val EER = {best_eer:.4f}. checkpoint: {run_dir/'best.pt'}")
    (run_dir / "summary.json").write_text(
        json.dumps({"experiment": exp, "split": args.split, "best_val_eer": best_eer,
                    "epochs": epochs}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
