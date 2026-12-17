"""Train + evaluate raw-waveform AASIST on one of OUR protocol splits (reviewer 1, comment 4).

    python -m src.revision.train_aasist --split in_domain --eval-splits in_domain,cross_arfake2mlaad
    python -m src.revision.train_aasist --split logo_<fish-speech split name>

The in-domain model is also the cross-corpus model (cross_arfake2mlaad trains on exactly the
in-domain train/dev partition), so --eval-splits evaluates one checkpoint on both test sets.
Recipe follows the official AASIST config (Adam 1e-4, wd 1e-4, cosine, weighted CE, 64600-sample
input) with two changes forced by the 8 GB GPU and the revision window: mixed precision with batch
16 (fp32 batch 24 needs ~11 GB and spills to system RAM), and 12 epochs with early stop after 4.
Outputs runs/aasist_raw_<split>/: best.pt, last.pt (resumable), history.json,
eval_<eval_split>.json and scores_<eval_split>.csv in the same format as src.eval.evaluate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src import paths
from src.data.audio import load_waveform
from src.data.vocab import build_vocab
from src.eval.metrics import compute_eer, evaluate_scores
from src.revision.aasist_raw import AASIST

NB_SAMP = 64600


def _manifest() -> pd.DataFrame:
    frames = [pd.read_csv(paths.MANIFESTS_DIR / f"{n}.csv") for n in ("arfake", "mlaad_ar")
              if (paths.MANIFESTS_DIR / f"{n}.csv").exists()]
    return pd.concat(frames, ignore_index=True).set_index("utt_id")


def _pad_repeat(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x
    reps = int(np.ceil(n / max(len(x), 1)))
    return np.tile(x, reps)[:n]


class WaveDataset(Dataset):
    def __init__(self, split_name: str, part: str, vocab: dict, man: pd.DataFrame,
                 train: bool, seed: int = 1337):
        sp = pd.read_csv(paths.SPLITS_DIR / f"{split_name}.csv")
        ids = [u for u in sp.loc[sp["split"] == part, "utt_id"] if u in man.index]
        self.rows = man.loc[ids].reset_index()
        self.vocab = vocab
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        try:
            wav = load_waveform(str(r["filepath"]), 16000)
        except Exception as e:  # noqa: BLE001  -- keep the run alive, but say so
            print(f"[aasist] WARNING unreadable audio {r['utt_id']}: {e}")
            wav = np.zeros(NB_SAMP, dtype=np.float32)
        wav = _pad_repeat(wav, NB_SAMP)
        if len(wav) > NB_SAMP:
            s = int(self.rng.integers(0, len(wav) - NB_SAMP + 1)) if self.train else 0
            wav = wav[s:s + NB_SAMP]
        return {"wav": torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
                "label": self.vocab["label"].get(str(r["label"]), 1),
                "generator": self.vocab["generator"].get(str(r["generator"]), 0),
                "dialect": self.vocab["dialect"].get(str(r["dialect"]), 0),
                "utt_id": r["utt_id"]}


def collate(b):
    return {"wav": torch.stack([x["wav"] for x in b]),
            "label": torch.tensor([x["label"] for x in b], dtype=torch.long),
            "generator": torch.tensor([x["generator"] for x in b], dtype=torch.long),
            "dialect": torch.tensor([x["dialect"] for x in b], dtype=torch.long),
            "utt_id": [x["utt_id"] for x in b]}


@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    rows = []
    for b in loader:
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            logits, _ = model(b["wav"].to(device))
        s = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()      # P(spoof)
        for i, u in enumerate(b["utt_id"]):
            rows.append({"utt_id": u, "score": float(s[i]), "label": int(b["label"][i]),
                         "generator": int(b["generator"][i]), "dialect": int(b["dialect"][i])})
    return pd.DataFrame(rows)


def per_group_eer(df, group, inv):
    bona = df[df["label"] == 0]
    out = {}
    for g, gdf in df[df["label"] == 1].groupby(group):
        sub = pd.concat([bona, gdf])
        out[inv.get(g, str(g))] = compute_eer(sub["score"].values, sub["label"].values)[0]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--eval-splits", default=None, help="comma list; default = --split")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--limit", type=int, default=None, help="smoke: cap batches per epoch")
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()

    from src.env import require_cuda
    device = require_cuda(allow_cpu=args.allow_cpu)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    vocab = build_vocab()
    man = _manifest()
    run_dir = paths.RUNS_DIR / f"aasist_raw_{args.split}"
    run_dir.mkdir(parents=True, exist_ok=True)
    nw = args.num_workers

    model = AASIST().to(device)
    print(f"[aasist] params={sum(p.numel() for p in model.parameters()):,}  run dir: {run_dir}")

    if not (run_dir / "summary.json").exists():
        tr = WaveDataset(args.split, "train", vocab, man, train=True, seed=args.seed)
        dev = WaveDataset(args.split, "dev", vocab, man, train=False)
        if len(dev) == 0:
            raise SystemExit("no dev partition in this split; AASIST baseline needs one")
        print(f"[aasist] train={len(tr)} dev={len(dev)}")
        tr_dl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=nw,
                           collate_fn=collate, drop_last=True, pin_memory=True,
                           persistent_workers=nw > 0)
        dev_dl = DataLoader(dev, batch_size=args.batch_size, shuffle=False, num_workers=nw, collate_fn=collate)
        # class weights: bona (0) is the minority -> up-weight it, as official AASIST does
        crit = nn.CrossEntropyLoss(weight=torch.tensor([0.9, 0.1], device=device))
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
        history, best, start, bad = [], float("inf"), 0, 0
        if (run_dir / "last.pt").exists():
            ck = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"]); history = ck["history"]
            if "scaler" in ck:
                scaler.load_state_dict(ck["scaler"])
            best, start, bad = ck["best"], ck["epoch"] + 1, ck["bad"]
            print(f"[aasist] RESUMING at epoch {start + 1}/{args.epochs} (best val EER {best:.4f})")
        for epoch in range(start, args.epochs):
            if bad >= args.patience:
                print(f"[aasist] early stop (no val improvement for {args.patience} epochs)")
                break
            model.train()
            t0, tot, n = time.time(), 0.0, 0
            nb = args.limit or len(tr_dl)
            for it, b in enumerate(tr_dl):
                if args.limit and it >= args.limit:
                    break
                with torch.autocast(device_type=device, dtype=torch.float16,
                                    enabled=scaler.is_enabled()):
                    logits, _ = model(b["wav"].to(device, non_blocking=True))
                loss = crit(logits.float(), b["label"].to(device))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += loss.item() * len(b["label"]); n += len(b["label"])
                if it % 200 == 0:
                    print(f"  e{epoch + 1} it {it}/{nb} loss={tot / max(n, 1):.4f}", flush=True)
            sched.step()
            ddf = infer(model, dev_dl, device)
            val = compute_eer(ddf["score"].values, ddf["label"].values)[0]
            history.append({"epoch": epoch, "loss": tot / max(n, 1), "val_eer": val,
                            "sec": round(time.time() - t0, 1)})
            print(f"[e{epoch + 1:02d}/{args.epochs}] loss={tot / max(n, 1):.4f} val_eer={val:.4f} "
                  f"best={min(best, val):.4f} ({history[-1]['sec']}s)", flush=True)
            if val < best:
                best, bad = val, 0
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_eer": val},
                           run_dir / "best.pt")
            else:
                bad += 1
            (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(), "history": history, "best": best,
                        "epoch": epoch, "bad": bad}, run_dir / "last.pt.tmp")
            os.replace(run_dir / "last.pt.tmp", run_dir / "last.pt")
        (run_dir / "summary.json").write_text(json.dumps(
            {"experiment": "aasist_raw", "split": args.split, "best_val_eer": best,
             "epochs_run": len(history)}, indent=2), encoding="utf-8")
    else:
        print("[aasist] training already complete; evaluating only")

    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    inv_gen = {v: k for k, v in vocab["generator"].items()}
    inv_dia = {v: k for k, v in vocab["dialect"].items()}
    for es in (args.eval_splits or args.split).split(","):
        ds = WaveDataset(es, "test", vocab, man, train=False)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, collate_fn=collate)
        df = infer(model, dl, device)
        m = evaluate_scores(df["score"].values, df["label"].values, ["eer", "min_dcf", "bal_acc"])
        m["per_generator_eer"] = per_group_eer(df, "generator", inv_gen)
        m["per_dialect_eer"] = per_group_eer(df, "dialect", inv_dia)
        m.update(n_test=len(df), n_bona=int((df["label"] == 0).sum()),
                 n_spoof=int((df["label"] == 1).sum()), trained_on=args.split)
        (run_dir / f"eval_{es}.json").write_text(json.dumps(m, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
        df.to_csv(run_dir / f"scores_{es}.csv", index=False, encoding="utf-8")
        print(f"[aasist] {es}: EER={m['eer']:.4f} min_dcf={m['min_dcf']:.4f} "
              f"(n={len(df)}, bona={m['n_bona']}, spoof={m['n_spoof']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
