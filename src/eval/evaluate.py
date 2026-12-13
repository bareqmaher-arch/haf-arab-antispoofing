"""Evaluate a trained checkpoint on the test split of a protocol; write metrics + per-utt scores.

    python -m src.eval.evaluate --run-dir runs/haf_arab_in_domain_XXXX --split in_domain
    python -m src.eval.evaluate --run-dir runs/haf_arab_logo_XTTSv2_XXXX --split logo_XTTSv2 --dump-embeddings

Outputs (under the run dir):
    eval_<split>.json          metrics (EER, min_dcf, bal_acc) + per-generator / per-dialect EER
    scores_<split>.csv         utt_id, score(P spoof), label, generator, dialect, speaker,
                               generator_name, dialect_name  (figures + speaker bootstrap CIs)
    embeddings_<split>.npy      optional [N, E] utterance embeddings (for t-SNE)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src import paths
from src.data.feature_dataset import FeatureDataset, collate_features
from src.eval.metrics import evaluate_scores, compute_eer
from src.models.haf_arab import HAFArab


@torch.no_grad()
def infer(model, loader, device, dump_emb: bool):
    model.eval()
    rows, embs = [], []
    for batch in loader:
        feats = {k: v.to(device) for k, v in batch["feats"].items()}
        out = model(feats, grl_lambda=0.0)
        s = torch.sigmoid(out["spoof_logits"].squeeze(-1)).cpu().numpy()
        for i, utt in enumerate(batch["utt_id"]):
            rows.append({"utt_id": utt, "score": float(s[i]),
                         "label": int(batch["label"][i].item()),
                         "generator": int(batch["generator"][i].item()),
                         "dialect": int(batch["dialect"][i].item()),
                         "speaker": batch["speaker"][i]})
        if dump_emb:
            embs.append(out["embedding"].cpu().numpy())
    return pd.DataFrame(rows), (np.concatenate(embs) if embs else None)


def per_group_eer(df: pd.DataFrame, group: str, inv_vocab: dict) -> dict:
    """EER for each group value, pairing that group's spoofs against ALL bona-fide."""
    bona = df[df["label"] == 0]
    out = {}
    for gval, gdf in df[df["label"] == 1].groupby(group):
        sub = pd.concat([bona, gdf])
        eer, _ = compute_eer(sub["score"].values, sub["label"].values)
        out[inv_vocab.get(gval, str(gval))] = eer
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--dump-embeddings", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000, help="speaker bootstrap resamples (0 = off)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    vocab = ckpt["vocab"]

    split_csv = paths.SPLITS_DIR / f"{args.split}.csv"
    ds = FeatureDataset(split_csv, "test", cfg, vocab, augment=False)
    if len(ds) == 0:
        print(f"ERROR: empty test split for {args.split}")
        return 1
    dl = DataLoader(ds, batch_size=cfg["eval"]["batch_size"], shuffle=False,
                    num_workers=cfg["train"].get("num_workers", 4), collate_fn=collate_features)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HAFArab.from_config(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    df, embs = infer(model, dl, device, args.dump_embeddings)
    metrics = evaluate_scores(df["score"].values, df["label"].values,
                              cfg["eval"].get("metrics", ["eer", "min_dcf", "bal_acc"]))

    inv_gen = {v: k for k, v in vocab["generator"].items()}
    inv_dia = {v: k for k, v in vocab["dialect"].items()}
    metrics["per_generator_eer"] = per_group_eer(df, "generator", inv_gen)
    metrics["per_dialect_eer"] = per_group_eer(df, "dialect", inv_dia)
    metrics["n_test"] = len(df)
    metrics["n_bona"] = int((df["label"] == 0).sum())
    metrics["n_spoof"] = int((df["label"] == 1).sum())
    metrics["n_speakers"] = int(df["speaker"].nunique())

    # Speaker-level uncertainty: cluster bootstrap over test speakers (see src.eval.bootstrap).
    from src.eval.bootstrap import speaker_bootstrap
    metrics["bootstrap"] = speaker_bootstrap(df, n_boot=args.n_boot, seed=cfg.get("seed", 0))

    df["generator_name"] = df["generator"].map(lambda g: inv_gen.get(g, str(g)))
    df["dialect_name"] = df["dialect"].map(lambda d: inv_dia.get(d, str(d)))

    (run_dir / f"eval_{args.split}.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    df.to_csv(run_dir / f"scores_{args.split}.csv", index=False, encoding="utf-8")
    if embs is not None:
        np.save(run_dir / f"embeddings_{args.split}.npy", embs)

    def _f(x):
        return f"{x:.4f}" if isinstance(x, (int, float)) and x == x else "n/a"

    print(f"[eval] {args.split}: EER={_f(metrics.get('eer'))} "
          f"min_dcf={_f(metrics.get('min_dcf'))} bal_acc={_f(metrics.get('bal_acc'))} "
          f"(n={metrics['n_test']}, bona={metrics['n_bona']}, spoof={metrics['n_spoof']})")
    print(f"[eval] wrote eval_{args.split}.json + scores_{args.split}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
