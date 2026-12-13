"""Dataset over cached fp16 features, keyed by a protocol split file.

Yields per utterance: the enabled front-end feature sequences + spoof/generator/dialect targets.
Feature-space augmentation (SpecAugment-style) is applied only for the training split.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src import paths


# arfake_codec holds codec-transcoded copies of ArFake training audio (src.data.codec_augment);
# it is optional and only referenced by the logo_<g>_codec mitigation splits.
MANIFEST_NAMES = ("arfake", "mlaad_ar", "arfake_codec")


def _load_manifests() -> pd.DataFrame:
    frames = []
    for name in MANIFEST_NAMES:
        p = paths.MANIFESTS_DIR / f"{name}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        raise FileNotFoundError("No manifests found under " + str(paths.MANIFESTS_DIR))
    return pd.concat(frames, ignore_index=True).set_index("utt_id")


class FeatureDataset(Dataset):
    def __init__(self, split_csv: Path, split: str, cfg: dict, vocab: dict, augment: bool = False):
        self.cfg = cfg
        self.vocab = vocab
        self.augment = augment and cfg["train"].get("feature_aug", False)
        self.use_whisper = cfg["model"].get("use_whisper", True)
        self.use_xlsr = cfg["model"].get("use_xlsr", True)
        self.num_frames = cfg["features"]["num_frames"]
        self.rng = np.random.default_rng(cfg.get("seed", 0))

        sp = pd.read_csv(split_csv)
        sp = sp[sp["split"] == split]
        man = _load_manifests()
        ids = [u for u in sp["utt_id"] if u in man.index]
        self.rows = man.loc[ids].reset_index()

        self.feat_dirs = {"whisper": paths.FEATURES_DIR / "whisper",
                          "xlsr": paths.FEATURES_DIR / "xlsr"}
        self._filter_available()

    def _filter_available(self) -> None:
        keep = []
        for i, utt in enumerate(self.rows["utt_id"]):
            ok = True
            if self.use_whisper and not (self.feat_dirs["whisper"] / f"{utt}.npy").exists():
                ok = False
            if self.use_xlsr and not (self.feat_dirs["xlsr"] / f"{utt}.npy").exists():
                ok = False
            if ok:
                keep.append(i)
        dropped = len(self.rows) - len(keep)
        if dropped:
            print(f"[dataset] dropping {dropped} utts with missing cached features")
        self.rows = self.rows.iloc[keep].reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def _load(self, model: str, utt: str) -> torch.Tensor:
        arr = np.load(self.feat_dirs[model] / f"{utt}.npy").astype(np.float32)  # [T, D]
        if arr.shape[0] != self.num_frames:                                     # safety
            t = min(arr.shape[0], self.num_frames)
            out = np.zeros((self.num_frames, arr.shape[1]), dtype=np.float32)
            out[:t] = arr[:t]
            arr = out
        return torch.from_numpy(arr)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        c = self.cfg["train"]
        T, D = x.shape
        if c.get("feat_noise_std", 0) > 0:
            x = x + torch.randn_like(x) * float(c["feat_noise_std"])
        tm = int(c.get("feat_time_mask", 0))
        if tm > 0:
            w = int(self.rng.integers(0, tm + 1))
            if w > 0 and w < T:
                s = int(self.rng.integers(0, T - w))
                x[s:s + w, :] = 0.0
        dm = int(c.get("feat_dim_mask", 0))
        if dm > 0:
            w = int(self.rng.integers(0, dm + 1))
            if w > 0 and w < D:
                s = int(self.rng.integers(0, D - w))
                x[:, s:s + w] = 0.0
        return x

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        utt = r["utt_id"]
        feats = {}
        if self.use_whisper:
            feats["whisper"] = self._load("whisper", utt)
        if self.use_xlsr:
            feats["xlsr"] = self._load("xlsr", utt)
        if self.augment:
            feats = {k: self._augment(v) for k, v in feats.items()}

        label = self.vocab["label"].get(str(r["label"]), 1)
        gen = self.vocab["generator"].get(str(r["generator"]), 0)
        dia = self.vocab["dialect"].get(str(r["dialect"]), 0)
        return {"feats": feats, "label": label, "generator": gen, "dialect": dia, "utt_id": utt,
                "speaker": str(r.get("speaker", "unknown"))}


def collate_features(batch):
    keys = list(batch[0]["feats"].keys())
    feats = {k: torch.stack([b["feats"][k] for b in batch]) for k in keys}
    label = torch.tensor([b["label"] for b in batch], dtype=torch.float32)
    gen = torch.tensor([b["generator"] for b in batch], dtype=torch.long)
    dia = torch.tensor([b["dialect"] for b in batch], dtype=torch.long)
    utt = [b["utt_id"] for b in batch]
    spk = [b.get("speaker", "unknown") for b in batch]
    return {"feats": feats, "label": label, "generator": gen, "dialect": dia, "utt_id": utt,
            "speaker": spk}
