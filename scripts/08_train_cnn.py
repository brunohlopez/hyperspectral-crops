"""1D convolutional neural network on pixel spectra (PyTorch, uses the GPU if available).

python scripts/08_train_cnn.py                      # field-grouped 5-fold CV, then a final model
python scripts/08_train_cnn.py --cv spatial         # strict 10 km-block CV
python scripts/08_train_cnn.py --epochs 30 --px-per-field 300
python scripts/08_train_cnn.py --drop-bands 750-770,1560-1630 --augment --tag robust   # -> models/cnn_field_robust/

--drop-bands leaves wavelength ranges out entirely; --augment changes every training batch the way a new
flight or processing version would (see augment()), so the model can't lean on one version's quirks.

Input per pixel (the "shape" features from tweak 3), as 2 channels along wavelength:
  channel 1  brightness-normalized reflectance (trimmed 420-2400 nm, residual water-vapor dips removed)
  channel 2  first derivative of channel 1 (slope between neighboring bands)
  + one scalar: log mean brightness, joined after the convolutions
The network slides small filters along the spectrum, so it learns local features such as the
red edge, chlorophyll and leaf-water dips wherever they sit, instead of treating every band as unrelated.

Training balances fields and crops: pixels are drawn with probability ~ 1 / (pixels in the field),
then each crop gets the same total weight. Early stopping uses a validation split of whole fields.

Outputs in models/cnn_<cv>/: metrics.json, per_class.csv, test_predictions.parquet (pixels),
field_predictions.csv (one row per field observation, out-of-fold), field_folds.csv (which fold held
each field out), fold_<k>.pt (the model that never saw fold k; used for honest prediction maps) and
cnn_final.pt (trained on everything). Every checkpoint stores the input normalization statistics.
"""
from __future__ import annotations

# Import torch BEFORE numpy/pandas: on Windows, pyarrow (loaded by pandas) brings an older
# MSVC runtime DLL that makes torch's c10.dll fail to load ("WinError 1114") if it comes first.
import torch
import torch.nn as nn

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from config import ROOT, load_config

# reuse the feature code from the experiment grid so the RF and CNN see the same inputs
import importlib.util
_spec = importlib.util.spec_from_file_location("exp", Path(__file__).resolve().parent / "07_experiments.py")
exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp)


def to_channels(X_trim: np.ndarray, wl: np.ndarray, stats: dict | None = None):
    """(N, 2, L) normalized spectrum + derivative (zero across band gaps), (N, 1) log brightness, stats.

    stats holds the per-wavelength means/stds used to standardize. Pass the stats saved in a
    checkpoint when predicting new pixels so they are scaled exactly like the training data.
    """
    bright = X_trim.mean(1, keepdims=True)
    Xn = X_trim / np.clip(bright, 1e-4, None)
    step = np.diff(wl)
    d = np.diff(Xn, axis=1) / step
    d[:, step > 1.5 * np.median(step)] = 0.0
    d = np.concatenate([d, d[:, -1:]], axis=1)
    lb = np.log(np.clip(bright, 1e-4, None))
    if stats is None:
        stats = {"xn_mean": Xn.mean(0), "xn_std": Xn.std(0) + 1e-6, "d_mean": d.mean(0),
                 "d_std": d.std(0) + 1e-6, "lb_mean": float(lb.mean()), "lb_std": float(lb.std() + 1e-6)}
    Xn = (Xn - stats["xn_mean"]) / stats["xn_std"]
    d = (d - stats["d_mean"]) / stats["d_std"]
    lb = (lb - stats["lb_mean"]) / stats["lb_std"]
    return np.stack([Xn, d], axis=1).astype(np.float32), lb.astype(np.float32), stats


def drop_ranges(cols: list[str], spec: str) -> list[str]:
    """Leave out wavelength columns inside nm ranges such as '750-770,1560-1630'."""
    rr = [tuple(float(x) for x in r.split("-")) for r in filter(None, spec.split(","))]
    return [c for c in cols if not any(a <= int(c[3:]) <= b for a, b in rr)]


def torch_prep(X: np.ndarray, wl: np.ndarray, stats: dict, device) -> dict:
    """What augmented training needs on the GPU: raw reflectance, wavelengths, gaps and the normalization."""
    step = np.diff(wl)
    return {"X": torch.from_numpy(X).to(device), "wl": torch.tensor(wl, dtype=torch.float32, device=device),
            "step": torch.tensor(step, dtype=torch.float32, device=device),
            "gap": torch.tensor(step > 1.5 * np.median(step), device=device),
            **{k: torch.as_tensor(np.asarray(v, dtype=np.float32), device=device) for k, v in stats.items()}}


def channels_torch(X, a: dict):
    """to_channels() on the GPU, for spectra changed by augment()."""
    bright = X.mean(1, keepdim=True).clamp_min(1e-4)
    Xn = X / bright
    d = (torch.diff(Xn, dim=1) / a["step"]).masked_fill(a["gap"], 0.0)
    d = torch.cat([d, d[:, -1:]], dim=1)
    lb = torch.log(bright)
    Xn = (Xn - a["xn_mean"]) / a["xn_std"]
    d = (d - a["d_mean"]) / a["d_std"]
    lb = (lb - a["lb_mean"]) / a["lb_std"]
    return torch.stack([Xn, d], dim=1), lb


def augment(X, a: dict, p: float = 0.8):
    """Changes a new flight or processing version brings, applied to reflectance (rows are pixels): a smooth
    gain across wavelength (sd 4%), two narrow bumps (sd 3%, like leftover absorption features), a wavelength
    shift (up to 1.5 nm), band-to-band noise (up to 2% of brightness) and a brightness change (up to 15%).
    A share 1 - p of the pixels is left as it is."""
    n, L = X.shape
    dev = X.device
    pos = torch.linspace(0, 7, L, device=dev)
    i0 = pos.floor().long().clamp(max=6)
    f = pos - i0
    knots = 1 + 0.04 * torch.randn(n, 8, device=dev)
    gain = knots[:, i0] * (1 - f) + knots[:, i0 + 1] * f
    wl = a["wl"]
    c = wl.min() + (wl.max() - wl.min()) * torch.rand(n, 2, 1, device=dev)
    w = 5 + 10 * torch.rand(n, 2, 1, device=dev)
    bumps = (0.03 * torch.randn(n, 2, 1, device=dev) * torch.exp(-0.5 * ((wl - c) / w) ** 2)).sum(1)
    Y = X * gain * (1 + bumps)
    Y = Y + (3 * torch.rand(n, 1, device=dev) - 1.5) * torch.gradient(Y, spacing=(wl,), dim=1)[0]
    Y = Y + X.mean(1, keepdim=True) * (0.02 * torch.rand(n, 1, device=dev)) * torch.randn_like(Y)
    Y = Y * (0.85 + 0.3 * torch.rand(n, 1, device=dev))
    return torch.where(torch.rand(n, 1, device=dev) >= p, X, Y)


def save_checkpoint(path, model, classes, bands, args, stats) -> None:
    torch.save({"state_dict": model.state_dict(), "classes": list(classes), "bands": list(bands),
                "width": args.width, "dropout": args.dropout,
                "stats": {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}}, path)


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = SpectralCNN(len(ck["classes"]), ck["width"], ck.get("dropout", 0.3)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


class SpectralCNN(nn.Module):
    def __init__(self, n_classes: int, width: int = 64, dropout: float = 0.3):
        super().__init__()

        def block(cin, cout, k):
            return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.GELU(),
                                 nn.Conv1d(cout, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.GELU(),
                                 nn.MaxPool1d(2))

        self.features = nn.Sequential(block(2, width // 2, 7), block(width // 2, width, 5),
                                      block(width, width * 2, 3), block(width * 2, width * 2, 3))
        self.head = nn.Sequential(nn.Linear(width * 2 * 2 + 1, 128), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(128, n_classes))

    def forward(self, x, b):
        h = self.features(x)
        h = torch.cat([h.mean(-1), h.amax(-1), b], dim=1)  # average + max pooling + brightness
        return self.head(h)


def train_one(Xc, B, y, w, tr, va, n_classes, args, device, aug: dict | None = None):
    model = SpectralCNN(n_classes, args.width, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * args.steps)
    Xt, Bt, yt = (torch.from_numpy(a).to(device) for a in (Xc, B, y))
    p = torch.from_numpy(w[tr] / w[tr].sum()).to(device)
    tr_t, va_t = torch.from_numpy(tr).to(device), torch.from_numpy(va).to(device)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, bad = -1.0, None, 0
    for ep in range(args.epochs):
        model.train()
        for _ in range(args.steps):
            idx = tr_t[torch.multinomial(p, args.batch, replacement=True)]
            if aug is not None:
                xb, bb = channels_torch(augment(aug["X"][idx], aug), aug)
            else:
                xb, bb = Xt[idx], Bt[idx]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if use_amp else torch.float32,
                                enabled=use_amp):
                loss = lossf(model(xb, bb), yt[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        pred = predict(model, Xt[va_t], Bt[va_t]).argmax(1)
        f1 = f1_score(y[va], pred, average="macro")
        print(f"    epoch {ep + 1:2d}  loss {loss.item():.3f}  val macro F1 {f1:.3f}", flush=True)
        if f1 > best:
            best, best_state, bad = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, Xt, Bt, batch=8192) -> np.ndarray:
    model.eval()
    out = [torch.softmax(model(Xt[i:i + batch], Bt[i:i + batch]).float(), 1).cpu()
           for i in range(0, len(Xt), batch)]
    return torch.cat(out).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", choices=["field", "spatial"], default="field")
    ap.add_argument("--px-per-field", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--steps", type=int, default=300, help="batches per epoch")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop-bands", default="", help="nm ranges to leave out, e.g. 750-770,1560-1630")
    ap.add_argument("--augment", action="store_true", help="perturb training batches like a new flight would")
    ap.add_argument("--tag", default="", help="write to models/cnn_<cv>_<tag>/ (keeps the standard models)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
                                 "  (no GPU found: this will be slow)"), flush=True)

    cfg = load_config()
    t0 = time.time()
    df = exp.load(Path(cfg["paths"]["processed_dir"]) / "pixels", args.px_per_field, args.seed)
    trim = drop_ranges(exp.bands_of(df, trim=True), args.drop_bands)
    wl = np.array([int(c[3:]) for c in trim], dtype=float)
    Xraw = df[trim].to_numpy(np.float32)
    Xc, B, stats = to_channels(Xraw, wl)
    aug = torch_prep(Xraw, wl, stats, device) if args.augment else None
    del Xraw
    if aug is not None:                            # the GPU channels must equal the precomputed ones
        cx, cb = channels_torch(aug["X"][:4096], aug)
        err = max(float((cx.cpu() - torch.from_numpy(Xc[:4096])).abs().max()),
                  float((cb.cpu() - torch.from_numpy(B[:4096])).abs().max()))
        print(f"augmented training: GPU input channels match the precomputed ones to {err:.1e}", flush=True)
        if err > 1e-2:
            sys.exit("GPU channels differ from to_channels(); not training")
    classes = np.array(sorted(df.model_class.unique()))
    y = np.searchsorted(classes, df.model_class.to_numpy()).astype(np.int64)
    w = exp.class_balanced_weights(df.model_class.to_numpy(), df.field_obs.to_numpy())
    fo, fu, folds = df.field_obs.to_numpy(), df.field_uid.to_numpy(), df.fold.to_numpy()
    out = ROOT / "models" / (f"cnn_{args.cv}" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(df):,} pixels, {df.field_obs.nunique():,} field obs, {len(classes)} crops, "
          f"input {Xc.shape[1]}x{Xc.shape[2]} -> {out}", flush=True)

    if args.cv == "spatial" and len(np.unique(folds)) < 2:
        sys.exit("Only one spatial block in this data; use --cv field")
    proba = np.zeros((len(df), len(classes)), dtype=np.float32)
    test_fold = np.full(len(df), -1)
    for k, (tr, te) in enumerate(exp.splits(args.cv, df.model_class.to_numpy(), fu, folds)):
        # validation = 10% of the training fields (whole fields), for early stopping
        gss = GroupShuffleSplit(1, test_size=0.1, random_state=args.seed)
        a, b = next(gss.split(tr, groups=fu[tr]))
        print(f"  fold {k}: train {len(a):,} / val {len(b):,} / test {len(te):,} pixels", flush=True)
        model = train_one(Xc, B, y, w, tr[a], tr[b], len(classes), args, device, aug)
        proba[te] = predict(model, torch.from_numpy(Xc[te]).to(device), torch.from_numpy(B[te]).to(device))
        test_fold[te] = k
        save_checkpoint(out / f"fold_{k}.pt", model, classes, trim, args, stats)
        print(f"  fold {k}: test pixel accuracy {accuracy_score(y[te], proba[te].argmax(1)):.3f} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    # field-level vote
    P = pd.DataFrame(proba, columns=classes)
    P["field_obs"] = fo
    mean = P.groupby("field_obs").mean()
    truth = df.groupby("field_obs").model_class.first().reindex(mean.index)
    fpred = mean.idxmax(axis=1)
    group_of = df.drop_duplicates("model_class").set_index("model_class").crop_group
    metrics = {
        "model": "1D-CNN", "cv": args.cv, "pixels": int(len(df)), "field_observations": int(len(truth)),
        "crops": int(len(classes)), "device": str(device),
        "pixel_accuracy": round(float(accuracy_score(y, proba.argmax(1))), 4),
        "field_accuracy": round(float(accuracy_score(truth, fpred)), 4),
        "field_macro_f1": round(float(f1_score(truth, fpred, average="macro")), 4),
        "group_accuracy": round(float(np.mean(truth.map(group_of).to_numpy() == fpred.map(group_of).to_numpy())), 4),
        "bands": len(trim), "drop_bands": args.drop_bands, "augment": bool(args.augment),
    }
    pr, rc, f1, n = precision_recall_fscore_support(truth, fpred, labels=classes, zero_division=0)
    pd.DataFrame({"crop": classes, "field_precision": pr, "field_recall": rc, "field_f1": f1, "n_field_obs": n}) \
        .round(3).sort_values("field_f1", ascending=False).to_csv(out / "per_class.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    preds = df[["line_id", "field_uid", "field_obs", "model_class", "fold", "row", "col"]].copy()
    preds["pred"] = classes[proba.argmax(1)]
    preds["confidence"] = proba.max(1)
    preds.to_parquet(out / "test_predictions.parquet", index=False)
    fields = (df.assign(test_fold=test_fold).groupby("field_obs")
                .agg(field_uid=("field_uid", "first"), line_id=("line_id", "first"),
                     truth=("model_class", "first"), test_fold=("test_fold", "first"),
                     n_px=("field_uid", "size")).reindex(mean.index))
    fields["pred"] = fpred
    fields["confidence"] = mean.max(axis=1).round(4)
    fields["p_truth"] = [round(float(mean.at[i, t]), 4) for i, t in zip(fields.index, fields.truth)]
    fields.reset_index().to_csv(out / "field_predictions.csv", index=False)
    fields[["field_uid", "test_fold"]].drop_duplicates("field_uid").to_csv(out / "field_folds.csv", index=False)

    print("Training final model on all data ...", flush=True)
    gss = GroupShuffleSplit(1, test_size=0.1, random_state=args.seed)
    a, b = next(gss.split(np.arange(len(df)), groups=fu))
    model = train_one(Xc, B, y, w, a, b, len(classes), args, device, aug)
    save_checkpoint(out / "cnn_final.pt", model, classes, trim, args, stats)
    print(json.dumps(metrics, indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
