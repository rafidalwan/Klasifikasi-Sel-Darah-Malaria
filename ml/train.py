"""Train, calibrate, choose thresholds, evaluate on the held-out patient-level test split.

Usage:  python -m ml.train [--epochs 18] [--max-confident-fn 0.03]

Requires data/cache_64.npz from `python -m ml.prepare_data`.
Writes models/<version>/{model.pt, model_card.json}, reports/evaluation_<version>.md,
reports/failures_test.png.
"""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

from ml.common import CLASSES, IMAGE_SIZE, MalariaCNN, normalize

ROOT = Path(__file__).resolve().parents[1]
VERSION = "malaria-cnn-1.0.0"


# ---------------------------------------------------------------- training
def augment(x: torch.Tensor) -> torch.Tensor:
    """x: NCHW float in [0,1]. Flips, 90° rotations, mild brightness/contrast. Train split only."""
    n = x.shape[0]
    flip_h = torch.rand(n) < 0.5
    x[flip_h] = x[flip_h].flip(3)
    flip_v = torch.rand(n) < 0.5
    x[flip_v] = x[flip_v].flip(2)
    k = torch.randint(0, 4, (n,))
    for r in range(1, 4):
        sel = k == r
        if sel.any():
            x[sel] = torch.rot90(x[sel], r, dims=(2, 3))
    c = torch.empty(n, 1, 1, 1).uniform_(0.85, 1.15)
    b = torch.empty(n, 1, 1, 1).uniform_(-0.05, 0.05)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * c + mean + b).clamp_(0, 1)


def prep(x_uint8, mean, std, train=False):
    x = x_uint8.permute(0, 3, 1, 2).float() / 255.0
    if train:
        x = augment(x)
    m = torch.tensor(mean).view(1, 3, 1, 1)
    s = torch.tensor(std).view(1, 3, 1, 1)
    return (x - m) / s


@torch.no_grad()
def logits_of(model, x_uint8, mean, std, bs=512):
    model.eval()
    return torch.cat([model(normalize(x_uint8[i:i + bs], mean, std)) for i in range(0, len(x_uint8), bs)])


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


# ---------------------------------------------------------------- metrics
def binary_metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    auroc = roc_auc_score(y, p) if len(set(y.tolist())) == 2 else float("nan")
    return {"sensitivity": sens, "specificity": spec, "precision": prec, "f1": f1, "auroc": auroc,
            "accuracy": (tp + tn) / len(y), "confusion_matrix": {"tp": tp, "fn": fn, "tn": tn, "fp": fp}}


def abstain_metrics(y, p, t_low, t_high):
    """Three-way rule used by the app: p>=t_high Parasitized, p<=t_low Uninfected, else inconclusive."""
    pos = p >= t_high; neg = p <= t_low; decided = pos | neg
    n_par = max(int((y == 1).sum()), 1); n_uninf = max(int((y == 0).sum()), 1)
    return {
        "coverage": float(decided.mean()),
        "inconclusive_rate": float(1 - decided.mean()),
        "sensitivity_decided": float((pos & (y == 1)).sum() / max(((y == 1) & decided).sum(), 1)),
        "specificity_decided": float((neg & (y == 0)).sum() / max(((y == 0) & decided).sum(), 1)),
        # A parasitized cell is "missed" only if it gets a confident Uninfected; inconclusive goes to a human.
        "confident_false_negative_rate": float((neg & (y == 1)).sum() / n_par),
        "confident_false_positive_rate": float((pos & (y == 0)).sum() / n_uninf),
    }


def cluster_bootstrap(y, p, groups, t_low, t_high, reps=1000, seed=0):
    """95% CIs resampling whole patients (cells from one patient are correlated)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    samples = []
    for _ in range(reps):
        idx = np.concatenate([idx_by_group[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        m = binary_metrics(y[idx], p[idx]); m.pop("confusion_matrix")
        m.update(abstain_metrics(y[idx], p[idx], t_low, t_high))
        samples.append(m)
    return {k: [float(np.nanpercentile([s[k] for s in samples], 2.5)),
                float(np.nanpercentile([s[k] for s in samples], 97.5))] for k in samples[0]}


def ece(y, p, bins=15):
    conf = np.maximum(p, 1 - p); correct = ((p >= 0.5).astype(int) == y)
    edges = np.linspace(0.5, 1.0, bins + 1); total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if sel.any():
            total += sel.mean() * abs(conf[sel].mean() - correct[sel].mean())
    return float(total)


def montage(x_uint8, idxs, scores, path, cols=8):
    tiles = []
    for i in idxs:
        tiles.append(Image.fromarray(x_uint8[i]).resize((128, 128), Image.NEAREST))
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 128, rows * 128), (40, 40, 40))
    for j, t in enumerate(tiles):
        sheet.paste(t, ((j % cols) * 128, (j // cols) * 128))
    sheet.save(path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-confident-fn", type=float, default=0.03,
                    help="max share of val Parasitized cells allowed to get a confident Uninfected")
    ap.add_argument("--min-confidence", type=float, default=0.80)
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    torch.set_num_threads(os.cpu_count() or 4)
    cache = np.load(ROOT / "data" / f"cache_{IMAGE_SIZE}.npz")
    X, Y, S, G, R = (cache[k] for k in ("x", "y", "split", "group", "relpath"))
    tr, va, te = (np.flatnonzero(S == s) for s in ("train", "val", "test"))
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}")

    xt = torch.from_numpy(X); yt = torch.from_numpy(Y)
    mean = (X[tr].reshape(-1, 3).mean(0) / 255).tolist()
    std = (X[tr].reshape(-1, 3).std(0) / 255).tolist()

    model = MalariaCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(tr) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.2)

    best = (float("inf"), None, -1); history = []
    for epoch in range(args.epochs):
        model.train(); t0 = time.time(); perm = torch.from_numpy(np.random.permutation(tr)); run = 0.0
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            loss = F.cross_entropy(model(prep(xt[b], mean, std, train=True)), yt[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            run += loss.item() * len(b)
        lv = logits_of(model, xt[va], mean, std)
        val_loss = F.cross_entropy(lv, yt[va]).item()
        val_auc = roc_auc_score(Y[va], lv.softmax(1)[:, 1].numpy())
        history.append({"epoch": epoch + 1, "train_loss": run / len(tr), "val_loss": val_loss, "val_auroc": val_auc})
        print(f"epoch {epoch + 1:2d}  train {run / len(tr):.4f}  val {val_loss:.4f}  auroc {val_auc:.4f}  {time.time() - t0:.0f}s", flush=True)
        if val_loss < best[0]:
            best = (val_loss, {k: v.clone() for k, v in model.state_dict().items()}, epoch + 1)
    model.load_state_dict(best[1])
    print(f"best epoch {best[2]}")

    # ---- calibration + thresholds (validation split only) ----
    lv = logits_of(model, xt[va], mean, std)
    T = fit_temperature(lv, yt[va])
    pv = (lv / T).softmax(1)[:, 1].numpy()
    q = float(np.quantile(pv[Y[va] == 1], args.max_confident_fn))
    t_low = float(min(1 - args.min_confidence, q))
    t_high = float(args.min_confidence)
    print(f"temperature {T:.3f}  t_low {t_low:.4f}  t_high {t_high:.2f}")

    # ---- independent test evaluation ----
    lt = logits_of(model, xt[te], mean, std)
    pt_raw = lt.softmax(1)[:, 1].numpy(); pt = (lt / T).softmax(1)[:, 1].numpy()
    yte, gte = Y[te], G[te]
    test = {"at_threshold_0_5": binary_metrics(yte, pt), "abstention": abstain_metrics(yte, pt, t_low, t_high),
            "ece_raw": ece(yte, pt_raw), "ece_calibrated": ece(yte, pt),
            "ci95_patient_bootstrap": cluster_bootstrap(yte, pt, gte, t_low, t_high),
            "n_images": int(len(te)), "n_patients": int(len(np.unique(gte))),
            "class_counts": {c: int((yte == i).sum()) for i, c in enumerate(CLASSES)}}
    val = {"at_threshold_0_5": binary_metrics(Y[va], pv), "abstention": abstain_metrics(Y[va], pv, t_low, t_high)}

    # ---- single-image latency (model forward incl. normalize, CPU, 1 thread pool as configured) ----
    lat = []
    with torch.no_grad():
        for i in te[:300]:
            t0 = time.perf_counter(); model(normalize(xt[i:i + 1], mean, std)); lat.append((time.perf_counter() - t0) * 1000)
    latency = {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95))}

    # ---- failure analysis ----
    fn_idx = np.flatnonzero((yte == 1) & (pt < 0.5)); fp_idx = np.flatnonzero((yte == 0) & (pt >= 0.5))
    fn_idx = fn_idx[np.argsort(pt[fn_idx])][:16]; fp_idx = fp_idx[np.argsort(-pt[fp_idx])][:16]
    (ROOT / "reports").mkdir(exist_ok=True)
    montage(X[te], list(fn_idx) + list(fp_idx), pt, ROOT / "reports" / "failures_test.png")
    per_patient = []
    for g in np.unique(gte):
        sel = gte == g
        err = float(((pt[sel] >= 0.5).astype(int) != yte[sel]).mean())
        per_patient.append({"patient": str(g), "images": int(sel.sum()), "error_rate": err})
    per_patient.sort(key=lambda d: -d["error_rate"])
    failures = {
        "worst_false_negatives": [{"file": str(R[te][i]), "score": float(pt[i])} for i in fn_idx],
        "worst_false_positives": [{"file": str(R[te][i]), "score": float(pt[i])} for i in fp_idx],
        "patients_highest_error": per_patient[:10],
    }

    # ---- artifacts ----
    out = ROOT / "models" / VERSION; out.mkdir(parents=True, exist_ok=True)
    torch.save(best[1], out / "model.pt")
    manifest_sha = hashlib.sha256((ROOT / "data" / "manifest.csv").read_bytes()).hexdigest()
    m05 = test["at_threshold_0_5"]
    card = {
        "version": VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "classes": CLASSES, "positive_class": "Parasitized",
        "architecture": "MalariaCNN (4 conv blocks 32-64-128-192, GAP, dropout 0.3)",
        "parameters": sum(p.numel() for p in model.parameters()),
        "preprocessing": {"color": "RGB", "pad_to_square": "black", "resize": [IMAGE_SIZE, IMAGE_SIZE],
                          "resample": "bilinear", "scale": "1/255", "mean": mean, "std": std},
        "calibration": {"method": "temperature scaling on validation split", "temperature": T},
        "thresholds": {"uninfected_max_score": t_low, "parasitized_min_score": t_high,
                       "rule": "score = calibrated P(Parasitized); score >= parasitized_min_score -> Parasitized; "
                               "score <= uninfected_max_score -> Uninfected; otherwise inconclusive",
                       "selection": f"validation split: uninfected_max_score = min({1 - args.min_confidence:.2f}, "
                                    f"{args.max_confident_fn:.0%} quantile of Parasitized scores); "
                                    f"parasitized_min_score = min confidence {args.min_confidence:.2f}"},
        "data": {"manifest_sha256": manifest_sha, "split": "patient-level (C<n> filename prefix), seed 42, 70/15/15",
                 "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te))},
        "training": {"epochs": args.epochs, "best_epoch": best[2], "batch_size": args.batch_size, "lr": args.lr,
                     "optimizer": "AdamW wd=1e-4, OneCycle", "augmentation": "flip h/v, rot90, brightness/contrast",
                     "history": history},
        "evaluation": {"validation": val, "test": test, "latency_cpu_forward": latency},
        "quality_gate": {"target": "sensitivity >= 0.95 and specificity >= 0.90 (internal experiment target)",
                         "passed_at_0_5": bool(m05["sensitivity"] >= 0.95 and m05["specificity"] >= 0.90)},
        "failure_analysis": failures,
        "supported_input": supported_input(),
        "intended_use": "Demonstrasi/riset. Klasifikasi biner citra sel tunggal terpotong; bukan diagnosis.",
        "limitations": ["Satu sumber dataset; belum diuji pada mikroskop/laboratorium lain.",
                        "Tidak menghitung parasit, menentukan spesies, stadium, atau keparahan.",
                        "Skor terkalibrasi pada data validasi, bukan probabilitas klinis."],
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    write_report(card)
    print(json.dumps({"test_at_0_5": {k: v for k, v in m05.items()}, "abstention": test["abstention"],
                      "ece": [test["ece_raw"], test["ece_calibrated"]], "latency": latency}, indent=1))


def supported_input():
    """Input domain derived from the training data (full range, slightly padded). Outside -> inconclusive in the app."""
    a = json.loads((ROOT / "reports" / "data_audit.json").read_text(encoding="utf-8"))
    return {
        "min_side_px": int(min(a["width"]["p0"], a["height"]["p0"]) * 0.8),
        "max_side_px": int(max(a["width"]["p100"], a["height"]["p100"]) * 1.25),
        "max_aspect_ratio": round(a["aspect_ratio"]["p100"] * 1.1, 2),
        "min_border_dark_fraction": round(a["border_dark_fraction"]["p0"] * 0.85, 2),
        "description": "Citra satu sel darah terpotong dengan latar hitam, seperti dataset pelatihan.",
    }


def write_report(card):
    t = card["evaluation"]["test"]; m = t["at_threshold_0_5"]; a = t["abstention"]; ci = t["ci95_patient_bootstrap"]
    cm = m["confusion_matrix"]; th = card["thresholds"]

    def row(name, key, src):
        return f"| {name} | {src[key]:.4f} | {ci[key][0]:.4f} – {ci[key][1]:.4f} |"

    lines = [
        f"# Evaluasi model `{card['version']}`", "",
        f"Dilatih: {card['trained_at']} · manifest sha256 `{card['data']['manifest_sha256'][:16]}…`", "",
        f"Test set independen: **{t['n_images']} citra dari {t['n_patients']} pasien** "
        f"(tidak ada pasien yang sama dengan train/val). Komposisi: {t['class_counts']}.", "",
        "## Ambang 0,5 (semua citra dipaksa ke satu kelas)", "",
        "| Metrik | Nilai | IK 95% (bootstrap per pasien) |", "|---|---|---|",
        row("Sensitivitas (Parasitized)", "sensitivity", m), row("Spesifisitas (Uninfected)", "specificity", m),
        row("Precision", "precision", m), row("F1", "f1", m), row("AUROC", "auroc", m), row("Akurasi", "accuracy", m), "",
        "Confusion matrix (baris = label, kolom = prediksi):", "",
        "| | Pred. Parasitized | Pred. Uninfected |", "|---|---|---|",
        f"| **Parasitized** | {cm['tp']} | {cm['fn']} |", f"| **Uninfected** | {cm['fp']} | {cm['tn']} |", "",
        f"Gerbang internal (sens ≥ 0,95 & spes ≥ 0,90): **{'LULUS' if card['quality_gate']['passed_at_0_5'] else 'TIDAK LULUS'}**", "",
        "## Aturan aplikasi dengan status tidak meyakinkan", "",
        f"Skor = P(Parasitized) terkalibrasi (temperature = {card['calibration']['temperature']:.3f}). "
        f"Parasitized bila skor ≥ {th['parasitized_min_score']:.2f}; Uninfected bila skor ≤ {th['uninfected_max_score']:.4f}; "
        "selain itu **Tidak meyakinkan**.", "",
        "| Metrik | Nilai | IK 95% |", "|---|---|---|",
        row("Cakupan (diputuskan)", "coverage", a), row("Tidak meyakinkan", "inconclusive_rate", a),
        row("Sensitivitas pada yang diputuskan", "sensitivity_decided", a),
        row("Spesifisitas pada yang diputuskan", "specificity_decided", a),
        row("Salah negatif yakin / semua Parasitized", "confident_false_negative_rate", a),
        row("Salah positif yakin / semua Uninfected", "confident_false_positive_rate", a), "",
        f"Kalibrasi (ECE): sebelum {t['ece_raw']:.4f} → sesudah {t['ece_calibrated']:.4f}.", "",
        f"Latensi forward CPU per citra: p50 {card['evaluation']['latency_cpu_forward']['p50_ms']:.1f} ms, "
        f"p95 {card['evaluation']['latency_cpu_forward']['p95_ms']:.1f} ms.", "",
        "## Analisis kegagalan", "",
        "`failures_test.png`: 16 salah negatif terburuk (baris atas) lalu 16 salah positif terburuk.", "",
        "| Pasien | Citra | Error rate |", "|---|---|---|",
        *[f"| {p['patient']} | {p['images']} | {p['error_rate']:.3f} |" for p in card["failure_analysis"]["patients_highest_error"]],
        "", "## Keterbatasan", "", *[f"- {x}" for x in card["limitations"]],
        "- Angka di atas hanya berlaku untuk distribusi dataset ini; bukan klaim kinerja klinis.",
    ]
    (ROOT / "reports" / f"evaluation_{card['version']}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
