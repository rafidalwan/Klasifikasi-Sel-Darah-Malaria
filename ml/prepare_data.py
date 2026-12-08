"""Data audit + patient-level split + preprocessed cache.

Usage:  python -m ml.prepare_data [--data-dir PATH]

Outputs
  data/manifest.csv        one row per kept image: relpath,label,group,split,md5,width,height
  data/cache_64.npz        preprocessed uint8 arrays (same transform as inference)
  reports/data_audit.json  counts, duplicates, size stats, split summary

Split unit: the "C<n>" prefix of each filename. The dataset has 200 such IDs, matching the
150 infected + 50 healthy patients described for the NIH malaria cell set, so we treat it as
the patient/slide ID and never let one ID appear in more than one split (PRD section 9).
"""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ml.common import CLASSES, IMAGE_SIZE, to_square_uint8

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path(r"D:\project\[AI-ML] PlasmoID Bootcamp Malaria\dataset malaria\dataset\cell_images")
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


def border_dark_fraction(arr: np.ndarray, ring: int = 3) -> float:
    """Share of near-black pixels on the outer ring. Cropped cells sit on a black background."""
    edge = np.concatenate([arr[:ring].reshape(-1, 3), arr[-ring:].reshape(-1, 3),
                           arr[:, :ring].reshape(-1, 3), arr[:, -ring:].reshape(-1, 3)])
    return float((edge.max(axis=1) < 20).mean())


def inspect(path: Path, label: str, data_dir: Path):
    raw = path.read_bytes()
    try:
        with Image.open(path) as im:
            im.load()
            rgb = np.asarray(im.convert("RGB"))
            small = to_square_uint8(im)
    except Exception as exc:  # unreadable file -> excluded, reported
        return {"relpath": path.relative_to(data_dir).as_posix(), "error": str(exc)}
    m = re.match(r"^(C\d+)", path.name)
    return {
        "relpath": path.relative_to(data_dir).as_posix(), "label": label,
        "group": m.group(1) if m else "UNKNOWN", "md5": hashlib.md5(raw).hexdigest(),
        "width": rgb.shape[1], "height": rgb.shape[0],
        "border_dark": border_dark_fraction(rgb), "pixels": small,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    args = ap.parse_args()
    data_dir = args.data_dir

    files, ignored = [], []
    for label in CLASSES:
        for p in sorted((data_dir / label).iterdir()):
            (files if p.suffix.lower() == ".png" else ignored).append((p, label))
    print(f"found {len(files)} png, ignoring {len(ignored)} non-image files")

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda t: inspect(t[0], t[1], data_dir), files))
    unreadable = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]

    # --- exact duplicates (byte-identical) ---
    by_md5 = defaultdict(list)
    for r in rows:
        by_md5[r["md5"]].append(r)
    conflicting, dropped_dupes = 0, 0
    parent = {}  # union-find over groups, so cross-patient duplicates land in one split

    def find(g):
        parent.setdefault(g, g)
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    kept = []
    for dup in by_md5.values():
        if len({r["label"] for r in dup}) > 1:
            conflicting += len(dup)  # same pixels, two labels -> label is unreliable, drop all
            continue
        for r in dup[1:]:
            parent[find(r["group"])] = find(dup[0]["group"])
        dropped_dupes += len(dup) - 1
        kept.append(dup[0])
    for r in kept:
        r["unit"] = find(r["group"])

    # --- patient-level split, stratified by whether the patient has any parasitized cell ---
    unit_labels = defaultdict(set)
    for r in kept:
        unit_labels[r["unit"]].add(r["label"])
    infected = sorted(u for u, ls in unit_labels.items() if "Parasitized" in ls)
    healthy = sorted(u for u, ls in unit_labels.items() if "Parasitized" not in ls)
    rng = random.Random(SEED)
    unit_split = {}
    for units in (infected, healthy):
        rng.shuffle(units)
        n_train = round(len(units) * SPLIT_FRACTIONS["train"])
        n_val = round(len(units) * SPLIT_FRACTIONS["val"])
        for i, u in enumerate(units):
            unit_split[u] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    for r in kept:
        r["split"] = unit_split[r["unit"]]

    # --- write manifest + cache ---
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    cols = ["relpath", "label", "group", "split", "md5", "width", "height"]
    with open(ROOT / "data" / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    np.savez_compressed(
        ROOT / "data" / f"cache_{IMAGE_SIZE}.npz",
        x=np.stack([r["pixels"] for r in kept]),
        y=np.array([CLASSES.index(r["label"]) for r in kept], dtype=np.int64),
        split=np.array([r["split"] for r in kept]),
        group=np.array([r["unit"] for r in kept]),
        relpath=np.array([r["relpath"] for r in kept]),
    )

    def pct(vals):
        return {f"p{q}": float(np.percentile(vals, q)) for q in (0, 1, 5, 50, 95, 99, 100)}

    summary = defaultdict(lambda: {"images": Counter(), "patients": 0})
    for u, s in unit_split.items():
        summary[s]["patients"] += 1
    for r in kept:
        summary[r["split"]]["images"][r["label"]] += 1
    audit = {
        "data_dir": str(data_dir),
        "png_found": len(files),
        "ignored_non_image": [p.name for p, _ in ignored],
        "unreadable": unreadable,
        "exact_duplicates_dropped": dropped_dupes,
        "conflicting_label_duplicates_dropped": conflicting,
        "kept": len(kept),
        "patients": {"infected": len(infected), "healthy": len(healthy)},
        "class_counts": dict(Counter(r["label"] for r in kept)),
        "width": pct([r["width"] for r in kept]),
        "height": pct([r["height"] for r in kept]),
        "aspect_ratio": pct([max(r["width"], r["height"]) / min(r["width"], r["height"]) for r in kept]),
        "border_dark_fraction": pct([r["border_dark"] for r in kept]),
        "split_seed": SEED,
        "splits": {s: {"patients": v["patients"], "images": dict(v["images"])} for s, v in summary.items()},
    }
    (ROOT / "reports" / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ("kept", "exact_duplicates_dropped", "conflicting_label_duplicates_dropped",
                                            "patients", "splits", "width", "height", "aspect_ratio",
                                            "border_dark_fraction")}, indent=1))


if __name__ == "__main__":
    main()

