"""Copy a few test-split images into app/samples for the demo picker (neutral file names).

Usage:  python -m ml.export_samples [--per-class 3] [--data-dir PATH]
"""
import argparse
import csv
import json
import random
import shutil
from pathlib import Path

from ml.prepare_data import DEFAULT_DATA, ROOT

OUT = ROOT / "app" / "samples"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    args = ap.parse_args()

    with open(ROOT / "data" / "manifest.csv", encoding="utf-8") as f:
        test = [r for r in csv.DictReader(f) if r["split"] == "test"]
    rng = random.Random(7)
    picks = []
    for label in ("Parasitized", "Uninfected"):
        picks += rng.sample([r for r in test if r["label"] == label], args.per_class)
    rng.shuffle(picks)

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("sample-*.png"):
        old.unlink()
    meta = []
    for i, r in enumerate(picks, 1):
        name = f"sample-{i}.png"
        shutil.copyfile(args.data_dir / r["relpath"], OUT / name)
        meta.append({"file": name, "label": r["label"]})
    (OUT / "samples.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {len(meta)} samples to {OUT}")


if __name__ == "__main__":
    main()

