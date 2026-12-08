"""Run:  python -m unittest discover -s tests -v"""
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from app.inference import Classifier
from app.server import create_app
from ml.common import MalariaCNN, to_square_uint8

ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL = ROOT / "models" / "malaria-cnn-1.0.0"


def cell_png(size=(130, 124), bg=(0, 0, 0), fmt="PNG") -> bytes:
    """Synthetic 'cell': pink disc on a black background, like the dataset crops."""
    img = Image.new("RGB", size, bg)
    w, h = size
    ImageDraw.Draw(img).ellipse((8, 8, w - 8, h - 8), fill=(205, 140, 170))
    buf = io.BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


def make_model_dir(tmp: Path) -> Path:
    torch.manual_seed(0)
    torch.save(MalariaCNN().state_dict(), tmp / "model.pt")
    card = {
        "version": "test-model", "trained_at": "2026-01-01T00:00:00+00:00", "classes": ["Uninfected", "Parasitized"],
        "preprocessing": {"resize": [64, 64], "mean": [0.5, 0.4, 0.4], "std": [0.3, 0.3, 0.3]},
        "calibration": {"temperature": 1.0},
        "thresholds": {"uninfected_max_score": 0.2, "parasitized_min_score": 0.8},
        "supported_input": {"min_side_px": 32, "max_side_px": 490, "max_aspect_ratio": 2.85,
                            "min_border_dark_fraction": 0.48, "description": "test"},
        "intended_use": "test", "limitations": [], "quality_gate": {"passed_at_0_5": False},
        "evaluation": {"test": {"n_images": 0, "n_patients": 0, "at_threshold_0_5": {}, "abstention": {},
                                "ci95_patient_bootstrap": {}}},
    }
    (tmp / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    return tmp


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.model_dir = make_model_dir(self.tmp)
        self.log = self.tmp / "ops.jsonl"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def client(self, t_low=None, t_high=None, **cfg):
        clf = Classifier(self.model_dir, t_low, t_high)
        cfg.setdefault("OPS_LOG", str(self.log))
        cfg.setdefault("RATE_LIMIT_PER_MIN", 1000)
        return create_app(clf, **cfg).test_client()

    def post(self, c, data, ctype="image/png"):
        return c.post("/api/analyze", data=data, headers={"Content-Type": ctype})

    def test_valid_png_returns_result(self):
        r = self.post(self.client(), cell_png())
        self.assertEqual(r.status_code, 200, r.json)
        body = r.json
        self.assertIn(body["status"], {"parasitized", "uninfected", "inconclusive"})
        self.assertAlmostEqual(body["scores"]["Parasitized"] + body["scores"]["Uninfected"], 1.0, places=5)
        self.assertEqual(body["out_of_domain"], [])
        self.assertTrue(body["domain_checks"]["size_ok"])
        self.assertTrue(body["domain_checks"]["aspect_ok"])
        self.assertTrue(body["domain_checks"]["border_ok"])
        self.assertEqual(len(body["cam_grid"]), 16)
        self.assertEqual(len(body["cam_grid"][0]), 16)
        self.assertTrue(body["preprocessed_preview"].startswith("data:image/png;base64,"))
        self.assertIn("clahe", body["pipeline_stages"])
        self.assertIn("segmentation", body["pipeline_stages"])
        self.assertIn("cam_overlay", body["pipeline_stages"])
        self.assertIn("circularity", body["image_features"])
        self.assertIn("laplacian_variance", body["image_features"])
        self.assertIn("0°", body["tta"]["angles"])
        self.assertGreater(body["processing_ms"], 0)
        self.assertEqual(body["model_version"], "test-model")

    def test_valid_jpeg_accepted(self):
        r = self.post(self.client(), cell_png(fmt="JPEG"), "image/jpeg")
        self.assertEqual(r.status_code, 200, r.json)

    def test_unsupported_type_rejected_without_prediction(self):
        buf = io.BytesIO()
        Image.new("RGB", (100, 100)).save(buf, "GIF")
        for data in (buf.getvalue(), b"hello world, not an image"):
            r = self.post(self.client(), data)
            self.assertEqual(r.status_code, 415)
            self.assertEqual(r.json["error"]["code"], "unsupported_type")
            self.assertNotIn("status", r.json)

    def test_corrupt_and_empty_rejected(self):
        r = self.post(self.client(), cell_png()[:60])
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json["error"]["code"], "corrupt")
        r = self.post(self.client(), b"")
        self.assertEqual(r.json["error"]["code"], "empty")

    def test_too_large_rejected(self):
        c = self.client(MAX_UPLOAD_MB=0.001)  # ~1 KB
        r = self.post(c, cell_png() + b"\0" * 4096)
        self.assertEqual(r.status_code, 413)
        self.assertEqual(r.json["error"]["code"], "too_large")

    def test_below_threshold_is_inconclusive(self):
        r = self.post(self.client(t_low=-1.0, t_high=2.0), cell_png())
        self.assertEqual(r.json["status"], "inconclusive")
        r = self.post(self.client(t_low=-1.0, t_high=0.0), cell_png())
        self.assertEqual(r.json["status"], "parasitized")
        r = self.post(self.client(t_low=1.0, t_high=2.0), cell_png())
        self.assertEqual(r.json["status"], "uninfected")

    def test_out_of_domain_forces_inconclusive(self):
        c = self.client(t_low=-1.0, t_high=0.0)  # would otherwise always be Parasitized
        blank = io.BytesIO()
        Image.new("RGB", (130, 130), (0, 0, 0)).save(blank, "PNG")
        non_giemsa = io.BytesIO()
        im = Image.new("RGB", (130, 130), (0, 0, 0))
        ImageDraw.Draw(im).ellipse((15, 15, 115, 115), fill=(210, 160, 40))  # golden/yellow object, not Giemsa
        im.save(non_giemsa, "PNG")
        for data in (cell_png(bg=(255, 255, 255)), cell_png(size=(1000, 1000)),
                     cell_png(size=(300, 60)), blank.getvalue(), non_giemsa.getvalue()):
            r = self.post(c, data)
            self.assertEqual(r.json["status"], "inconclusive")
            self.assertTrue(r.json["out_of_domain"])

    def test_rate_limit(self):
        c = self.client(RATE_LIMIT_PER_MIN=2)
        codes = [self.post(c, cell_png()).status_code for _ in range(3)]
        self.assertEqual(codes, [200, 200, 429])

    def test_ops_log_has_no_image_or_identity_data(self):
        c = self.client()
        self.post(c, cell_png())
        self.post(c, b"junk")
        lines = [json.loads(l) for l in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 2)
        allowed = {"ts", "request_id", "outcome", "http_status", "total_ms", "inference_ms", "model_version"}
        for line in lines:
            self.assertLessEqual(set(line), allowed)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["model.pt", "model_card.json", "ops.jsonl"])

    def test_pages_and_headers(self):
        c = self.client()
        r = c.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Bukan diagnosis", r.get_data(as_text=True))
        self.assertIn("Content-Security-Policy", r.headers)
        cfg = c.get("/api/config").json
        self.assertEqual(cfg["model"]["version"], "test-model")
        self.assertEqual(c.get("/api/config").headers["Cache-Control"], "no-store")


class PreprocessTests(unittest.TestCase):
    def test_pad_and_resize(self):
        img = Image.open(io.BytesIO(cell_png((100, 50))))
        a = to_square_uint8(img, 64)
        self.assertEqual(a.shape, (64, 64, 3))
        self.assertEqual(a.dtype, np.uint8)
        self.assertTrue((a[0] == 0).all())  # padded rows are black
        np.testing.assert_array_equal(a, to_square_uint8(img, 64))


@unittest.skipUnless((REAL_MODEL / "model.pt").exists(), "trained model not present")
class RealModelTests(unittest.TestCase):
    def test_demo_samples(self):
        clf = Classifier(REAL_MODEL)
        samples = json.loads((ROOT / "app" / "samples" / "samples.json").read_text(encoding="utf-8"))
        wrong = 0
        for s in samples:
            with Image.open(ROOT / "app" / "samples" / s["file"]) as im:
                res = clf.predict(im)
            self.assertEqual(res["out_of_domain"], [])
            wrong += res["status"] not in ("inconclusive", s["label"].lower())
        self.assertLessEqual(wrong, 1)


if __name__ == "__main__":
    unittest.main()

