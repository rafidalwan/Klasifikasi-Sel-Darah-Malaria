"""Model loading + digital image processing pipeline + validation + prediction.

No uploaded image bytes ever touch disk.
"""
import base64
import io
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from ml.common import CLASSES, MalariaCNN, normalize, to_square_uint8

Image.MAX_IMAGE_PIXELS = 4096 * 4096  # refuse decompression bombs before decoding

ALLOWED_FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg"}
MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")


class InputError(ValueError):
    """Bad upload. `code` is stable for the UI/logs; `message` is shown to the user (Indonesian)."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def decode_image(data: bytes) -> Image.Image:
    if not data:
        raise InputError("empty", "Berkas kosong. Pilih citra PNG atau JPG.")
    if not data.startswith(MAGIC):
        raise InputError("unsupported_type", "Format tidak didukung. Gunakan berkas PNG, JPG, atau JPEG.", 415)
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()  # structural check (truncated / corrupt)
        img = Image.open(io.BytesIO(data))
        if img.format not in ALLOWED_FORMATS:
            raise InputError("unsupported_type", "Format tidak didukung. Gunakan berkas PNG, JPG, atau JPEG.", 415)
        img.load()
    except InputError:
        raise
    except Image.DecompressionBombError:
        raise InputError("too_many_pixels", "Dimensi citra terlalu besar. Gunakan citra satu sel yang terpotong.", 413)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise InputError("corrupt", "Berkas tidak dapat dibaca atau rusak. Ekspor ulang citra lalu unggah kembali.")
    return img


def _encode_png_b64(arr_uint8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_uint8).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def analyze_image_processing_pipeline(rgb_orig: np.ndarray, sq_64: np.ndarray, cam_grid: list[list[float]], sq_128: np.ndarray | None = None) -> dict:
    """Classical digital image processing pipeline (CLAHE, Otsu segmentation, morphology, feature extraction)."""
    # Work at 128x128 for crisp visual overlays
    vis_size = 128
    if sq_128 is None:
        sq_128 = cv2.resize(sq_64, (vis_size, vis_size), interpolation=cv2.INTER_LINEAR)

    # 1. CLAHE on CIE-LAB luminance channel to enhance Giemsa chromatin contrast
    lab = cv2.cvtColor(sq_128, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_clahe = clahe.apply(l_ch)
    clahe_rgb = cv2.cvtColor(cv2.merge([l_clahe, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

    # 2. Otsu segmentation + morphological closing to isolate the erythrocyte mask
    gray = cv2.cvtColor(sq_128, cv2.COLOR_RGB2GRAY)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cell_mask = np.zeros_like(closed)
    area_px, perimeter_px, circularity = 0.0, 0.0, 0.0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(cell_mask, [largest], -1, 255, thickness=cv2.FILLED)
        area_px = float(cv2.contourArea(largest))
        perimeter_px = float(cv2.arcLength(largest, True))
        if perimeter_px > 0:
            circularity = min(1.0, (4.0 * math.pi * area_px) / (perimeter_px ** 2))

    # 3. Candidate chromatin/inclusion detection inside eroded cell interior
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    inner_mask = cv2.erode(cell_mask, erode_k, iterations=1) > 0
    cell_bool = cell_mask > 0
    cell_pixels = max(int(cell_bool.sum()), 1)

    # Giemsa inclusions absorb green strongly and shift toward deep violet/magenta
    r_f = sq_128[:, :, 0].astype(np.float32)
    g_f = sq_128[:, :, 1].astype(np.float32)
    b_f = sq_128[:, :, 2].astype(np.float32)
    stain_index = (r_f + b_f) * 0.5 - g_f  # higher where purple/magenta stain is strong
    if inner_mask.any():
        inner_g = g_f[inner_mask]
        g_med, g_std = float(np.median(inner_g)), float(np.std(inner_g))
        # Dark + violet relative to the cell cytoplasm median
        inc_mask = inner_mask & (g_f < (g_med - max(12.0, 1.35 * g_std))) & (stain_index > np.median(stain_index[inner_mask]) + 6.0)
    else:
        inc_mask = np.zeros_like(inner_mask)

    inclusion_ratio = float(inc_mask.sum() / max(int(inner_mask.sum()), 1))

    # Render segmentation + inclusion overlay image
    seg_vis = sq_128.copy()
    if contours:
        cv2.drawContours(seg_vis, [max(contours, key=cv2.contourArea)], -1, (45, 212, 191), 2)
    inc_u8 = (inc_mask.astype(np.uint8)) * 255
    inc_contours, _ = cv2.findContours(inc_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(seg_vis, inc_contours, -1, (255, 214, 10), 2)

    # 4. Render blended CAM overlay image
    cam_np = np.array(cam_grid, dtype=np.float32)
    cam_128 = cv2.resize(cam_np, (vis_size, vis_size), interpolation=cv2.INTER_CUBIC)
    cam_u8 = np.clip(cam_128 * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    alpha = (cam_128[:, :, None] * 0.62) * (cell_bool[:, :, None].astype(np.float32) * 0.85 + 0.15)
    cam_vis = np.clip(sq_128.astype(np.float32) * (1.0 - alpha) + heat_rgb.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    # 5. Focus sharpness (Laplacian variance on original grayscale) & color statistics
    orig_gray = cv2.cvtColor(rgb_orig, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(orig_gray, cv2.CV_64F).var())
    mean_rgb = [round(float(sq_128[:, :, c][cell_bool].mean()), 1) if cell_bool.any() else 0.0 for c in range(3)]

    return {
        "stages": {
            "preprocessed": _encode_png_b64(sq_64),
            "clahe": _encode_png_b64(clahe_rgb),
            "segmentation": _encode_png_b64(seg_vis),
            "cam_overlay": _encode_png_b64(cam_vis),
        },
        "features": {
            "cell_area_ratio": round(float(cell_pixels / (vis_size * vis_size)), 3),
            "circularity": round(circularity, 3),
            "inclusion_ratio": round(inclusion_ratio, 4),
            "inclusion_Regions": len(inc_contours),
            "laplacian_variance": round(lap_var, 1),
            "mean_rgb": mean_rgb,
        },
    }


class Classifier:
    def __init__(self, model_dir: Path, uninfected_max_score=None, parasitized_min_score=None):
        self.card = json.loads((model_dir / "model_card.json").read_text(encoding="utf-8"))
        self.model = MalariaCNN(len(CLASSES))
        self.model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
        self.model.eval()
        pp = self.card["preprocessing"]
        self.mean, self.std, self.size = pp["mean"], pp["std"], pp["resize"][0]
        self.temperature = self.card["calibration"]["temperature"]
        th = self.card["thresholds"]
        self.t_low = th["uninfected_max_score"] if uninfected_max_score is None else uninfected_max_score
        self.t_high = th["parasitized_min_score"] if parasitized_min_score is None else parasitized_min_score
        self.domain = self.card["supported_input"]

    def inspect_domain(self, img: Image.Image) -> tuple[list[str], dict]:
        """Checks that the upload looks like the training data (single cropped cell on black)."""
        d, (w, h) = self.domain, img.size
        issues = []
        size_ok = d["min_side_px"] <= min(w, h) and max(w, h) <= d["max_side_px"]
        if not size_ok:
            issues.append(f"ukuran {w}×{h} px di luar rentang {d['min_side_px']}–{d['max_side_px']} px")
        aspect = round(max(w, h) / max(min(w, h), 1), 2)
        aspect_ok = aspect <= d["max_aspect_ratio"]
        if not aspect_ok:
            issues.append("rasio sisi tidak seperti citra satu sel")
        rgb = np.asarray(img.convert("RGB"))
        r = 3
        edge = np.concatenate([rgb[:r].reshape(-1, 3), rgb[-r:].reshape(-1, 3),
                               rgb[:, :r].reshape(-1, 3), rgb[:, -r:].reshape(-1, 3)])
        border_dark = float((edge.max(axis=1) < 20).mean())
        border_ok = border_dark >= d["min_border_dark_fraction"]
        if not border_ok:
            issues.append("latar tepi tidak gelap seperti citra sel terpotong")

        # Check foreground coverage & Giemsa stain color profile (blocks blank images and non-Giemsa objects like food/landscapes)
        fg_mask = rgb.max(axis=2) >= 20
        fg_fraction = float(fg_mask.mean())
        fg_ok = 0.10 <= fg_fraction <= 0.92
        stain_ok = True
        if fg_mask.any():
            fg_rgb = rgb[fg_mask].astype(np.float32)
            r_m, g_m, b_m = float(fg_rgb[:, 0].mean()), float(fg_rgb[:, 1].mean()), float(fg_rgb[:, 2].mean())
            stain_ok = (b_m - g_m) >= -28.0 and (r_m - g_m) >= -25.0
        if not fg_ok:
            issues.append("proporsi objek sel tidak sesuai citra sel tunggal")
        elif border_ok and not stain_ok:
            issues.append("profil warna tidak sesuai pewarnaan Giemsa sel darah")

        checks = {
            "width": w,
            "height": h,
            "aspect_ratio": aspect,
            "border_dark_fraction": round(border_dark, 3),
            "foreground_fraction": round(fg_fraction, 3),
            "size_ok": bool(size_ok),
            "aspect_ok": bool(aspect_ok),
            "border_ok": bool(border_ok),
            "fg_ok": bool(fg_ok),
            "stain_ok": bool(stain_ok),
        }
        return issues, checks

    def domain_issues(self, img: Image.Image) -> list[str]:
        return self.inspect_domain(img)[0]

    @torch.no_grad()
    def _forward_tta_with_cam(self, x_norm: torch.Tensor) -> tuple[torch.Tensor, list[float], list[list[float]]]:
        """Run 4-angle rotational TTA (0°, 90°, 180°, 270°) + extract 16x16 CAM for 0°."""
        batch_rot = torch.cat([
            x_norm,
            torch.rot90(x_norm, 1, dims=(2, 3)),
            torch.rot90(x_norm, 2, dims=(2, 3)),
            torch.rot90(x_norm, 3, dims=(2, 3)),
        ], dim=0)
        h = self.model.features[:-1](batch_rot)
        fmap = self.model.features[-1][:-1](h)  # [4, 192, 8, 8]
        pooled = self.model.features[-1][-1](fmap)
        logits_all = self.model.head(pooled) / self.temperature
        probs_all = logits_all.softmax(dim=1)[:, 1].tolist()

        # Primary 0° logits + CAM
        fmap_0 = fmap[0:1]
        linear = self.model.head[-1]
        w = (linear.weight[1] - linear.weight[0]).view(1, -1, 1, 1)
        cam = F.relu((fmap_0 * w).sum(dim=1, keepdim=True))
        cam_16 = F.interpolate(cam, size=(16, 16), mode="bilinear", align_corners=False)[0, 0]
        c_min, c_max = float(cam_16.min()), float(cam_16.max())
        if c_max - c_min > 1e-6:
            cam_16 = (cam_16 - c_min) / (c_max - c_min)
        else:
            cam_16 = torch.zeros_like(cam_16)
        grid = [[round(float(v), 3) for v in row] for row in cam_16.tolist()]
        return logits_all[0], [round(float(p), 4) for p in probs_all], grid

    @torch.no_grad()
    def predict(self, img: Image.Image) -> dict:
        t0 = time.perf_counter()
        rgb_orig = np.asarray(img.convert("RGB"))
        sq_uint8 = to_square_uint8(img, self.size)
        x = torch.from_numpy(sq_uint8).unsqueeze(0)
        logits_0, tta_probs, cam_grid = self._forward_tta_with_cam(normalize(x, self.mean, self.std))
        score = float(logits_0.softmax(0)[1])  # calibrated P(Parasitized) on canonical orientation
        tta_mean = float(np.mean(tta_probs))
        tta_std = float(np.std(tta_probs))

        sq_128 = to_square_uint8(img, 128)
        issues, checks = self.inspect_domain(img)
        dip = analyze_image_processing_pipeline(rgb_orig, sq_uint8, cam_grid, sq_128=sq_128)

        if issues:
            status = "inconclusive"
        elif score >= self.t_high:
            status = "parasitized"
        elif score <= self.t_low:
            status = "uninfected"
        else:
            status = "inconclusive"

        return {
            "status": status,
            "scores": {"Parasitized": score, "Uninfected": 1 - score},
            "confidence": score if status == "parasitized" else (1 - score) if status == "uninfected" else max(score, 1 - score),
            "tta": {
                "angles": {"0°": tta_probs[0], "90°": tta_probs[1], "180°": tta_probs[2], "270°": tta_probs[3]},
                "mean": round(tta_mean, 4),
                "std": round(tta_std, 4),
                "consistent": bool(tta_std <= 0.15),
            },
            "out_of_domain": issues,
            "domain_checks": checks,
            "cam_grid": cam_grid,
            "preprocessed_preview": dip["stages"]["preprocessed"],
            "pipeline_stages": dip["stages"],
            "image_features": dip["features"],
            "inference_ms": (time.perf_counter() - t0) * 1000,
            "model_version": self.card["version"],
        }

    def public_info(self) -> dict:
        c = self.card
        test = c["evaluation"]["test"]
        return {
            "version": c["version"], "trained_at": c["trained_at"], "classes": c["classes"],
            "architecture": c.get("architecture", "MalariaCNN"),
            "parameters": c.get("parameters", 0),
            "calibration": c.get("calibration", {}),
            "preprocessing": c["preprocessing"], "thresholds": {"uninfected_max_score": self.t_low,
                                                                 "parasitized_min_score": self.t_high},
            "supported_input": c["supported_input"], "intended_use": c["intended_use"],
            "limitations": c["limitations"], "quality_gate": c["quality_gate"],
            "failure_analysis": c.get("failure_analysis", {}),
            "test": {"n_images": test["n_images"], "n_patients": test["n_patients"],
                     "at_threshold_0_5": test["at_threshold_0_5"], "abstention": test["abstention"],
                     "ci95": test["ci95_patient_bootstrap"]},
        }
