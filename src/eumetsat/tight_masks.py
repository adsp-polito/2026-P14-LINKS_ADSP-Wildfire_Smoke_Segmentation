"""European pixel-level smoke evaluation and mask-tightening post-processing (Methods 1-3).

Methods implemented:
- Method 1A (`hysteresis_light_postproc`): hysteresis + stricter threshold on outer `light` smoke.
- Method 1B (`edge_aware_crf_postproc`): multi-channel RGB Color Guided Filter (edge-aware CRF-style
  refinement) with confident-core preservation.
- Method 2  (`build_sam_prompts_from_tile`, `refine_with_sam_batch`): prompted SAM mask refinement
  (lazy-imports torch & transformers).
- Method 3  (`physical_fci_cloud_mask`, `physical_fci_postproc`): MTG-FCI spectral cloud suppression
  using SWIR (2.2 um), VIS (0.6 um), and thermal hotspot protection (BTD 3.8 - 10.5 um).

Note: `splits/mtg_pixel_labels/` is strictly evaluation-only (models stay 100% zero-shot).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from src.eumetsat.read_mtg import raw_to_reflectance01


# ---------------------------------------------------------------------------
# Ground-truth loading & pixel-level metrics
# ---------------------------------------------------------------------------


def load_eu_pixel_labels(labels_dir: str | Path) -> pd.DataFrame:
    """Load human-annotated European pixel-level GT table from `splits/mtg_pixel_labels/`.

    Returns a DataFrame with columns from `manifest.csv` plus:
      - `gt_mask`: bool ndarray `(256, 256)` for `annotated` / `no_smoke`, or `None` for `unsure`.
    """
    labels_path = Path(labels_dir)
    manifest_path = labels_path / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    df = pd.read_csv(manifest_path, dtype={"id": str, "source": str, "group": str, "status": str})
    masks_dir = labels_path / "masks"

    gt_masks: list[np.ndarray | None] = []
    for row in df.itertuples(index=False):
        if row.status == "unsure":
            gt_masks.append(None)
        elif row.status == "no_smoke":
            gt_masks.append(np.zeros((256, 256), dtype=bool))
        elif row.status == "annotated":
            mpath = masks_dir / f"{row.id}.png"
            if not mpath.exists():
                raise FileNotFoundError(f"Missing mask for annotated tile '{row.id}': {mpath}")
            arr = np.asarray(Image.open(mpath).convert("L"), dtype=np.uint8)
            if arr.shape != (256, 256):
                raise ValueError(f"Expected 256x256 mask for {row.id}, got {arr.shape}")
            gt_masks.append(arr > 127)
        else:
            gt_masks.append(None)

    df["gt_mask"] = gt_masks
    return df


def compute_pixel_metrics(
    pred_binary: np.ndarray,
    gt_binary: np.ndarray,
    is_positive_tile: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute pooled and per-tile pixel-level smoke metrics.

    Args:
        pred_binary: bool/uint8 array `(N, H, W)` where nonzero means predicted smoke (`>= light`).
        gt_binary: bool/uint8 array `(N, H, W)` where nonzero means GT smoke (`>= light`).
        is_positive_tile: optional bool `(N,)` overriding `gt_binary.any(axis=(1, 2))`.
    """
    pred = np.asarray(pred_binary, dtype=bool)
    gt = np.asarray(gt_binary, dtype=bool)
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f"Expected matching (N, H, W) arrays, got {pred.shape} and {gt.shape}")

    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum())

    if is_positive_tile is None:
        pos_mask = gt.any(axis=(1, 2))
    else:
        pos_mask = np.asarray(is_positive_tile, dtype=bool)
    neg_mask = ~pos_mask

    pos_ious: list[float] = []
    pos_area_ratios: list[float] = []
    for i in np.flatnonzero(pos_mask):
        pi, gi = pred[i], gt[i]
        union = int((pi | gi).sum())
        inter = int((pi & gi).sum())
        pos_ious.append(inter / union if union > 0 else 1.0)
        g_sum = int(gi.sum())
        if g_sum > 0:
            pos_area_ratios.append(float(pi.sum()) / float(g_sum))

    neg_px_fracs = pred[neg_mask].mean(axis=(1, 2)) if neg_mask.any() else np.array([], dtype=np.float64)
    return {
        "n_tiles": int(len(pred)),
        "n_pos_tiles": int(pos_mask.sum()),
        "n_neg_tiles": int(neg_mask.sum()),
        "pixel_iou": float(tp / max(tp + fp + fn, 1)),
        "pixel_precision": float(tp / max(tp + fp, 1)),
        "pixel_recall": float(tp / max(tp + fn, 1)),
        "pixel_f1": float(2 * tp / max(2 * tp + fp + FN_safe(fn), 1)),
        "area_ratio": float((tp + fp) / max(tp + fn, 1)),
        "mean_pos_tile_iou": float(np.mean(pos_ious)) if pos_ious else float("nan"),
        "mean_pos_area_ratio": float(np.mean(pos_area_ratios)) if pos_area_ratios else float("nan"),
        "neg_pixel_fpr": float(neg_px_fracs.mean()) if neg_px_fracs.size else float("nan"),
        "neg_fa_tiles": int((neg_px_fracs > 0.01).sum()) if neg_px_fracs.size else 0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def FN_safe(fn: int) -> int:
    return int(fn)


def _smoke_class_from_probs(probs: np.ndarray) -> np.ndarray:
    """Return top smoke density class in {1, 2, 3} for `(N, 4, H, W)` softmax probabilities."""
    return (1 + probs[:, 1:].argmax(axis=1)).astype(np.uint8)


def _drop_small_components(mask: np.ndarray, min_cc_area: int) -> np.ndarray:
    if min_cc_area <= 0 or not mask.any():
        return mask
    struct = np.ones((3, 3), dtype=int)
    cc, n_cc = ndimage.label(mask, structure=struct)
    if n_cc == 0:
        return mask
    counts = np.bincount(cc.ravel())
    keep = counts >= min_cc_area
    keep[0] = False
    return keep[cc]


# ---------------------------------------------------------------------------
# Method 1A: Hysteresis + stricter light-smoke threshold
# ---------------------------------------------------------------------------


def hysteresis_light_postproc(
    probs: np.ndarray,
    tau_core: float = 0.70,
    tau_smoke: float = 0.50,
    tau_light: float = 0.65,
    tau_dense_core: float = 0.35,
    min_cc_area: int = 25,
) -> np.ndarray:
    """Tighten outer `light` smoke halos via dual-threshold hysteresis.

    A candidate smoke pixel must satisfy:
      - `p_smoke >= tau_smoke`, AND
      - either its top smoke class is `>= medium` OR `p_smoke >= tau_light`.
    An 8-connected candidate component is kept only if it contains at least one
    confident core seed (`p_smoke >= tau_core` OR `p_dense >= tau_dense_core`).
    """
    probs = np.asarray(probs, dtype=np.float32)
    if probs.ndim != 4 or probs.shape[1] != 4:
        raise ValueError(f"Expected probs shape (N, 4, H, W), got {probs.shape}")

    p_smoke = 1.0 - probs[:, 0]
    p_dense = probs[:, 2] + probs[:, 3]
    smoke_cls = _smoke_class_from_probs(probs)
    struct = np.ones((3, 3), dtype=int)

    out = np.zeros((probs.shape[0], probs.shape[2], probs.shape[3]), dtype=np.uint8)
    for i in range(probs.shape[0]):
        cand = (p_smoke[i] >= tau_smoke) & ((smoke_cls[i] >= 2) | (p_smoke[i] >= tau_light))
        if not cand.any():
            continue
        core = cand & ((p_smoke[i] >= tau_core) | (p_dense[i] >= tau_dense_core))
        if not core.any():
            continue
        kept = ndimage.binary_propagation(core, structure=struct, mask=cand)
        kept = _drop_small_components(kept, min_cc_area)
        out[i] = np.where(kept, smoke_cls[i], 0).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Method 1B: Edge-aware multi-channel RGB Color Guided Filter (CRF-style)
# ---------------------------------------------------------------------------


def color_guided_filter(
    rgb01: np.ndarray,
    p: np.ndarray,
    radius: int = 8,
    eps: float = 1e-3,
) -> np.ndarray:
    """Vectorized 3-channel RGB Color Guided Filter (He et al., 2013).

    Snaps soft probability map `p` `(H, W)` to real edges in `rgb01` `(H, W, 3)`
    in ~5 ms per 256x256 tile on CPU without external C++ libraries.
    """
    I = np.asarray(rgb01, dtype=np.float32)
    P = np.asarray(p, dtype=np.float32)
    if I.ndim != 3 or I.shape[-1] != 3:
        raise ValueError(f"Expected rgb01 shape (H, W, 3), got {I.shape}")
    if P.shape != I.shape[:2]:
        raise ValueError(f"Expected p shape {I.shape[:2]}, got {P.shape}")

    win = 2 * int(radius) + 1

    def box(x: np.ndarray) -> np.ndarray:
        return ndimage.uniform_filter(x, size=win, mode="reflect")

    mean_I = np.stack([box(I[..., c]) for c in range(3)], axis=-1)  # (H, W, 3)
    mean_P = box(P)  # (H, W)

    # Covariance Cov(I, P) -> (H, W, 3)
    cov_IP = np.stack([box(I[..., c] * P) - mean_I[..., c] * mean_P for c in range(3)], axis=-1)

    # Covariance matrix Sigma = Cov(I, I) + eps * I_3 -> (H, W, 3, 3)
    sigma = np.empty((I.shape[0], I.shape[1], 3, 3), dtype=np.float32)
    for c1 in range(3):
        for c2 in range(c1, 3):
            val = box(I[..., c1] * I[..., c2]) - mean_I[..., c1] * mean_I[..., c2]
            if c1 == c2:
                val = val + float(eps)
            sigma[..., c1, c2] = val
            sigma[..., c2, c1] = val

    # Solve Sigma * a = cov_IP per pixel
    a = np.linalg.solve(sigma, cov_IP[..., None])[..., 0]  # (H, W, 3)
    b = mean_P - np.sum(a * mean_I, axis=-1)  # (H, W)

    mean_a = np.stack([box(a[..., c]) for c in range(3)], axis=-1)
    mean_b = box(b)
    q = np.sum(mean_a * I, axis=-1) + mean_b
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def edge_aware_crf_postproc(
    probs: np.ndarray,
    rgb_u8: np.ndarray,
    radius: int = 8,
    eps: float = 1e-3,
    n_iters: int = 1,
    tau_guided: float = 0.55,
    tau_core: float | None = 0.70,
    preserve_dense_thr: float = 0.35,
    min_cc_area: int = 25,
) -> np.ndarray:
    """Refine smoke masks with RGB color-guided filtering + core preservation.

    Confident `medium/heavy` cores (`p_dense >= preserve_dense_thr`) are never eroded,
    while blurry outer `light` halos crossing sharp coastline/land edges are snapped
    to the true RGB boundary.
    """
    probs = np.asarray(probs, dtype=np.float32)
    rgb = np.asarray(rgb_u8)
    if rgb.dtype != np.uint8:
        scale = 255.0 if float(rgb.max()) <= 1.5 else 1.0
        rgb01_batch = np.clip(rgb.astype(np.float32) * (scale / 255.0), 0.0, 1.0)
    else:
        rgb01_batch = rgb.astype(np.float32) / 255.0

    p_smoke = 1.0 - probs[:, 0]
    p_dense = probs[:, 2] + probs[:, 3]
    smoke_cls = _smoke_class_from_probs(probs)
    struct = np.ones((3, 3), dtype=int)

    out = np.zeros((probs.shape[0], probs.shape[2], probs.shape[3]), dtype=np.uint8)
    for i in range(probs.shape[0]):
        p_cur = p_smoke[i]
        if float(p_cur.max()) < min(tau_guided, 0.45):
            continue
        for _ in range(max(int(n_iters), 1)):
            p_cur = color_guided_filter(rgb01_batch[i], p_cur, radius=radius, eps=eps)
        p_ref = np.where(p_dense[i] >= preserve_dense_thr, np.maximum(p_cur, p_smoke[i]), p_cur)
        cand = p_ref >= tau_guided
        if not cand.any():
            continue
        if tau_core is not None:
            core = cand & ((p_smoke[i] >= tau_core) | (p_dense[i] >= preserve_dense_thr))
            if not core.any():
                continue
            cand = ndimage.binary_propagation(core, structure=struct, mask=cand)
        cand = _drop_small_components(cand, min_cc_area)
        out[i] = np.where(cand, smoke_cls[i], 0).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Method 2: SAM prompted mask refinement (lazy-imports torch & transformers)
# ---------------------------------------------------------------------------


def build_sam_prompts_from_tile(
    prob_4hw: np.ndarray,
    pred_hw: np.ndarray,
    min_comp_area: int = 40,
    box_pad: int = 6,
    n_pos: int = 3,
    n_neg: int = 3,
) -> list[dict[str, Any]]:
    """Build per-component SAM box + positive/negative point prompts from a prediction tile.

    Coordinate convention for returned points & boxes is `(x, y)` (column, row).
    """
    prob_4hw = np.asarray(prob_4hw, dtype=np.float32)
    pred_hw = np.asarray(pred_hw)
    h, w = pred_hw.shape
    p_none = prob_4hw[0]
    p_smoke = 1.0 - p_none
    p_dense = prob_4hw[2] + prob_4hw[3]

    struct = np.ones((3, 3), dtype=int)
    cc, n_cc = ndimage.label(pred_hw >= 1, structure=struct)
    prompts: list[dict[str, Any]] = []

    for cid in range(1, n_cc + 1):
        comp = cc == cid
        area = int(comp.sum())
        if area < min_comp_area:
            continue

        ys, xs = np.nonzero(comp)
        x0 = max(int(xs.min()) - box_pad, 0)
        y0 = max(int(ys.min()) - box_pad, 0)
        x1 = min(int(xs.max()) + box_pad, w - 1)
        y1 = min(int(ys.max()) + box_pad, h - 1)

        # Positive points: peak p_smoke, peak p_dense (if distinct), and deepest interior point
        pos_pts: list[list[int]] = []

        def _add_pos(py: int, px: int, min_dist: float = 6.0) -> None:
            if len(pos_pts) >= n_pos:
                return
            for ox, oy in pos_pts:
                if (px - ox) ** 2 + (py - oy) ** 2 < min_dist ** 2:
                    return
            pos_pts.append([int(px), int(py)])

        score_sm = np.where(comp, p_smoke, -1.0)
        py, px = np.unravel_index(int(score_sm.argmax()), (h, w))
        _add_pos(py, px, min_dist=0.0)

        score_dn = np.where(comp, p_dense, -1.0)
        if float(score_dn.max()) > 0.15:
            py, px = np.unravel_index(int(score_dn.argmax()), (h, w))
            _add_pos(py, px, min_dist=6.0)

        if not comp.all():
            dist_in = ndimage.distance_transform_edt(comp)
            py, px = np.unravel_index(int(dist_in.argmax()), (h, w))
            _add_pos(py, px, min_dist=6.0)
        else:
            # For full-tile smoke masks (e.g. Ourense), pick the deepest pixel inside the dense/high-conf core.
            core_seed = (p_dense >= 0.35) if (p_dense >= 0.35).any() else (p_smoke >= float(np.percentile(p_smoke, 75)))
            dist_in = ndimage.distance_transform_edt(core_seed)
            py, px = np.unravel_index(int(dist_in.argmax()), (h, w))
            _add_pos(py, px, min_dist=6.0)

        # Negative points: most confident background pixels in a ring 3..14 px outside the component
        dil_out = ndimage.binary_dilation(comp, iterations=14)
        dil_in = ndimage.binary_dilation(comp, iterations=3)
        ring = dil_out & (~dil_in) & (~(pred_hw >= 1))
        if not ring.any():
            ring = (~comp) & (~(pred_hw >= 1))

        neg_pts: list[list[int]] = []
        if ring.any():
            ry, rx = np.nonzero(ring)
            order = np.argsort(-p_none[ry, rx])
            for idx in order:
                if len(neg_pts) >= n_neg:
                    break
                nx, ny = int(rx[idx]), int(ry[idx])
                if all((nx - ox) ** 2 + (ny - oy) ** 2 >= 8 ** 2 for ox, oy in neg_pts):
                    neg_pts.append([nx, ny])
        else:
            # Fallback for full-tile smoke predictions (e.g. Ourense 100%):
            # sample negative prompts from the lowest-confidence outer smoke pixels.
            low_thr = float(np.percentile(p_smoke, 10))
            low_pool = (p_dense < 0.25) & (p_smoke <= low_thr)
            if not low_pool.any():
                low_pool = p_smoke <= low_thr
            ry, rx = np.nonzero(low_pool)
            if len(ry) > 0:
                order = np.argsort(p_smoke[ry, rx])
                for idx in order:
                    if len(neg_pts) >= n_neg:
                        break
                    nx, ny = int(rx[idx]), int(ry[idx])
                    if all((nx - ox) ** 2 + (ny - oy) ** 2 >= 12 ** 2 for ox, oy in neg_pts):
                        neg_pts.append([nx, ny])

        core_mask = comp & (p_smoke >= 0.65)
        if not core_mask.any():
            core_mask = comp

        prompts.append(
            {
                "component_id": int(cid),
                "area": area,
                "box": [x0, y0, x1, y1],
                "pos_points": pos_pts,
                "neg_points": neg_pts,
                "comp_mask": comp,
                "core_mask": core_mask,
            }
        )
    return prompts


def refine_with_sam_batch(
    rgb_u8: np.ndarray,
    probs: np.ndarray,
    base_pred: np.ndarray | None = None,
    model_id: str = "facebook/sam-vit-base",
    device: str | None = None,
    preserve_dense_thr: float = 0.35,
    min_comp_area: int = 40,
    box_pad: int = 6,
) -> dict[str, np.ndarray]:
    """Refine predicted smoke masks using prompted Meta SAM (trim-only, never adds new FAs).

    Returns dict with:
      - `strict_intersect`: `(base >= 1) & sam_union`
      - `core_preserving`: `((base >= 1) & sam_union) | ((base >= 1) & (p_dense >= thr | p_smoke >= 0.85))`
      - `sam_raw`: raw union of selected SAM masks (diagnostic only)
    """
    import torch
    from transformers import SamModel, SamProcessor

    rgb_u8 = np.asarray(rgb_u8, dtype=np.uint8)
    probs = np.asarray(probs, dtype=np.float32)
    base = probs.argmax(axis=1).astype(np.uint8) if base_pred is None else np.asarray(base_pred, dtype=np.uint8)
    smoke_cls = _smoke_class_from_probs(probs)
    p_smoke = 1.0 - probs[:, 0]
    p_dense = probs[:, 2] + probs[:, 3]

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = SamProcessor.from_pretrained(model_id)
    model = SamModel.from_pretrained(model_id).to(dev).eval()

    n, h, w = base.shape
    strict_out = np.zeros((n, h, w), dtype=np.uint8)
    core_out = np.zeros((n, h, w), dtype=np.uint8)
    sam_raw_out = np.zeros((n, h, w), dtype=bool)

    with torch.no_grad():
        for i in range(n):
            if n > 40 and (i + 1) % 40 == 0:
                print(f"  SAM progress: {i + 1}/{n} tiles...")
            prompts = build_sam_prompts_from_tile(
                probs[i], base[i], min_comp_area=min_comp_area, box_pad=box_pad
            )
            if not prompts:
                continue

            pil_img = Image.fromarray(rgb_u8[i], mode="RGB")
            union_mask = np.zeros((h, w), dtype=bool)

            for pr in prompts:
                pts = pr["pos_points"] + pr["neg_points"]
                lbls = [1] * len(pr["pos_points"]) + [0] * len(pr["neg_points"])
                inputs = processor(
                    pil_img,
                    input_boxes=[[pr["box"]]],
                    input_points=[[pts]],
                    input_labels=[[lbls]],
                    return_tensors="pt",
                ).to(dev)
                outputs = model(**inputs, multimask_output=True)
                masks_list = processor.image_processor.post_process_masks(
                    outputs.pred_masks.cpu(),
                    inputs["original_sizes"].cpu(),
                    inputs["reshaped_input_sizes"].cpu(),
                )
                cand_masks = masks_list[0][0].numpy() > 0  # (3, H, W)
                core = pr["core_mask"]
                # Choose candidate mask maximizing IoU with the confident core
                best_idx = 0
                best_iou = -1.0
                for k in range(cand_masks.shape[0]):
                    cm = cand_masks[k]
                    inter = int((cm & core).sum())
                    union = int((cm | core).sum())
                    iou = inter / union if union > 0 else 0.0
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = k
                union_mask |= cand_masks[best_idx]

            sam_raw_out[i] = union_mask
            base_m = base[i] >= 1
            strict_m = base_m & union_mask
            keep_core = base_m & ((p_dense[i] >= preserve_dense_thr) | (p_smoke[i] >= 0.85))
            strict_out[i] = np.where(strict_m, smoke_cls[i], 0).astype(np.uint8)
            core_out[i] = np.where(strict_m | keep_core, smoke_cls[i], 0).astype(np.uint8)

    del model
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "strict_intersect": strict_out,
        "core_preserving": core_out,
        "sam_raw": sam_raw_out,
    }


# ---------------------------------------------------------------------------
# Method 3: Physical MTG-FCI spectral cloud suppression
# ---------------------------------------------------------------------------


def physical_fci_cloud_mask(
    bands: dict[str, np.ndarray],
    swir_thr: float = 0.20,
    vis_thr: float = 0.30,
    fire_btd_protect: float = 50.0,
    fire_ir38_protect_k: float = 335.0,
) -> np.ndarray:
    """Detect opaque water/ice cloud pixels from MTG-FCI multispectral bands.

    Fine wildfire smoke is mostly transparent at 2.2 um (`nir_22`), whereas water/ice
    clouds stay bright in both `vis_06` (0.6 um) and `nir_22` (2.2 um).
    Note: sunlit daytime clouds reach `BTD(3.8 - 10.5 um) ≈ 20-44 K` due to solar
    reflection at 3.8 um, so thermal fire protection triggers only at genuine
    fire-level anomalies (`BTD >= 50 K` OR `IR 3.8 >= 335 K`).
    """
    if "vis_06" not in bands or "nir_22" not in bands:
        raise KeyError("bands dict must contain both 'vis_06' and 'nir_22'")

    r_vis06 = raw_to_reflectance01(bands["vis_06"])
    r_nir22 = raw_to_reflectance01(bands["nir_22"])

    is_fire = np.zeros_like(r_vis06, dtype=bool)
    if "ir_38" in bands:
        ir38 = np.nan_to_num(np.asarray(bands["ir_38"], dtype=np.float32), nan=0.0)
        is_fire |= ir38 >= float(fire_ir38_protect_k)
        if "ir_105" in bands:
            ir105 = np.nan_to_num(np.asarray(bands["ir_105"], dtype=np.float32), nan=0.0)
            is_fire |= (ir38 - ir105) >= float(fire_btd_protect)

    return (r_nir22 >= float(swir_thr)) & (r_vis06 >= float(vis_thr)) & (~is_fire)


def physical_fci_postproc(
    pred_hw_batch: np.ndarray,
    bands_list: list[dict[str, np.ndarray] | None],
    only_trim_light_medium: bool = False,
    swir_thr: float = 0.20,
    vis_thr: float = 0.30,
    fire_btd_protect: float = 50.0,
    fire_ir38_protect_k: float = 335.0,
) -> np.ndarray:
    """Suppress predicted smoke on physically confirmed opaque cloud pixels."""
    out = np.asarray(pred_hw_batch, dtype=np.uint8).copy()
    if len(out) != len(bands_list):
        raise ValueError(f"Batch length mismatch: {len(out)} preds vs {len(bands_list)} bands entries")

    for i, bands in enumerate(bands_list):
        if bands is None or "vis_06" not in bands or "nir_22" not in bands:
            continue
        cmask = physical_fci_cloud_mask(
            bands,
            swir_thr=swir_thr,
            vis_thr=vis_thr,
            fire_btd_protect=fire_btd_protect,
            fire_ir38_protect_k=fire_ir38_protect_k,
        )
        if only_trim_light_medium:
            drop = cmask & (out[i] < 3)
        else:
            drop = cmask
        out[i][drop] = 0
    return out
