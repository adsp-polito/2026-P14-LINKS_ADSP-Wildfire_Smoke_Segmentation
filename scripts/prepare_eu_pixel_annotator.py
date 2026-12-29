"""Prepare local European pixel-level annotation batch (5 EU scenes + 20 MTG-val smoke tiles).

Safety guarantees:
- Asserts strict split counts from data/mtg_splits.csv.
- Filters STRICTLY split == "val" and label == "smoke".
- NEVER downloads or touches MTG-test tiles or mentor softlabels.
"""

from __future__ import annotations

import csv
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eumetsat.eu_scenes import EXTENDED_EU_SCENES, THURSDAY_PILOT_SCENES
from src.eumetsat.read_mtg import build_verification_composites

DATA_DIR = REPO_ROOT / "data"
SPLIT_CSV = DATA_DIR / "mtg_splits.csv"
EU_CACHE_DIR = DATA_DIR / "mtg_eu_tiles_mentor_rgb"
HF_CACHE_DIR = DATA_DIR / "mtg_val_hf"
ANNOT_CACHE_DIR = DATA_DIR / "annotator_cache"
ITEMS_DIR = ANNOT_CACHE_DIR / "items"
LABELS_DIR = REPO_ROOT / "splits" / "mtg_pixel_labels"

HF_BASE_URL = "https://huggingface.co/datasets/links-ads/mtg-smoke-plume/resolve/main"

# Ordered EU pilot smoke scenes (Vesuvius first as cleanest demo case)
EU_SMOKE_ORDER = [
    "emsr830_vesuvius_italy_20250809",
    "emsr921_aragon_20260811",
    "emsr833_patras_greece_20250812",
    "aude_corbieres_20250806",
    "emsr837_west_spain_20250815",
]

# Balanced allocation across all 8 MTG-val smoke fire events (total = 20)
VAL_EVENT_QUOTA: dict[str, int] = {
    "63613": 1,
    "107512": 1,
    "1704": 2,
    "49609": 3,
    "72238": 3,
    "77084": 3,
    "89455": 3,
    "108804": 4,
}


def normalize_group(val: Any) -> str:
    s = str(val).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s


def download_file(url: str, dst: Path, timeout: int = 45) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "adsp-eu-annotator/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} for {url}")
            data = resp.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Failed to download {url}: HTTP {exc.code} {exc.reason}") from exc
    if not data:
        raise RuntimeError(f"Empty download from {url}")
    dst.write_bytes(data)


def to_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[-1] != 3:
        a = np.transpose(a, (1, 2, 0))
    if a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError(f"Expected RGB image (H,W,3) or (3,H,W), got shape {arr.shape}")
    if a.dtype == np.uint8:
        return a
    a = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    scale = 255.0 if float(a.max()) <= 1.5 else 1.0
    return np.rint(np.clip(a * scale, 0.0, 255.0)).astype(np.uint8)


def save_rgb_png(rgb_uint8: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_uint8, mode="RGB").save(path)


def enhance_rgb_contrast(rgb_uint8: np.ndarray) -> np.ndarray:
    arr = rgb_uint8.astype(np.float32) / 255.0
    out = np.empty_like(arr)
    # Use joint luminance percentiles slightly blended with per-channel for natural hue preservation
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    lo_g, hi_g = np.percentile(lum, [2, 98])
    denom_g = max(hi_g - lo_g, 1e-4)
    for c in range(3):
        ch = arr[..., c]
        lo_c, hi_c = np.percentile(ch, [1, 99])
        denom_c = max(hi_c - lo_c, 1e-4)
        st_g = np.clip((ch - lo_g) / denom_g, 0.0, 1.0)
        st_c = np.clip((ch - lo_c) / denom_c, 0.0, 1.0)
        blended = 0.65 * st_g + 0.35 * st_c
        out[..., c] = np.power(np.clip(blended, 0.0, 1.0), 0.85)
    return np.rint(out * 255.0).astype(np.uint8)


def render_heatmap_rgb(field_2d: np.ndarray, cmap_name: str = "inferno") -> np.ndarray:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = np.asarray(field_2d, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    lo, hi = np.percentile(finite, [2, 99.5])
    if hi - lo < 1e-5:
        norm = np.zeros_like(arr)
    else:
        norm = np.clip((np.nan_to_num(arr, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    rgba = cmap(norm)
    return np.rint(np.clip(rgba[..., :3] * 255.0, 0.0, 255.0)).astype(np.uint8)


def hotspot_to_bool_mask(hs_arr: np.ndarray, target_hw: tuple[int, int] = (256, 256)) -> np.ndarray:
    a = np.asarray(hs_arr)
    a = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    if a.ndim == 2:
        m = a > 0
    elif a.ndim == 3:
        # Handle (C, H, W) vs (H, W, C)
        if a.shape[-1] == target_hw[1] and a.shape[-2] == target_hw[0]:
            m = np.any(a > 0, axis=0)
        elif a.shape[0] == target_hw[0] and a.shape[1] == target_hw[1]:
            m = np.any(a > 0, axis=-1)
        else:
            m = np.any(a > 0, axis=0)
    else:
        raise ValueError(f"Unexpected hotspot shape: {a.shape}")
    if m.shape != target_hw:
        raise ValueError(f"Hotspot mask shape {m.shape} does not match {target_hw}")
    return m


def dilate_1px(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def overlay_hotspots(rgb_uint8: np.ndarray, hs_mask: np.ndarray) -> np.ndarray:
    out = rgb_uint8.copy()
    if not np.any(hs_mask):
        return out
    ring = dilate_1px(hs_mask) & (~hs_mask)
    # Cyan outer halo + bright red hotspot core for maximum visibility over both dark land & grey smoke
    out[ring] = np.array([0, 245, 255], dtype=np.uint8)
    out[hs_mask] = np.array([255, 35, 35], dtype=np.uint8)
    return out


def select_balanced_val_tiles(split_df: pd.DataFrame) -> pd.DataFrame:
    # Strict safety check on full split table
    counts = pd.crosstab(split_df["label"], split_df["split"])
    expected = {
        ("no_smoke", "val"): 94,
        ("smoke", "val"): 48,
        ("no_smoke", "test"): 90,
        ("smoke", "test"): 59,
    }
    for (lbl, sp), exp_n in expected.items():
        actual = int(counts.loc[lbl, sp])
        assert actual == exp_n, f"MTG split mismatch: {lbl}/{sp}={actual} (expected {exp_n})"

    val_smoke = split_df[(split_df["split"] == "val") & (split_df["label"] == "smoke")].copy()
    val_smoke["group_norm"] = val_smoke["group"].map(normalize_group)
    assert len(val_smoke) == 48, f"Expected 48 val smoke tiles, got {len(val_smoke)}"

    # Ensure every val group is accounted for
    found_groups = set(val_smoke["group_norm"].unique())
    quota_groups = set(VAL_EVENT_QUOTA.keys())
    assert found_groups == quota_groups, f"Group mismatch: found={found_groups}, quota={quota_groups}"
    assert sum(VAL_EVENT_QUOTA.values()) == 20, "Quota must sum to 20"

    selected_parts = []
    # Order groups by size descending then id so browsing mixes events nicely (round-robin later)
    for grp_id, k in VAL_EVENT_QUOTA.items():
        g = val_smoke[val_smoke["group_norm"] == grp_id].sort_values("tile_id").reset_index(drop=True)
        assert len(g) >= k, f"Group {grp_id} has {len(g)} tiles, need {k}"
        idxs = np.linspace(0, len(g) - 1, k, dtype=int)
        assert len(set(idxs.tolist())) == k, f"Duplicate indices in group {grp_id}: {idxs}"
        selected_parts.append(g.iloc[idxs].copy())

    sel = pd.concat(selected_parts, ignore_index=True)
    # Sort deterministically by group_norm then tile_id
    sel = sel.sort_values(["group_norm", "tile_id"]).reset_index(drop=True)

    # Final safety guard: ZERO test tiles!
    assert (sel["split"] == "val").all(), "SAFETY ERROR: non-val tile in selection!"
    assert (sel["label"] == "smoke").all(), "SAFETY ERROR: non-smoke tile in selection!"
    assert len(sel) == 20, f"Expected 20 selected MTG-val tiles, got {len(sel)}"
    print(f"Safety check passed: {len(sel)} MTG-val smoke tiles across {sel['group_norm'].nunique()} events (0 test tiles touched).")
    return sel


def write_readme(n_ext: int = 0) -> None:
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    (LABELS_DIR / "masks").mkdir(parents=True, exist_ok=True)
    (LABELS_DIR / "polygons").mkdir(parents=True, exist_ok=True)
    ext_section = (
        f"- **{n_ext} extended Euro-Mediterranean smoke scenes** (`source == \"eu_scene_ext\"`, with full FCI channels: SWIR-NIR & BTD 3.8–10.5 µm) covering Italy (Sardinia, Sicily), Portugal, Greece, Cyprus, Turkey, Spain, and Morocco — listed in `batch_all.csv`.\n"
        if n_ext > 0
        else ""
    )
    readme = f"""# European Pixel-Level Smoke Ground Truth (Evaluation Only)

## Purpose
This folder stores a small, human-annotated **pixel-level evaluation set** on European Meteosat-12 (MTG-FCI) tiles so we can measure *mask tightness* (`EU Pixel IoU`, `Precision`, `Recall`) objectively.

> **Important:** These masks are strictly for **evaluation only**. They must **never** be used for training or fine-tuning, so our models remain **100% zero-shot** USA (GOES/SmokeViz) → Europe (Meteosat-12).

## Scope (`batch_25.csv` & `batch_all.csv`)
- **5 EU pilot smoke scenes** (with full FCI channels: SWIR-NIR & IR 3.8 µm / BTD 3.8–10.5 µm):
  - Vesuvius (`emsr830_vesuvius_italy_20250809`)
  - Aragon (`emsr921_aragon_20260811`)
  - Patras (`emsr833_patras_greece_20250812`)
  - Aude / Corbières (`aude_corbieres_20250806`)
  - Ourense / Zamora (`emsr837_west_spain_20250815`)
- **20 balanced `MTG-val` smoke tiles** drawn evenly across all 8 validation fire events (`split == "val"`, `label == "smoke"` from `mtg_splits.csv`).
{ext_section}- **`MTG-test` is strictly untouched** (locked for the final unbiased evaluation).

## Annotation Format & Convention
- `masks/<id>.png`: 256×256 single-channel (`L`) binary PNG mask:
  - `0` = no smoke
  - `255` = smoke (`>= light`)
- `polygons/<id>.json`: editable vector polygons + status (`annotated` | `no_smoke` | `unsure`) + optional note + timestamp.
- `manifest.csv`: summary table updated automatically on every save.

## Bias Prevention
During annotation, **neither** SegFormer-B0 predictions **nor** mentor `softlabels` are displayed. Annotators only see the RGB image (mentor recipe), physical verification composites (SWIR-NIR and BTD/IR 3.8 µm for EU scenes; hotspot overlay and contrast-enhanced RGB for `MTG-val`).

## Tooling
```bash
python scripts/fetch_extended_eu_scenes.py     # fetch 15 extended EU scenes (needs EUMDAC_USER/PW)
python scripts/prepare_eu_pixel_annotator.py   # prepare local cache
python scripts/eu_pixel_annotator.py           # launch local browser annotator
```
"""
    (LABELS_DIR / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    if not SPLIT_CSV.exists():
        raise FileNotFoundError(f"Missing {SPLIT_CSV}")
    if not EU_CACHE_DIR.exists():
        raise FileNotFoundError(f"Missing {EU_CACHE_DIR}")

    ITEMS_DIR.mkdir(parents=True, exist_ok=True)
    split_df = pd.read_csv(SPLIT_CSV, dtype={"tile_id": str})
    selected_val = select_balanced_val_tiles(split_df)

    scene_by_id = {s.scene_id: s for s in THURSDAY_PILOT_SCENES}
    items: list[dict[str, Any]] = []

    # 1. Process 5 EU smoke scenes
    print("\nPreparing 5 EU pilot smoke scenes...")
    for sid in EU_SMOKE_ORDER:
        rgb_path = EU_CACHE_DIR / f"{sid}.npy"
        bands_path = EU_CACHE_DIR / f"{sid}_bands.npz"
        assert rgb_path.exists(), f"Missing {rgb_path}"
        assert bands_path.exists(), f"Missing {bands_path}"

        spec = scene_by_id.get(sid)
        title = f"{spec.title} ({spec.country})" if spec else sid

        rgb = to_rgb_uint8(np.load(rgb_path))
        assert rgb.shape == (256, 256, 3), f"Unexpected EU RGB shape {rgb.shape} for {sid}"

        with np.load(bands_path) as z:
            bands = {k: z[k] for k in z.files}
        verif = build_verification_composites(bands)

        if "swir_false_color" in verif:
            ref1 = np.rint(np.clip(verif["swir_false_color"] * 255.0, 0.0, 255.0)).astype(np.uint8)
            ref1_label = "SWIR-NIR (red=fire, cyan=cloud)"
        elif "nir_false_color" in verif:
            ref1 = np.rint(np.clip(verif["nir_false_color"] * 255.0, 0.0, 255.0)).astype(np.uint8)
            ref1_label = "NIR false color"
        else:
            ref1 = enhance_rgb_contrast(rgb)
            ref1_label = "Enhanced RGB"

        if "btd_38_105" in verif:
            ref2 = render_heatmap_rgb(verif["btd_38_105"], cmap_name="inferno")
            ref2_label = "BTD 3.8−10.5 µm (hot=fire)"
        elif "ir_38" in verif:
            ref2 = render_heatmap_rgb(verif["ir_38"], cmap_name="inferno")
            ref2_label = "IR 3.8 µm"
        else:
            ref2 = enhance_rgb_contrast(rgb)
            ref2_label = "Enhanced RGB"

        out_dir = ITEMS_DIR / sid
        save_rgb_png(rgb, out_dir / "rgb.png")
        save_rgb_png(ref1, out_dir / "ref_primary.png")
        save_rgb_png(ref2, out_dir / "ref_secondary.png")

        items.append(
            {
                "id": sid,
                "source": "eu_scene",
                "title": title,
                "group": spec.source_tag if spec else "EU",
                "ref_primary_label": ref1_label,
                "ref_secondary_label": ref2_label,
                "hotspot_pixels": None,
                "bands_keys": sorted(bands.keys()),
            }
        )
        print(f"  [EU] {sid}: rgb + {ref1_label} + {ref2_label}")

    # 2. Download and process 20 MTG-val smoke tiles (+ hotspots only; NO softlabels!)
    print("\nDownloading & preparing 20 MTG-val smoke tiles (tiles + hotspots only)...")
    for idx, row in selected_val.iterrows():
        tid = str(row["tile_id"])
        grp = str(row["group_norm"])
        tile_dst = HF_CACHE_DIR / "data" / "tiles" / f"{tid}.npy"
        hs_dst = HF_CACHE_DIR / "data" / "mtg_hotspot" / f"{tid}.npy"

        download_file(f"{HF_BASE_URL}/data/tiles/{tid}.npy", tile_dst)
        download_file(f"{HF_BASE_URL}/data/mtg_hotspot/{tid}.npy", hs_dst)

        rgb = to_rgb_uint8(np.load(tile_dst))
        assert rgb.shape == (256, 256, 3), f"Unexpected MTG-val RGB shape {rgb.shape} for {tid}"

        hs_raw = np.load(hs_dst)
        hs_mask = hotspot_to_bool_mask(hs_raw, target_hw=(256, 256))
        hs_px = int(hs_mask.sum())

        ref1 = overlay_hotspots(rgb, hs_mask)
        ref2 = enhance_rgb_contrast(rgb)

        out_dir = ITEMS_DIR / tid
        save_rgb_png(rgb, out_dir / "rgb.png")
        save_rgb_png(ref1, out_dir / "ref_primary.png")
        save_rgb_png(ref2, out_dir / "ref_secondary.png")

        items.append(
            {
                "id": tid,
                "source": "mtg_val",
                "title": f"MTG-val event {grp} · {tid}",
                "group": grp,
                "ref_primary_label": f"RGB + Hotspots ({hs_px} px)",
                "ref_secondary_label": "Enhanced RGB (p2–p98)",
                "hotspot_pixels": hs_px,
            }
        )
        print(f"  [{idx + 1:2d}/20] {tid} (event {grp}): hotspot_px={hs_px}, hs_shape={hs_raw.shape}, hs_dtype={hs_raw.dtype}")

    # 3. Process any cached extended Euro-Mediterranean smoke scenes (appended as items 26..40)
    ext_items_added = 0
    print("\nChecking extended Euro-Mediterranean smoke scenes...")
    for spec in EXTENDED_EU_SCENES:
        sid = spec.scene_id
        rgb_path = EU_CACHE_DIR / f"{sid}.npy"
        bands_path = EU_CACHE_DIR / f"{sid}_bands.npz"
        if not (rgb_path.exists() and bands_path.exists()):
            print(f"  [SKIP] {sid}: not cached yet")
            continue

        title = f"{spec.title} ({spec.country})"
        rgb = to_rgb_uint8(np.load(rgb_path))
        assert rgb.shape == (256, 256, 3), f"Unexpected extended EU RGB shape {rgb.shape} for {sid}"

        with np.load(bands_path) as z:
            bands = {k: z[k] for k in z.files}
        verif = build_verification_composites(bands)

        if "swir_false_color" in verif:
            ref1 = np.rint(np.clip(verif["swir_false_color"] * 255.0, 0.0, 255.0)).astype(np.uint8)
            ref1_label = "SWIR-NIR (red=fire, cyan=cloud)"
        elif "nir_false_color" in verif:
            ref1 = np.rint(np.clip(verif["nir_false_color"] * 255.0, 0.0, 255.0)).astype(np.uint8)
            ref1_label = "NIR false color"
        else:
            ref1 = enhance_rgb_contrast(rgb)
            ref1_label = "Enhanced RGB"

        if "btd_38_105" in verif:
            ref2 = render_heatmap_rgb(verif["btd_38_105"], cmap_name="inferno")
            ref2_label = "BTD 3.8−10.5 µm (hot=fire)"
        elif "ir_38" in verif:
            ref2 = render_heatmap_rgb(verif["ir_38"], cmap_name="inferno")
            ref2_label = "IR 3.8 µm"
        else:
            ref2 = enhance_rgb_contrast(rgb)
            ref2_label = "Enhanced RGB"

        out_dir = ITEMS_DIR / sid
        save_rgb_png(rgb, out_dir / "rgb.png")
        save_rgb_png(ref1, out_dir / "ref_primary.png")
        save_rgb_png(ref2, out_dir / "ref_secondary.png")

        items.append(
            {
                "id": sid,
                "source": "eu_scene_ext",
                "title": title,
                "group": spec.source_tag,
                "ref_primary_label": ref1_label,
                "ref_secondary_label": ref2_label,
                "hotspot_pixels": None,
                "bands_keys": sorted(bands.keys()),
            }
        )
        ext_items_added += 1
        print(f"  [EU-EXT] {sid}: rgb + {ref1_label} + {ref2_label}")

    # 4. Write items.json, batch_25.csv (original 25 kept intact), batch_all.csv, and README.md
    ANNOT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (ANNOT_CACHE_DIR / "items.json").write_text(json.dumps(items, indent=2), encoding="utf-8")

    write_readme(n_ext=ext_items_added)
    batch_25_csv = LABELS_DIR / "batch_25.csv"
    with batch_25_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "source", "group", "title", "hotspot_pixels"],
        )
        writer.writeheader()
        for it in items[:25]:
            writer.writerow({k: it.get(k, "") for k in writer.fieldnames})

    batch_all_csv = LABELS_DIR / "batch_all.csv"
    with batch_all_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "source", "group", "title", "hotspot_pixels"],
        )
        writer.writeheader()
        for it in items:
            writer.writerow({k: it.get(k, "") for k in writer.fieldnames})

    print(f"\nDone! Prepared {len(items)} items (25 base + {ext_items_added} extended EU) in {ANNOT_CACHE_DIR}")
    print(f"Batch lists saved to {batch_25_csv} and {batch_all_csv}")
    print(f"Output masks will be saved to {LABELS_DIR / 'masks'}")


if __name__ == "__main__":
    main()
