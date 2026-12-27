"""Download and render extended Euro-Mediterranean MTG-FCI wildfire scenes using mentor's RGB recipe.

Security:
- Credentials are read strictly from EUMDAC_USER and EUMDAC_PW environment variables.
- Never hardcodes or prints credentials.

Outputs:
- data/mtg_eu_tiles_mentor_rgb/<scene_id>.npy        (256x256x3 uint8 RGB, mentor recipe)
- data/mtg_eu_tiles_mentor_rgb/<scene_id>_bands.npz  (float32 reflectance/BT bands for SWIR-NIR & IR checks)
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import hdf5plugin

os.environ.setdefault("HDF5_PLUGIN_PATH", hdf5plugin.PLUGIN_PATH)

import numpy as np
from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = DATA_DIR / "mtg_eu_tiles_mentor_rgb"
HF_CODE_ROOT = DATA_DIR / "mtg_mentor_code"
# Short temp dir under OS temp so netCDF4/HDF5 stays well under Windows 260-char MAX_PATH
TMP_DIR = Path(tempfile.gettempdir()) / "mtg_dl"

EXTRA_BANDS = ("vis_04", "vis_06", "vis_08", "nir_22", "ir_38", "ir_105")


def ensure_mentor_code() -> Path:
    code_dir = HF_CODE_ROOT / "code"
    if not (code_dir / "mtg" / "render.py").exists():
        print("Downloading mentor MTG rendering code from Hugging Face (links-ads/mtg-smoke-plume)...")
        snapshot_download(
            repo_id="links-ads/mtg-smoke-plume",
            repo_type="dataset",
            local_dir=str(HF_CODE_ROOT),
            allow_patterns=["code/*", "code/**/*"],
        )
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    return code_dir


def scene_diagnostics(rgb_u8: np.ndarray, bands: dict[str, np.ndarray]) -> str:
    rgb_mean = np.round(rgb_u8.mean(axis=(0, 1)), 1).tolist()
    btd_str = "n/a"
    if "ir_38" in bands and "ir_105" in bands:
        btd = np.asarray(bands["ir_38"], dtype=np.float32) - np.asarray(bands["ir_105"], dtype=np.float32)
        finite = btd[np.isfinite(btd)]
        if finite.size:
            btd_str = f"{float(finite.max()):.1f}K"
    cloud_str = "n/a"
    if "vis_06" in bands:
        v = np.asarray(bands["vis_06"], dtype=np.float32)
        finite = v[np.isfinite(v)]
        if finite.size:
            # Handle 0..100% vs 0..1 reflectance fraction
            thr = 50.0 if float(np.percentile(finite, 95)) > 2.0 else 0.50
            cloud_str = f"{float((finite > thr).mean() * 100.0):.1f}%"
    return f"rgb_mean={rgb_mean}, max_btd={btd_str}, bright_px(vis06>50%)={cloud_str}"


def main() -> None:
    if not os.getenv("EUMDAC_USER") or not os.getenv("EUMDAC_PW"):
        raise EnvironmentError(
            "Missing EUMDAC_USER or EUMDAC_PW environment variables."
        )

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    ensure_mentor_code()

    from mtg.download import FDHSI_COLLECTION, FciDownloader
    from mtg.grid import BoundingBox, chunks_covering
    from mtg.render import render_scene
    from mtg.tile import tile_area
    from src.eumetsat.eu_scenes import EXTENDED_EU_SCENES
    from src.eumetsat.retrieve_mtg import get_eumdac_datastore

    class ShortPathFciDownloader(FciDownloader):
        """Override product_folder with a short timestamp name to avoid Windows MAX_PATH errors."""

        @staticmethod
        def product_folder(product, destination: Path) -> Path:
            return destination / f"{product.sensing_start:%Y%m%d_%H%M}"

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    def is_cached(s) -> bool:
        return (CACHE_DIR / f"{s.scene_id}.npy").exists() and (CACHE_DIR / f"{s.scene_id}_bands.npz").exists()

    missing = [s for s in EXTENDED_EU_SCENES if not is_cached(s)]
    print(f"Extended EU scenes total: {len(EXTENDED_EU_SCENES)} | Already cached: {len(EXTENDED_EU_SCENES) - len(missing)} | To fetch: {len(missing)}")
    if not missing:
        print("All extended EU scenes are already cached!")
        return

    store = get_eumdac_datastore()
    downloader = ShortPathFciDownloader(store.get_collection(FDHSI_COLLECTION), workers=4)
    print("EUMETSAT v2 authentication succeeded.")

    batches = defaultdict(list)
    for s in missing:
        batches[(s.dt_utc, s.window_minutes)].append(s)

    succeeded = 0
    failed: list[tuple[str, str]] = []

    for (dt_utc, win_min), batch in sorted(batches.items(), key=lambda kv: kv[0][0]):
        sids = [s.scene_id for s in batch]
        print(f"\n=== Batch {dt_utc:%Y-%m-%d %H:%M UTC} (win={win_min}m): {sids} ===")
        try:
            products = downloader.search(dt_utc, dt_utc + timedelta(minutes=win_min))
            if not products:
                print("  Exact window empty, retrying ±20 min fallback...")
                products = downloader.search(dt_utc - timedelta(minutes=20), dt_utc + timedelta(minutes=20))
            if not products:
                msg = f"No FCI product found near {dt_utc:%Y-%m-%d %H:%M UTC}"
                print(f"  [WARN] {msg}")
                for s in batch:
                    failed.append((s.scene_id, msg))
                continue

            product = products[0]
            print(f"  Using product: {product}")
            chunk_set = set()
            for s in batch:
                bbox = BoundingBox(s.center_lon - 3.0, s.center_lat - 3.0, s.center_lon + 3.0, s.center_lat + 3.0)
                chunk_set.update(chunks_covering(bbox, margin=2))
            chunks = sorted(chunk_set)
            print(f"  Downloading {len(chunks)} chunks ({chunks[0]}..{chunks[-1]})...")

            files = downloader.download(product, TMP_DIR, chunks)
            for s in batch:
                try:
                    area = tile_area(s.center_lon, s.center_lat)
                    rendered = render_scene(files, area, bands=EXTRA_BANDS)
                    rgb_u8 = np.rint(np.clip(rendered.rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
                    bands_dict = {k: np.asarray(v, dtype=np.float32) for k, v in rendered.reflectance.items()}
                    np.save(CACHE_DIR / f"{s.scene_id}.npy", rgb_u8)
                    np.savez_compressed(CACHE_DIR / f"{s.scene_id}_bands.npz", **bands_dict)
                    diag = scene_diagnostics(rgb_u8, bands_dict)
                    print(f"  [OK] {s.scene_id}: {diag}")
                    succeeded += 1
                except Exception as scene_exc:
                    msg = f"Render failed: {type(scene_exc).__name__}: {scene_exc}"
                    print(f"  [ERROR] {s.scene_id}: {msg}")
                    failed.append((s.scene_id, msg))
        except Exception as exc:
            msg = f"Batch failed: {type(exc).__name__}: {exc}"
            print(f"  [ERROR] {msg}")
            for s in batch:
                failed.append((s.scene_id, msg))
        finally:
            shutil.rmtree(TMP_DIR, ignore_errors=True)
            TMP_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n=== SUMMARY ===\nSucceeded: {succeeded} / {len(missing)}\nFailed: {len(failed)}")
    for sid, msg in failed:
        print(f"  - {sid}: {msg}")


if __name__ == "__main__":
    main()
