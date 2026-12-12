"""Read, crop, calibrate, and export Meteosat-12 (MTG-FCI L1c) NetCDF products using Satpy."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

FCI_SMOKE_CHANNELS: list[str] = [
    "vis_04",
    "vis_05",
    "vis_06",
    "vis_08",
    "nir_16",
    "nir_22",
    "ir_38",
    "ir_105",
    "ir_123",
]

# Reference RGB statistics from SmokeViz (Zenodo 10946629 audit, N=1198) and model normalization presets
SMOKEVIZ_REF_STATS: dict[str, list[float]] = {
    "mean": [0.2829, 0.2963, 0.2595],
    "p5": [0.0472, 0.0737, 0.0000],
    "p95": [0.6419, 0.6510, 0.6431],
    "ck2_train_mean": [0.202, 0.206, 0.188],
    "ck2_train_std": [0.194, 0.195, 0.196],
    "imagenet_mean": [0.485, 0.456, 0.406],
    "imagenet_std": [0.229, 0.224, 0.225],
}


def extract_product_zip(zip_path: Path, extract_dir: Path | None = None) -> Path:
    """Extract an EUMETSAT .zip product archive and return the extracted folder."""
    target_dir = extract_dir or zip_path.with_suffix("")
    if not target_dir.exists():
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
    return target_dir


def load_fci_scene(product_dir: Path, channels: list[str] | None = None):
    """Load an extracted MTG-FCI L1c folder into a Satpy Scene.

    Common FCI channels for smoke (VIS / NIR / SWIR / TIR):
      - 'vis_04', 'vis_05', 'vis_06', 'vis_08', 'nir_16', 'nir_22', 'ir_38', 'ir_105', 'ir_123'
    """
    try:
        from satpy import Scene
    except ImportError as exc:
        raise ImportError(
            "satpy is required to read MTG-FCI NetCDF files. Install with: pip install satpy netCDF4"
        ) from exc

    nc_files = sorted(str(p) for p in product_dir.rglob("*.nc") if "CHK-TRAIL" not in p.name)
    if not nc_files:
        raise FileNotFoundError(f"No .nc files found in {product_dir}")

    scn = Scene(filenames=nc_files, reader="fci_l1c_nc")
    available = scn.available_dataset_names()
    to_load = channels if channels is not None else [c for c in available if c.startswith(("vis_", "nir_", "ir_"))]
    scn.load(to_load)
    return scn


def crop_and_stack(
    scn,
    channels: list[str],
    lon_bounds: tuple[float, float],
    lat_bounds: tuple[float, float],
    resampler: str = "nearest",
) -> tuple[np.ndarray, dict]:
    """Crop a Satpy Scene to (lon_min, lon_max), (lat_min, lat_max) and stack channels as (C, H, W)."""
    import dask

    cropped = scn.crop(ll_bbox=(lon_bounds[0], lat_bounds[0], lon_bounds[1], lat_bounds[1]))
    # Resample to the coarsest/finest loaded area so all bands share the same (H, W) grid
    resampled = cropped.resample(cropped.finest_area(), resampler=resampler)
    with dask.config.set(scheduler="synchronous"):
        arrays = [np.asarray(resampled[ch].values, dtype=np.float32) for ch in channels]
    stack = np.stack(arrays, axis=0)
    meta = {
        "channels": channels,
        "shape": stack.shape,
        "area": str(resampled.finest_area()),
    }
    return stack, meta


def create_local_1km_area(
    center_lon: float,
    center_lat: float,
    tile_size: int = 256,
    resolution_m: float = 1000.0,
):
    """Create a local LAEA AreaDefinition centered at (lon, lat) at ~1 km/px."""
    try:
        from pyresample.geometry import create_area_def
    except ImportError as exc:
        raise ImportError(
            "pyresample is required to define local 1 km/px MTG-FCI grids. Install with: pip install pyresample"
        ) from exc

    half_ext = 0.5 * tile_size * resolution_m
    return create_area_def(
        area_id=f"mtg_laea_{center_lon:.2f}_{center_lat:.2f}",
        projection={
            "proj": "laea",
            "lat_0": float(center_lat),
            "lon_0": float(center_lon),
            "datum": "WGS84",
            "units": "m",
        },
        shape=(tile_size, tile_size),
        area_extent=(-half_ext, -half_ext, half_ext, half_ext),
        description=f"Local {tile_size}x{tile_size} grid at {resolution_m:.0f}m/px",
    )


def crop_center_256(arr: np.ndarray, tile_size: int = 256) -> np.ndarray:
    """Center-crop (or reflect-pad if smaller) a (H, W) or (C, H, W) array to tile_size."""
    if arr.ndim == 2:
        h, w = arr.shape
        if h < tile_size or w < tile_size:
            pad_h = max(0, tile_size - h)
            pad_w = max(0, tile_size - w)
            arr = np.pad(
                arr,
                ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
                mode="reflect",
            )
            h, w = arr.shape
        y0 = (h - tile_size) // 2
        x0 = (w - tile_size) // 2
        return np.ascontiguousarray(arr[y0 : y0 + tile_size, x0 : x0 + tile_size])

    if arr.ndim == 3:
        _, h, w = arr.shape
        if h < tile_size or w < tile_size:
            pad_h = max(0, tile_size - h)
            pad_w = max(0, tile_size - w)
            arr = np.pad(
                arr,
                ((0, 0), (pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
                mode="reflect",
            )
            _, h, w = arr.shape
        y0 = (h - tile_size) // 2
        x0 = (w - tile_size) // 2
        return np.ascontiguousarray(arr[:, y0 : y0 + tile_size, x0 : x0 + tile_size])

    raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")


def load_and_crop_tile_256(
    product_dir_or_scn,
    center_lon: float,
    center_lat: float,
    channels: list[str] | None = None,
    tile_size: int = 256,
    resolution_m: float = 1000.0,
    bbox_pad_deg: tuple[float, float] = (3.2, 2.3),
    resampler: str = "bilinear",
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Resample an MTG-FCI Scene/product onto a 256x256 @ 1 km/px LAEA tile with (lat, lon) coords."""
    import dask

    req_channels = list(channels) if channels is not None else list(FCI_SMOKE_CHANNELS)
    if isinstance(product_dir_or_scn, (str, Path)):
        scn = load_fci_scene(Path(product_dir_or_scn), channels=req_channels)
    else:
        scn = product_dir_or_scn
        loaded = {str(ds_id["name"]) if isinstance(ds_id, dict) else str(ds_id) for ds_id in scn.keys()}
        available = set(scn.available_dataset_names())
        missing = [c for c in req_channels if c in available and c not in loaded]
        if missing:
            scn.load(missing)

    pad_lon, pad_lat = bbox_pad_deg
    ll_bbox = (
        float(center_lon - pad_lon),
        float(center_lat - pad_lat),
        float(center_lon + pad_lon),
        float(center_lat + pad_lat),
    )
    cropped = scn.crop(ll_bbox=ll_bbox)
    target_area = create_local_1km_area(
        center_lon=center_lon,
        center_lat=center_lat,
        tile_size=tile_size,
        resolution_m=resolution_m,
    )
    resampled = cropped.resample(target_area, resampler=resampler)

    bands: dict[str, np.ndarray] = {}
    with dask.config.set(scheduler="synchronous"):
        for ch in req_channels:
            if ch in resampled:
                arr = np.asarray(resampled[ch].values, dtype=np.float32)
                bands[ch] = crop_center_256(arr, tile_size=tile_size)

    lons, lats = target_area.get_lonlats()
    coords = np.stack([lats, lons], axis=-1).astype(np.float32)  # SmokeViz coords/: ch0=lat, ch1=lon

    meta: dict[str, Any] = {
        "center_lon": float(center_lon),
        "center_lat": float(center_lat),
        "tile_size": int(tile_size),
        "resolution_m": float(resolution_m),
        "resampler": resampler,
        "channels": list(bands.keys()),
        "start_time": str(getattr(scn, "start_time", "")),
        "end_time": str(getattr(scn, "end_time", "")),
    }
    return bands, coords, meta


def save_tile_npz(
    npz_path: Path,
    bands: dict[str, np.ndarray],
    coords: np.ndarray,
    meta: dict[str, Any],
) -> Path:
    """Save cropped MTG-FCI bands, (H, W, 2) coords, and JSON metadata to compressed .npz."""
    npz_path = Path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {f"band_{k}": np.asarray(v, dtype=np.float32) for k, v in bands.items()}
    payload["coords"] = np.asarray(coords, dtype=np.float32)
    payload["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(npz_path, **payload)
    return npz_path


def load_tile_npz(npz_path: Path) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Load cached MTG-FCI tile bands, coords, and metadata from a .npz file."""
    with np.load(Path(npz_path), allow_pickle=False) as data:
        bands = {
            key[len("band_") :]: np.asarray(data[key], dtype=np.float32)
            for key in data.files
            if key.startswith("band_")
        }
        coords = np.asarray(data["coords"], dtype=np.float32)
        meta = json.loads(str(data["meta_json"].item())) if "meta_json" in data.files else {}
    return bands, coords, meta


def raw_to_reflectance01(
    band: np.ndarray,
    in_percent: bool | None = None,
    solar_zenith_deg: float | None = None,
) -> np.ndarray:
    """Convert Satpy FCI VIS/NIR reflectance (typically 0..100+ %) to clean [0, 1.2] fraction."""
    arr = np.nan_to_num(np.asarray(band, dtype=np.float32), nan=0.0, posinf=100.0, neginf=0.0)
    if in_percent is None:
        pos = arr[arr > 0]
        p95 = float(np.percentile(pos, 95)) if pos.size else 0.0
        in_percent = p95 > 2.0
    refl = arr / 100.0 if in_percent else arr.copy()
    if solar_zenith_deg is not None:
        cos_sza = max(float(np.cos(np.deg2rad(solar_zenith_deg))), 0.25)
        refl = refl / cos_sza
    return np.clip(refl, 0.0, 1.2).astype(np.float32)


def build_raw_rgb_variants(
    bands: dict[str, np.ndarray],
    in_percent: bool | None = None,
) -> dict[str, np.ndarray]:
    """Build linear reflectance (3, H, W) stacks for Real Green vs. GOES-like Synthetic Green."""
    for req in ("vis_06", "vis_04"):
        if req not in bands:
            raise KeyError(f"Missing required MTG-FCI channel '{req}' in bands.")

    r = raw_to_reflectance01(bands["vis_06"], in_percent=in_percent)
    b = raw_to_reflectance01(bands["vis_04"], in_percent=in_percent)

    variants: dict[str, np.ndarray] = {}
    if "vis_05" in bands:
        g_real = raw_to_reflectance01(bands["vis_05"], in_percent=in_percent)
        variants["real_green"] = np.stack([r, g_real, b], axis=0).astype(np.float32)
    if "vis_08" in bands:
        nir08 = raw_to_reflectance01(bands["vis_08"], in_percent=in_percent)
        # Bah et al. (2018) GOES-R ABI synthetic green band recipe
        g_syn = np.clip(0.45 * r + 0.10 * nir08 + 0.45 * b, 0.0, 1.2).astype(np.float32)
        variants["synthetic_green"] = np.stack([r, g_syn, b], axis=0).astype(np.float32)

    if not variants:
        raise KeyError("Need at least 'vis_05' or 'vis_08' alongside 'vis_06' and 'vis_04'.")
    return variants


def scale_rgb_to_unit(
    rgb_chw: np.ndarray,
    mode: str = "true_color_cira",
    gamma: float = 2.2,
    rayleigh_floor: tuple[float, float, float] = (0.015, 0.035, 0.065),
    max_refl: float = 0.95,
) -> np.ndarray:
    """Scale (3, H, W) linear reflectance into [0, 1] float32 aligned with SmokeViz True Color."""
    arr = np.nan_to_num(np.asarray(rgb_chw, dtype=np.float32), nan=0.0, posinf=1.2, neginf=0.0)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W) array, got {arr.shape}")

    if mode == "true_color_cira":
        floor = np.asarray(rayleigh_floor, dtype=np.float32).reshape(3, 1, 1)
        denom = np.maximum(max_refl - floor, 1e-4)
        scaled = np.clip((arr - floor) / denom, 0.0, 1.0)
        return np.power(scaled, 1.0 / gamma).astype(np.float32)

    if mode == "linear_reflectance":
        return np.clip(arr / max(max_refl, 1e-4), 0.0, 1.0).astype(np.float32)

    if mode == "percentile_gamma":
        # Kept as baseline comparison to show per-tile p99 stretching risks on dark/clear tiles
        p99 = float(np.nanpercentile(arr, 99))
        scaled = np.clip(arr / max(p99, 1e-6), 0.0, 1.0)
        return np.power(scaled, 1.0 / gamma).astype(np.float32)

    if mode == "smokeviz_moment_match":
        base = scale_rgb_to_unit(
            arr,
            mode="true_color_cira",
            gamma=gamma,
            rayleigh_floor=rayleigh_floor,
            max_refl=max_refl,
        )
        out = np.empty_like(base)
        ref_mean = SMOKEVIZ_REF_STATS["mean"]
        ref_iqr = [p95 - p5 for p95, p5 in zip(SMOKEVIZ_REF_STATS["p95"], SMOKEVIZ_REF_STATS["p5"])]
        for c in range(3):
            ch = base[c]
            cur_mean = float(ch.mean())
            cur_iqr = float(np.percentile(ch, 95) - np.percentile(ch, 5))
            gain = float(np.clip(ref_iqr[c] / max(cur_iqr, 1e-3), 0.7, 1.35))
            # Shift conservatively toward SmokeViz mean without stretching flat clear scenes
            out[c] = np.clip((ch - cur_mean) * gain + 0.5 * (cur_mean + ref_mean[c]), 0.0, 1.0)
        return out.astype(np.float32)

    raise ValueError(
        f"Unknown scaling mode '{mode}'. Expected one of: "
        "'true_color_cira', 'linear_reflectance', 'percentile_gamma', 'smokeviz_moment_match'."
    )


def build_rgb_variants(
    bands: dict[str, np.ndarray],
    scaling_mode: str = "true_color_cira",
    in_percent: bool | None = None,
    **scale_kwargs,
) -> dict[str, np.ndarray]:
    """Build scaled [0, 1] (3, H, W) RGB variants ('real_green' and 'synthetic_green')."""
    raw_variants = build_raw_rgb_variants(bands, in_percent=in_percent)
    return {
        name: scale_rgb_to_unit(rgb, mode=scaling_mode, **scale_kwargs)
        for name, rgb in raw_variants.items()
    }


def build_verification_composites(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Build non-RGB verification panels (NIR/SWIR false-color and IR 3.8 um) for visual check."""
    out: dict[str, np.ndarray] = {}
    if all(c in bands for c in ("vis_06", "vis_08", "vis_04")):
        r = raw_to_reflectance01(bands["vis_06"])
        nir = raw_to_reflectance01(bands["vis_08"])
        b = raw_to_reflectance01(bands["vis_04"])
        nir_rgb = scale_rgb_to_unit(np.stack([r, nir, b], axis=0), mode="true_color_cira")
        out["nir_false_color"] = np.transpose(nir_rgb, (1, 2, 0))

    if all(c in bands for c in ("nir_22", "vis_08", "vis_04")):
        swir = raw_to_reflectance01(bands["nir_22"])
        nir = raw_to_reflectance01(bands["vis_08"])
        b = raw_to_reflectance01(bands["vis_04"])
        swir_rgb = scale_rgb_to_unit(
            np.stack([swir, nir, b], axis=0),
            mode="true_color_cira",
            rayleigh_floor=(0.005, 0.020, 0.065),
        )
        out["swir_false_color"] = np.transpose(swir_rgb, (1, 2, 0))

    if "ir_38" in bands:
        out["ir_38"] = np.asarray(bands["ir_38"], dtype=np.float32)
        if "ir_105" in bands:
            out["btd_38_105"] = (
                np.asarray(bands["ir_38"], dtype=np.float32)
                - np.asarray(bands["ir_105"], dtype=np.float32)
            )
    return out


def compare_rgb_stats_with_smokeviz(
    named_rgb_chw: dict[str, np.ndarray | list[np.ndarray]],
) -> "pd.DataFrame":
    """Return a DataFrame comparing per-channel RGB statistics against SmokeViz reference stats."""
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for ch_idx, ch_name in enumerate(("R", "G", "B")):
        rows.append(
            {
                "source": "SmokeViz (Zenodo 1198 ref)",
                "channel": ch_name,
                "min": 0.0,
                "p5": round(SMOKEVIZ_REF_STATS["p5"][ch_idx], 4),
                "mean": round(SMOKEVIZ_REF_STATS["mean"][ch_idx], 4),
                "std": np.nan,
                "p95": round(SMOKEVIZ_REF_STATS["p95"][ch_idx], 4),
                "max": 1.0,
            }
        )

    for label, item in named_rgb_chw.items():
        tiles = item if isinstance(item, list) else [item]
        if not tiles:
            continue
        stacked = np.stack([np.asarray(t, dtype=np.float32) for t in tiles], axis=0)
        for ch_idx, ch_name in enumerate(("R", "G", "B")):
            vals = stacked[:, ch_idx, :, :].ravel()
            rows.append(
                {
                    "source": label,
                    "channel": ch_name,
                    "min": round(float(np.nanmin(vals)), 4),
                    "p5": round(float(np.nanpercentile(vals, 5)), 4),
                    "mean": round(float(np.nanmean(vals)), 4),
                    "std": round(float(np.nanstd(vals)), 4),
                    "p95": round(float(np.nanpercentile(vals, 95)), 4),
                    "max": round(float(np.nanmax(vals)), 4),
                }
            )

    return pd.DataFrame(rows)
