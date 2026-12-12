"""Catalog and caching utilities for European MTG-FCI wildfire and cloudy control scenes."""

from __future__ import annotations

import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from src.eumetsat.read_mtg import (
    FCI_SMOKE_CHANNELS,
    extract_product_zip,
    load_and_crop_tile_256,
    load_fci_scene,
    save_tile_npz,
)
from src.eumetsat.retrieve_mtg import DEFAULT_MTG_COLLECTION, get_eumdac_datastore

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class EUSceneSpec:
    """Specification for a 256x256 @ 1 km/px European MTG-FCI pilot or evaluation tile."""

    scene_id: str
    title: str
    country: str
    category: str  # "smoke" or "cloudy_none"
    source_tag: str
    dt_utc: datetime
    center_lon: float
    center_lat: float
    notes: str = ""
    window_minutes: int = 15


# All dates are within the EO:EUM:DAT:0662 archive (>= 2024-09-23).
THURSDAY_PILOT_SCENES: list[EUSceneSpec] = [
    EUSceneSpec(
        scene_id="emsr921_aragon_20260811",
        title="Aragon / Jaca-Riglos",
        country="Spain",
        category="smoke",
        source_tag="EMSR921",
        dt_utc=datetime(2026, 8, 11, 11, 0, tzinfo=timezone.utc),
        center_lon=-0.65,
        center_lat=42.35,
        notes="EMSR921 wildfire plume over northern Aragon (verified in CK2).",
    ),
    EUSceneSpec(
        scene_id="emsr830_vesuvius_italy_20250809",
        title="Mount Vesuvius / Campania",
        country="Italy",
        category="smoke",
        source_tag="EMSR830",
        dt_utc=datetime(2025, 8, 9, 12, 0, tzinfo=timezone.utc),
        center_lon=14.42,
        center_lat=40.82,
        notes="EMSR830 Southern Italy wildfire smoke plume over Vesuvius / Campania.",
    ),
    EUSceneSpec(
        scene_id="aude_corbieres_20250806",
        title="Ribaute / Corbieres (Aude)",
        country="France",
        category="smoke",
        source_tag="EFFIS",
        dt_utc=datetime(2025, 8, 6, 12, 0, tzinfo=timezone.utc),
        center_lon=2.85,
        center_lat=43.06,
        notes="EFFIS Corbieres wildfire smoke plume in southern France (day-after midday pass).",
    ),
    EUSceneSpec(
        scene_id="emsr837_west_spain_20250815",
        title="Ourense / Zamora (NW Spain)",
        country="Spain",
        category="smoke",
        source_tag="EMSR837",
        dt_utc=datetime(2025, 8, 15, 14, 30, tzinfo=timezone.utc),
        center_lon=-7.10,
        center_lat=42.10,
        notes="EMSR837 August 2025 mega-fires across Galicia / Castile and Leon.",
    ),
    EUSceneSpec(
        scene_id="emsr833_patras_greece_20250812",
        title="Achaia / Patras",
        country="Greece",
        category="smoke",
        source_tag="EMSR833",
        dt_utc=datetime(2025, 8, 12, 13, 0, tzinfo=timezone.utc),
        center_lon=21.75,
        center_lat=38.15,
        notes="EMSR833 western Greece coastal wildfire smoke.",
    ),
    EUSceneSpec(
        scene_id="clouds_france_autumn_20251025",
        title="Northern France / Paris Basin Clouds",
        country="France",
        category="cloudy_none",
        source_tag="CloudControl",
        dt_utc=datetime(2025, 10, 25, 11, 30, tzinfo=timezone.utc),
        center_lon=1.80,
        center_lat=48.50,
        notes="Dense autumn frontal cloud deck over northern France (smoke-free control).",
    ),
    EUSceneSpec(
        scene_id="clouds_alps_po_20251115",
        title="Alps & Po Valley Clouds",
        country="Italy/Switzerland",
        category="cloudy_none",
        source_tag="CloudControl",
        dt_utc=datetime(2025, 11, 15, 11, 30, tzinfo=timezone.utc),
        center_lon=9.50,
        center_lat=45.50,
        notes="Winter fog/stratus & Alpine cloud cover with zero wildfire smoke.",
    ),
    EUSceneSpec(
        scene_id="clouds_biscay_marine_20251020",
        title="Bay of Biscay Marine Stratocumulus",
        country="France/Atlantic",
        category="cloudy_none",
        source_tag="CloudControl",
        dt_utc=datetime(2025, 10, 20, 12, 0, tzinfo=timezone.utc),
        center_lon=-4.50,
        center_lat=45.50,
        notes="Bright broken stratocumulus over ocean/coast for Cloud FPR check.",
    ),
]


def scenes_to_dataframe(scenes: list[EUSceneSpec] = THURSDAY_PILOT_SCENES) -> "pd.DataFrame":
    """Convert a list of EUSceneSpec entries into a summary DataFrame."""
    import pandas as pd

    rows = []
    for s in scenes:
        d = asdict(s)
        d["dt_utc"] = s.dt_utc.strftime("%Y-%m-%d %H:%M UTC")
        rows.append(d)
    return pd.DataFrame(rows)


def fetch_and_cache_eu_scenes(
    scenes: list[EUSceneSpec],
    cache_dir: Path,
    tmp_dir: Path,
    datastore=None,
    collection_id: str = DEFAULT_MTG_COLLECTION,
    channels: list[str] | None = None,
    tile_size: int = 256,
    resolution_m: float = 1000.0,
) -> dict[str, Path]:
    """Download each unique MTG-FCI timestamp once, crop 256x256 tiles, and cache as .npz."""
    cache_dir = Path(cache_dir)
    tmp_dir = Path(tmp_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cached_paths: dict[str, Path] = {}
    groups: dict[tuple[datetime, int], list[EUSceneSpec]] = defaultdict(list)

    for scene in scenes:
        out_npz = cache_dir / f"{scene.scene_id}.npz"
        if out_npz.exists():
            cached_paths[scene.scene_id] = out_npz
        else:
            groups[(scene.dt_utc, scene.window_minutes)].append(scene)

    if not groups:
        print(f"All {len(scenes)} EU scenes already cached in {cache_dir}.")
        return cached_paths

    if datastore is None:
        datastore = get_eumdac_datastore()
    collection = datastore.get_collection(collection_id)
    req_channels = list(channels) if channels is not None else list(FCI_SMOKE_CHANNELS)

    for (dt_utc, window_min), batch in sorted(groups.items(), key=lambda kv: kv[0][0]):
        start = dt_utc
        end = dt_utc + timedelta(minutes=window_min)
        products = list(collection.search(dtstart=start, dtend=end))
        if not products:
            print(f"[WARN] No MTG-FCI products found for {dt_utc:%Y-%m-%d %H:%M UTC} (+{window_min}m).")
            continue

        product = products[0]
        zip_path = tmp_dir / f"{product}.zip"
        extract_dir = tmp_dir / str(product)
        try:
            print(f"Downloading {dt_utc:%Y-%m-%d %H:%M UTC} ({len(batch)} scene(s)): {product}")
            if not zip_path.exists():
                with product.open() as src, open(zip_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            extract_product_zip(zip_path, extract_dir=extract_dir)
            scn = load_fci_scene(extract_dir, channels=req_channels)

            for scene in batch:
                try:
                    bands, coords, meta = load_and_crop_tile_256(
                        scn,
                        center_lon=scene.center_lon,
                        center_lat=scene.center_lat,
                        channels=req_channels,
                        tile_size=tile_size,
                        resolution_m=resolution_m,
                    )
                    meta.update(
                        {
                            "scene_id": scene.scene_id,
                            "title": scene.title,
                            "country": scene.country,
                            "category": scene.category,
                            "source_tag": scene.source_tag,
                            "dt_utc": scene.dt_utc.isoformat(),
                            "notes": scene.notes,
                            "product_id": str(product),
                        }
                    )
                    out_npz = cache_dir / f"{scene.scene_id}.npz"
                    save_tile_npz(out_npz, bands=bands, coords=coords, meta=meta)
                    cached_paths[scene.scene_id] = out_npz
                    print(f"  Cached {scene.scene_id} -> {out_npz.name}")
                except Exception as scene_exc:
                    print(
                        f"  [ERROR] Failed scene {scene.scene_id}: "
                        f"{type(scene_exc).__name__}: {scene_exc}"
                    )
        except Exception as exc:
            print(f"[ERROR] Failed {dt_utc:%Y-%m-%d %H:%M UTC}: {type(exc).__name__}: {exc}")
        finally:
            zip_path.unlink(missing_ok=True)
            shutil.rmtree(extract_dir, ignore_errors=True)

    return cached_paths
