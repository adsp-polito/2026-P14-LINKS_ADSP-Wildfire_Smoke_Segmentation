# European Pixel-Level Smoke Ground Truth (Evaluation Only)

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
- **13 extended Euro-Mediterranean smoke scenes** (`source == "eu_scene_ext"`, with full FCI channels: SWIR-NIR & BTD 3.8–10.5 µm) covering Italy (Sardinia, Sicily), Portugal, Greece, Cyprus, Turkey, Spain, and Morocco — listed in `batch_all.csv`.
- **`MTG-test` is strictly untouched** (locked for the final unbiased evaluation).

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
