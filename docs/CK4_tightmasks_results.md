# Tighter Masks in Europe & Cross-Domain Sanity Check (27 Dec 2026)

Results and decisions from two executed notebooks on branch `filippo/tight-masks` (`CK4_PLAN.md` §4.3 — Limits **L1** and **L2**, personas *Marco* and *Elena*):

| Artifact | Purpose |
|---|---|
| `splits/mtg_pixel_labels/` | First human-annotated European pixel-level smoke evaluation set (`38` tiles: `28` smoke, `8` `no_smoke` incl. `3` pilot cloud controls, `5` `unsure` excluded → **`36` evaluated**). Evaluation only — never used in training |
| `src/eumetsat/tight_masks.py` | Reusable zero-retraining mask-refinement functions (`M1A` hysteresis, `M1B` RGB color guided filter, `M2` SAM trim-only prompts, `M3` MTG-FCI physical cloud mask) |
| `notebooks/mtg_eu/mtg_tight_masks_eval.ipynb` | Executed Round-2 evaluation across all `36` EU pixel-GT tiles, head-to-head vs Mentor softlabels (`19` MTG-val tiles), and full `MTG-val` (`94 no_smoke + 48 smoke`, incl. SAM on all `142` tiles) |
| `notebooks/smokeviz/smokeviz_m1a_sanity_check.ipynb` | Executed cross-domain sanity check of `M1A` and `M1B` on US `SmokeViz test 2022` (`15,809` smoke + `88` Zenodo `None` tiles) |

All outputs and summary CSVs are stored on the shared Google Drive (`results/mtg_tight_masks_eval/`). **`MTG-test` (`90 no_smoke + 59 smoke`) was never loaded or touched.**

---

## 1. European Pixel-Level Benchmark (`splits/mtg_pixel_labels/`)

At CK3, `SegFormer-B0` (`3-seed ensemble: 42, 123, 7`) already transferred well from GOES (USA) to Meteosat-12 (Europe) *at tile level* (`42/48` found, `7/94` false alarms on `MTG-val` vs `38/48` and `8/94` for the mentor's model), but predicted masks were overly wide (`light`-smoke halos around dense cores) and Europe lacked pixel-level ground truth.

| Source | Total annotated | Smoke | `no_smoke` | `unsure` (excluded) | Physical references used during annotation |
|---|---:|---:|---:|---:|---|
| EU pilot scenes | `5` (+ `3` cloud controls) | `4` | `0` (+ `3` cloud) | `1` (Aude) | RGB + SWIR-NIR + BTD `3.8–10.5 µm` |
| `MTG-val` (`8` fire events) | `20` | `18` | `1` | `1` | RGB + Hotspot + Enhanced RGB |
| Extended EU-Med scenes* | `13` | `6` | `4` | `3` | RGB + SWIR-NIR + BTD `3.8–10.5 µm` |
| **Total evaluated** | **`36` evaluated** | **`28`** | **`8`** | **`5` excluded** | **`17` with full FCI bands · `19` with Mentor softlabels** |

*\*Fetched from EUMETSAT using the mentor's Rayleigh True-Color RGB recipe (Sardinia, Portugal, Greece, Turkey, Spain, Morocco). Two 23 Jul 2025 timestamps (Sicily/Cyprus) were missing in the FCI archive.*

**Scientific safeguards:**
1. **100% Zero-Shot**: masks are strictly for evaluation only, never training or fine-tuning.
2. **Blind annotation**: neither `SegFormer-B0` predictions nor Mentor softlabels were displayed during annotation.
3. **`MTG-test` locked**: reserved for the single final unbiased evaluation (`Phase 4`).
4. **Repo hygiene**: lightweight masks/polygons/manifests (`58 KB`) live in `splits/mtg_pixel_labels/`; raw tiles in `data/` are gitignored.

---

## 2. Refinement Methods Evaluated (Zero Retraining)

All methods operate directly on the probability maps of the CK3 `SegFormer-B0` 3-seed ensemble (`b0_df_none10{,_s123,_s7}.pt`):

- **M1A — Hysteresis + min-blob filter** (`tau_core = 0.70`, `tau_light = 0.60` or `0.65`, connected components `< 25 px` removed; **`< 2 ms/tile` on CPU**): raises confidence required for outer `light` halo pixels while preserving `light` pixels connected to a confident `medium/heavy` core.
- **M1B — RGB Color Guided Filter** (He et al., 2013; `r = 8`, `t = 0.60/0.65`; `~5 ms/tile` on CPU): edge-aware smoothing guided by the real RGB image so halo pixels over clean dark sea/land drop below threshold.
- **M2 — Meta SAM (`sam-vit-base`)** (trim-only intersection): prompted exclusively from B0 outputs (box + 3 core points + 3 background points; 10th-percentile fallback for `100%`-smoke tiles such as Ourense), then intersected with B0 so SAM can only trim, never invent smoke.
- **M3 — MTG-FCI Physical Cloud Mask** (`vis_06`, `nir_22`, `ir_38`, `ir_105`): suppresses bright clouds (high reflectance at both `0.6 µm` and `2.2 µm`) while guarding true active fires (`BTD ≥ 50 K` or `IR 3.8 ≥ 335 K`).

---

## 3. Master Results — Round 2 (`36` EU Pixel-GT Tiles + Full `142` `MTG-val`)

| Method | EU px IoU | EU px Prec | EU px Rec | EU px F1 | Area Ratio | Mean+ IoU | Neg FA (`/8`) | `MTG-val` FPR (`/94`) | `MTG-val` Rec (`/48`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CK3 B0 Ens. (raw `argmax`) | `0.415` | `0.419` | `0.980` | `0.587` | `2.34×` | `0.305` | `0` | `7.4% (7)` | `87.5% (42)` |
| **M1A hyst (`c=0.70, l=0.60`)** | **`0.475`** | `0.481` | `0.973` | `0.644` | `2.02×` | `0.374` | `0` | **`5.3% (5)`** | **`85.4% (41)`** |
| **M1A hyst (`c=0.70, l=0.65`)** | **`0.524`** | **`0.535`** | `0.961` | **`0.687`** | **`1.80×`** | **`0.412`** | `0` | **`3.2% (3)`** | **`79.2% (38)`** |
| M1B guided (`r=8, t=0.65`) | `0.529` | `0.543` | `0.954` | `0.692` | `1.76×` | `0.401` | `0` | `3.2% (3)` | `72.9% (35)` |
| M2 SAM core-pres (on raw) | `0.476` | `0.487` | `0.953` | `0.645` | `1.95×` | `0.357` | `0` | `6.4% (6)` | `79.2% (38)` |
| M2 SAM core-pres (on M1A `l=0.60`) | `0.521` | `0.536` | `0.949` | `0.685` | `1.77×` | `0.409` | `0` | `4.3% (4)` | `77.1% (37)` |
| M2 SAM core-pres (on M1A `l=0.65`) | `0.553` | `0.573` | `0.941` | `0.713` | `1.64×` | `0.430` | `0` | `3.2% (3)` | `75.0% (36)` |
| M2 (on raw) + M3 PhysCloud* | `0.478` | `0.490` | `0.952` | `0.647` | `1.94×` | `0.357` | `0` | `6.4% (6)` | `79.2% (38)` |

*\*M3 PhysCloud applies only to the `17` EU scenes with full FCI multispectral bands (subset IoU: `0.473` raw → `0.536` M2 → `0.539` M2+M3).*

---

## 4. Head-to-Head vs Mentor Softlabels (`19` `MTG-val` Pixel-GT Tiles + `142` `MTG-val`)

| Model / Method | 19-tile IoU | Prec | Rec | Area Ratio | `MTG-val` FPR (`/94`) | `MTG-val` Rec (`/48`) |
|---|---:|---:|---:|---:|---:|---:|
| CK3 B0 Ens. (raw) | `0.302` | `0.305` | `0.970` | `3.18×` | `7.4% (7)` | `87.5% (42)` |
| Mentor softlabels (ref) | `0.359` | `0.370` | `0.920` | `2.49×` | `8.5% (8)` | `79.2% (38)` |
| **M1A hyst (`c=0.70, l=0.60`)** | **`0.377`** | `0.385` | `0.948` | `2.46×` | **`5.3% (5)`** | **`85.4% (41)`** |
| **M1A hyst (`c=0.70, l=0.65`)** | **`0.419`** | **`0.436`** | `0.914` | **`2.10×`** | **`3.2% (3)`** | **`79.2% (38)`** |
| M2 SAM core-pres (on raw) | `0.348` | `0.364` | `0.893` | `2.46×` | `6.4% (6)` | `79.2% (38)` |
| M2 SAM core-pres (on M1A `l=0.60`) | `0.415` | `0.438` | `0.885` | `2.02×` | `4.3% (4)` | `77.1% (37)` |
| M2 SAM core-pres (on M1A `l=0.65`) | `0.444` | `0.479` | `0.858` | `1.79×` | `3.2% (3)` | `75.0% (36)` |

---

## 5. Before vs After on the `10` Annotated EU-FCI Scenes

| EU-FCI Scene | GT % | Raw B0 | M1A (`l=0.60`) | M2 SAM (raw) | M2 + M3 PhysFCI |
|---|---:|---:|---:|---:|---:|
| Mount Vesuvius / Campania (IT) | `3.75` | `13.4% \| 0.27` | `11.2% \| 0.32` | **`9.3% \| 0.37`** | `9.3% \| 0.37` |
| Aragon / Jaca-Riglos (ES) | `1.50` | `6.2% \| 0.24` | `4.5% \| 0.34` | **`3.8% \| 0.39`** | `3.8% \| 0.39` |
| Achaia / Patras (GR) | `6.06` | `16.7% \| 0.26` | `14.4% \| 0.29` | **`12.7% \| 0.31`** | `12.7% \| 0.31` |
| Ourense / Zamora (ES) | `66.88` | `100.0% \| 0.67` | `100.0% \| 0.67` | `99.9% \| 0.67` | `99.3% \| 0.67` |
| Arzana / Ogliastra, Sardinia (IT) | `0.21` | `21.4% \| 0.01` | `15.3% \| 0.00` | `16.3% \| 0.00` | `15.3% \| 0.00` |
| Arouca / Northern Portugal (PT) | `2.85` | `10.2% \| 0.28` | `7.2% \| 0.35` | `7.9% \| 0.35` | `7.9% \| 0.35` |
| Vouzela / Caramulo (PT) | `18.16` | `36.7% \| 0.49` | `34.5% \| 0.53` | **`30.6% \| 0.59`** | `30.6% \| 0.59` |
| Ierapetra / SE Crete (GR) | `0.52` | `3.2% \| 0.16` | **`2.1% \| 0.25`** | `2.3% \| 0.19` | `2.3% \| 0.19` |
| Chalkidiki / Siviri (GR) | `0.17` | `0.0% \| 0.00` | `0.0% \| 0.00` | `0.0% \| 0.00` | `0.0% \| 0.00` |
| Izmir / Seferihisar (TR) | `6.95` | `12.2% \| 0.57` | `11.0% \| 0.63` | **`8.1% \| 0.77`** | `8.1% \| 0.77` |

*Cell format: `% smoke area | IoU vs Human GT`. All `8` negative controls remain at `0/8` false alarms (Huelva `0.74% < 1%`, others `0.0%`).*

---

## 6. Cross-Domain Sanity Check — SmokeViz Test 2022 (USA)

Executed in `notebooks/smokeviz/smokeviz_m1a_sanity_check.ipynb` (`15,809` smoke + `88` Zenodo `None` tiles). CK3 raw reproduction matched reference exactly (`0.572 / 0.461 / 0.371`, `0.32%` px FPR, `7/88` FA):

| Method | US IoU `≥L` | US IoU `≥M` | US IoU `H` | US Zen88 px FPR (`FA/88`) | EU px IoU (`36`) | EU FA (`/94`) | EU Recall (`/48`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CK3 B0 Ens. (raw `argmax`) | `0.572` | `0.461` | `0.371` | `0.32% (7)` | `0.415` | `7.4% (7)` | `87.5% (42)` |
| M1A hyst (`c=0.70, l=0.55`) | `0.557` | `0.461` | `0.371` | `0.25% (5)` | – | – | – |
| **M1A hyst (`c=0.70, l=0.60`)** | `0.534` | `0.461` | `0.371` | **`0.18% (4)`** | **`0.475`** | **`5.3% (5)`** | **`85.4% (41)`** |
| **M1A hyst (`c=0.70, l=0.65`)** | `0.506` | `0.461` | `0.371` | **`0.12% (2)`** | **`0.524`** | **`3.2% (3)`** | **`79.2% (38)`** |
| M1A hyst (`c=0.70, l=0.70`) | `0.472` | `0.461` | `0.371` | `0.08% (2)` | `0.571` | `3.2% (3)` | `72.9% (35)` |
| M1B guided (`r=8, t=0.60`) | `0.534` | `0.461` | `0.371` | `0.14% (3)` | `0.476` | `3.2% (3)` | `79.2% (38)` |

**Key takeaway:** Dense cores (`≥Medium` and `Heavy`) are **100% untouched** on both continents, while false alarms drop **−71% in the US (`7 → 2/88`)** and **−57% in Europe (`7 → 3/94`)**. US `IoU ≥L` drops because SmokeViz HMS polygons reward wide `light` halos — so keep raw `argmax` (or Amin's cumulative thresholds) on SmokeViz HMS evaluation, and use `M1A` as the European / Civil Protection tightening calibration (**`+10.9 pts` EU pixel IoU**, beats Mentor on every metric).

---

## 7. Decision, Honest Limits & Phase 3 Handoff

- **Operational winner (*Marco* / Civil Protection):** **`M1A Hysteresis`** (`l=0.60` high-recall or `l=0.65` low-FA). It dominates SAM at matched recall (`l=0.65`: IoU `0.524` vs `0.476`, FPR `3/94` vs `6/94`), beats the Mentor model on **every** pixel- and tile-level metric, and runs in **`< 2 ms/tile` on CPU** with zero extra weights.
- **SAM verdict:** keep only as an optional *on-demand* refinement for *Elena* (ARPA analyst) on large confirmed plumes (`M1A l=0.65 + SAM`: EU IoU `0.553`; Izmir `0.57 → 0.77`, Vouzela `0.49 → 0.59`), since it costs `375 MB` + GPU and drops `2–4` thin-plume tiles.
- **Honest limits connecting to other CK4 workstreams:**
  1. **Ourense / Zamora (`100% → 99.3%`)**: B0 predicts `medium/heavy` rather than `light` across the tile, so `M1A`/`M2` cannot trim it → requires stronger visual representations (Leo's L3 workstream).
  2. **Arzana / Sardinia (`0.21%` GT vs `21.4% → 15.3%` predicted)**: semi-transparent clouds over the Tyrrhenian Sea mistaken for smoke → prime integration test case for Amin's **`HardNeg B0` + `M1A`** (L4 workstream).
  3. **Tiny plumes `< 1%` (`655 px` on `256×256`)**: `7` annotated `MTG-val` tiles (`e49609` `0.12–0.37%`, `e72238` `0.41–0.70%`, `e89455` `0.75%`) plus Ierapetra (`0.52%`), Chalkidiki (`0.17%`), and Arzana (`0.21%`) contain real smoke strictly below the `1%` tile-detection rule → directly motivates Leo's error analysis on the `< 1%` tile threshold.
- **Next step (Phase 3 Integration → Phase 4 `MTG-test`):** once `amin/hard-negatives` is merged into `main`, evaluate `CK3 B0` vs `HardNeg B0` vs the `6-model` `CK3 + HardNeg` super-ensemble with `M1A` and Amin's calibrated cumulative probabilities on these `36` EU pixel-GT tiles + `MTG-val` before unlocking `MTG-test` **once**.
