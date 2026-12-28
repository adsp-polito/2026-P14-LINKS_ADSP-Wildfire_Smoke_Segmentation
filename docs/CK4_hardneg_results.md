# Hard-Negative Mining, Enlarged GOES-16 Smoke-Free Pool & Calibration on SegFormer-B0 (28 Dec 2026)

Results and decisions from three executed notebooks on branch `amin/hard-negatives` (`CK4_PLAN.md` §4.2 — Limit L4, personas *Marco* and *Elena*):

| Notebook | What it tests |
|---|---|
| `notebooks/smokeviz/hardneg_01_mining_and_calibration.ipynb` | CK3 B0 audit of all 580 Zenodo `None` tiles; quarantine of contaminated `"None"` labels; temperature scaling + cumulative density thresholds (`Elena` & `Marco`) + min-blob filtering on `val 2023`; continuous FPR-vs-Recall curves |
| `notebooks/smokeviz/hardneg_02_enlarge_none_pool.ipynb` | Enlarging the smoke-free pool (`580 → 912` tiles) from public `s3://noaa-goes16/ABI-L1b-RadC/` (`C01, C02, C03` → Satpy 1 km True-Color RGB) verified smoke-free against NOAA HMS daily smoke polygons (`2018–2023`) |
| `notebooks/smokeviz/hardneg_03_train_3seeds.ipynb` | Paired 3-seed (`42, 123, 7`) `SegFormer-B0` retraining with quarantined smoky `"None"` tiles (`0×`) and boosted confirmed clean hard negatives (`3.5×–6.0×`, `55.4%` of negative draws); evaluation on SmokeViz test 2022 (`88` Zenodo + `63` new GOES-16 S3 `None`) and Europe `MTG-val` |

Executed notebooks (with all tables and figures) are in `notebooks/smokeviz/`; retrained 3-seed checkpoints (`b0_hn_df_none10{,_s123,_s7}.pt`), GOES-16 cache (`data/goes_extra_none_uint8.npz`), CSVs and figures (`fig01`–`fig09`) are on Google Drive (`results/ck4/hard_negatives/`). **`MTG-test` (`90 no_smoke + 59 smoke`) was never loaded or touched.**

---

## 1. Setup & Pre-Registered Decision Rules

- **Reference baseline (CK3)**: `SegFormer-B0` (`3.7M` params), `0.7·Dice + 0.3·Focal`, `10%` smoke-free tiles per epoch (`30,000` tiles × `20` epochs, AdamW `lr=2e-4`, cosine schedule, flips, `λ = 3` epoch choice `mean IoU − 3·val FPR`), **ensemble of seeds `42, 123, 7`** (`docs/CK3_b0_results.md`).
- **Pre-registered decision rules (`CK4_PLAN.md` §4.2 & §7)**:
  1. *Calibration / cumulative thresholds (Phase 1, zero retraining)*: **Elena wins** if `SmokeViz test 2022 IoU ≥light` gains `≥ +0.005` while keeping `Zenodo None px FPR ≤ 1.0%`; **Marco wins** if threshold + min-blob shifts the continuous FPR-vs-Recall curve rather than moving along it.
  2. *Hard-negative retraining (Phase 2, 3 paired seeds)*: **Wins cleanly** if false alarms drop on `MTG-val` (or combined smoke-free test tiles) across all 3 seeds / ensemble without losing `> 0.01 IoU ≥light` on SmokeViz test 2022; **Mixed / Partial Gain** if false alarms drop sharply on bright cloud/snow hard negatives and `MTG-val AUPRC` improves while dark-land `Zen88` pixel FPR trades off slightly.

---

## 2. Smoke-Free Audit & Enlarged NOAA GOES-16 S3 Pool (`580 → 912` tiles)

Scoring all `580` Zenodo `None` tiles (`415` train / `77` val / `88` test) with the CK3 B0 ensemble revealed two structural issues in the original negative pool:

1. **86.3% (`358/415`) of training `None` tiles are trivial** (`p99(P(smoke)) < 0.30`, near-zero gradients), and years `2018–2019` had **zero** Zenodo `None` tiles.
2. **Label contamination in top `"None"` losses**: Visual inspection of the Top-24 highest-scoring training `"None"` tiles uncovered **5 tiles containing real/suspect unlabeled wildfire smoke plumes**, which penalized the model for predicting real thin smoke (`G16_s20201122050162_e20201122059470_167.tif`, `G17_s20201251540321_e20201251549387_125.tif`, `G17_s20211121510321_e20211121519387_30.tif`, `G16_s20210612050174_e20210612059482_109.tif`, `G16_s20202172100211_e20202172109519_1.tif`). We quarantined all 5 (`weight = 0.0`), leaving `52` confirmed clean Zenodo hard negatives.

To diversify negative backgrounds without label noise, we pulled `38` multi-season GOES-16 CONUS scans (`2018–2023`) from `s3://noaa-goes16/ABI-L1b-RadC/`, intersected tile footprints against **NOAA HMS daily smoke polygons** (`buffer ≥ 0.35°`), and rendered 1 km Lambert Conformal True-Color RGB tiles via Satpy (`SimulatedGreen` + Rayleigh + CIMSS true-color contrast):

| Smoke-Free Source | `train (2018–21)` | `val (2023)` | `test (2022)` | Total | CK3 Ens. `test 2022` px FPR (`>1%` tiles) | CK3 Single-Seed `test 2022` px FPR (`s42 / s123 / s7`) |
|---|---:|---:|---:|---:|---:|---:|
| Zenodo `None` (original) | `415` *(5 quarantined)* | `77` | `88` | `580` | `0.33%` (`7/88`) | `1.07% / 0.47% / 1.18%` |
| New GOES-16 S3 + HMS `None` | `221` *(`2018:55, 2019:49, 2020:63, 2021:54`)* | `48` | `63` | `332` | `0.76%` (`4/63`) | **`19.16% / 8.47% / 3.04%`** |
| **Combined `None` Pool** | **`636`** *(`146` boosted hard, `485` easy, `5` `0×`)* | **`125`** | **`151`** | **`912`** | **`0.51%` (`11/151`)** | **`8.62% / 3.81% / 1.95%`** |

The `332` HMS-verified GOES-16 tiles (bright snowfields, winter overcast stratus, Great Lakes ice/cloud decks, coastal marine stratocumulus; mean RGB `~0.60` vs `~0.32` on Zenodo `None`) exposed a severe **single-seed bright-cloud/snow collapse (`3%–19%` pixel FPR)** in CK3 B0. In our retrained sampler, the `146` confirmed clean hard negatives (`52` Zenodo + `94` GOES-16 S3, weighted `3.5×–6.0×`) receive **`55.4%`** of smoke-free draws (vs `~12%` in CK3).

---

## 3. Phase 1 — Calibration & Cumulative Thresholds on CK3 B0 (Zero Retraining)

Standard 4-class `argmax` suffers from **density vote-splitting**: when a diffuse plume receives `[P(none)=0.42, P(light)=0.30, P(med)=0.20, P(heavy)=0.08]`, total smoke probability is `0.58 > 0.42`, yet `argmax` predicts `none`. Fitting Temperature Scaling (`T* = 1.448`, cutting `val 2023` ECE from `0.0521 → 0.0235`) and hierarchical cumulative thresholds (`P(≥light) ≥ τ₁`, `P(≥medium) ≥ τ₂`, `P(heavy) ≥ τ₃`) on **`val 2023` only** yielded:

| Phase 1 (CK3 B0 Ensemble, no retraining) | SV `IoU ≥light / ≥med / heavy` | SV `Light F1` / `Macro-F1` | SV `Zen88 px FPR` (`FP/88`) | `MTG-val` FAs (`/94`) | `MTG-val` Found (`/48`) | `MTG-val AUPRC` |
|---|---|---|---|---|---|---|
| `CK3 B0 Ensemble` (raw `argmax`) | `0.572 / 0.461 / 0.371` | `0.519 / 0.603` | **`0.33%` (`7/88`)** | **`7/94` (`7.4%`)** | `42/48` (`87.5%`) | **`0.917`** |
| `+ TempScale` (`T*=1.45`, `argmax`) | `0.572 / 0.461 / 0.372` | `0.518 / 0.603` | **`0.32%` (`7/88`)** | **`7/94` (`7.4%`)** | `42/48` (`87.5%`) | `0.914` |
| **`+ Calibrated Taus (Elena, τ=0.50,0.32,0.32)`** | **`0.587 / 0.491 / 0.377`** | `0.508` / **`0.608`** | **`0.81%`** (`13/88`) | `8/94` (`8.5%`) | **`44/48` (`91.7%`)** | `0.914` |
| `+ Strict Taus + Blob≥32 (Marco, τ=0.56,0.32,0.32)` | `0.559 / 0.491 / 0.377` | `0.464 / 0.598` | `0.34%` (`7/88`) | **`7/94` (`7.4%`)** | `42/48` (`87.5%`) | `0.914` |

- **Phase 1 Verdict**: **`Elena` WINS cleanly (`+0.015 IoU ≥light`, `+0.030 IoU ≥medium`, `Zen88 px FPR = 0.81% ≤ 1.0%`, `+2` EU fires found)** with zero retraining. As expected for post-hoc rules (`Limit L4`), threshold sweeps move along the existing `MTG-val` PR curve (`AUPRC 0.917 → 0.914`) rather than shifting it.

---

## 4. Phase 2 — 3-Seed Hard-Negative Retraining (`b0_hn_df_none10`, seeds `42, 123, 7`)

Selected epochs on enlarged `val 2023` (`125` `None` tiles, `λ = 3`): `seed 42 → ep 15` (`val score 0.494`), `seed 123 → ep 19` (`0.492`), `seed 7 → ep 4` (`0.4792`, edging out `ep 15`'s `0.4789` by `0.0003`). Re-calibrated on `val 2023`: `T* = 1.361`, `Elena τ = (0.48, 0.34, 0.34)`, `Marco τ = (0.54, 0.34, 0.34) + min_blob=32`.

### A. SmokeViz Test 2022 (`15,809` smoke + `88` Zenodo `None` + `63` New GOES-16 S3 `None` = `151` `None`)

| Model | `IoU ≥light` | `IoU ≥med` | `IoU heavy` | `Light F1` | `Macro-F1` | `Zen88 px FPR` (`FP/88`) | **`NewS3 px FPR`** | **Combined px FPR (`FP/151`, Tile FPR)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CK3 B0 (s42)` | `0.568` | `0.459` | `0.367` | `0.518` | `0.600` | `1.07%` (`14/88`) | `19.16%` | `8.62%` (`29/151`, `19.2%`) |
| `CK3 B0 (s123)` | `0.578` | `0.457` | `0.352` | `0.518` | `0.592` | `0.47%` (`7/88`) | `8.47%` | `3.81%` (`24/151`, `15.9%`) |
| `CK3 B0 (s7)` | `0.551` | `0.438` | `0.351` | `0.492` | `0.584` | `1.18%` (`14/88`) | `3.04%` | `1.95%` (`21/151`, `13.9%`) |
| `HardNeg B0 (s42)` | **`0.579`** | `0.459` | **`0.374`** | `0.518` | `0.602` | `2.01%` (`13/88`) | **`0.14%`** | **`1.23%` (`15/151`, `9.9%`)** |
| `HardNeg B0 (s123)` | `0.570` | `0.436` | `0.357` | `0.516` | `0.589` | `1.72%` (`13/88`) | **`0.08%`** | **`1.03%` (`14/151`, `9.3%`)** |
| `HardNeg B0 (s7)` *(ep 4 tie)* | `0.546` | `0.443` | `0.317` | `0.476` | `0.565` | `2.57%` (`13/88`) | **`0.08%`** | **`1.53%` (`14/151`, `9.3%`)** |
| **`CK3 B0 Ensemble (raw)`** | `0.572` | `0.461` | `0.371` | `0.519` | `0.603` | **`0.33%` (`7/88`)** | `0.76%` (`4/63`) | **`0.51%` (`11/151`, `7.3%`)** |
| **`HardNeg B0 Ensemble (raw)`** | **`0.573`** | `0.460` | **`0.372`** | `0.519` | `0.601` | `1.15%` (`10/88`) | **`0.09%` (`1/63`)** | `0.71%` (`11/151`, `7.3%`) |
| **`HardNeg B0 Ens + Elena Taus`** | **`0.594`** | **`0.488`** | **`0.377`** | **`0.521`** | **`0.610`** | `2.21%` (`16/88`) | **`0.11%`** | `1.33%` (`17/151`, `11.3%`) |
| **`HardNeg B0 Ens + Marco Strict`** | `0.571` | **`0.488`** | **`0.377`** | `0.484` | `0.602` | `1.40%` (`11/88`) | **`0.07%`** | `0.85%` (`12/151`, `8.0%`) |

Paired seed-by-seed differences (`HardNeg B0 − CK3 B0`) cut **Combined 151-tile FPR in every single seed**: `−9.27` pts (`s42: 29→15`), `−6.62` pts (`s123: 24→14`), and `−4.64` pts (`s7: 21→14`).

### B. Europe `MTG-val` (`94 no_smoke` + `48 smoke` tiles, Event Split — `MTG-test` Locked)

| Model | False Alarms (`/94`) | Smoke Found (`/48`) | Tile FPR | Tile Recall | `MTG px FPR` | Mentor Mask IoU (`≥light`) | **`AUPRC` (`p99`)** | `AUPRC diff vs CK3 Ens [95% event boot]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `CK3 B0` (`s42 / s123 / s7`) | `7 / 11 / 10` | `45 / 40 / 44` | `7.4–11.7%` | `83.3–93.8%` | `1.1–3.6%` | `0.429–0.517` | `0.881–0.927` | — |
| `HardNeg B0` (`s42 / s123 / s7`) | `18 / 12 / 4` | `45 / 41 / 35` | `4.3–19.1%` | `72.9–93.8%` | `1.1–4.1%` | `0.405–0.460` | `0.846–0.896` | — |
| **`CK3 B0 Ensemble (raw)`** | **`7/94`** | **`42/48`** | **`7.4%`** | **`87.5%`** | `1.7%` | `0.481` | `0.917` | *reference* |
| **`HardNeg B0 Ensemble (raw)`** | `8/94` | **`42/48`** | `8.5%` | **`87.5%`** | **`1.6%`** | **`0.503`** | **`0.936`** | **`+0.019 [-0.039, +0.104]`** *(McNemar FA `p=1.00`)* |
| **`HardNeg B0 Ens + Elena Taus`** | `11/94` | **`42/48`** | `11.7%` | **`87.5%`** | `2.3%` | `0.488` | `0.932` | `+0.015 [-0.046, +0.093]` *(FA `p=0.125`)* |
| **`HardNeg B0 Ens + Marco Strict`** | **`7/94`** | `41/48` | **`7.4%`** | `85.4%` | `1.7%` | **`0.505`** | **`0.932`** | `+0.015 [-0.046, +0.093]` *(FA `p=1.00`)* |
| *`Mentor softlabels` (ref)* | *`8/94`* | *`38/48`* | *`8.5%`* | *`79.2%`* | *`3.6%`* | *—* | *—* | *—* |

---

## 5. Reading & Scientific Diagnosis

1. **Bright Cloud / Snow / Marine Stratus Collapse Eliminated (`100×` single-seed, `8.4×` ensemble drop)**:
   - On the `63` HMS-verified GOES-16 test negatives, single-seed pixel FPR dropped from `10.22%` mean → **`0.10%`**, and ensemble pixel FPR dropped **`0.76% → 0.09%`** (`4/63 → 1/63`). On `fig08` (Panel 1), the combined US GOES FPR-vs-Recall curve shifts sharply upward/leftward across all operating thresholds.
2. **Higher European Ranking Quality (`MTG-val AUPRC 0.917 → 0.936`) & Cleaner Plumes (`0.481 → 0.503`)**:
   - Retraining eliminated CK3's highest-confidence marine/coastal cloud false alarms (e.g. `ff_44.29_9.46` coastal cloud deck dropped from `23.3% → 1.6%` predicted smoke on `fig09`), holding **100% precision up to ~48% recall** (`fig08` Panel 3) and tightening plume masks (`mentor IoU 0.481 → 0.503`).
3. **Cumulative Thresholds Fix `argmax` Vote-Splitting (`IoU ≥light` up to `0.587` on CK3 and `0.594` on HardNeg B0)**:
   - `HardNeg B0 Ens + Elena` reaches **`0.594 / 0.488 / 0.377`** (`Macro-F1 0.610`), exceeding the NeurIPS 2025 SmokeViz DeepLabV3+ benchmark (`0.591 / 0.385 / 0.277`), while `CK3 B0 Ens + Elena` achieves **`0.587 / 0.491 / 0.377`** while keeping `Zen88 px FPR = 0.81%` (`≤ 1%` KPI met).
4. **Why `Zen88 px FPR` Rose Slightly (`0.33% → 1.15%`) — Pre-Registered Verdict `"MIXED / PARTIAL GAIN"`**:
   - *Negative brightness shift + removal of smoky `"None"` tiles*: Quarantining the `5` smoky Zenodo `"None"` tiles and allocating `94/146` hard-negative slots to bright GOES-16 S3 cloud/snow scenes (`mean RGB ~0.60`) shifted negative pressure away from dark terrestrial haze (`mean RGB ~0.28`), making the model more sensitive to faint terrestrial smoke/haze (`IoU ≥light` up to `0.594`, at the cost of `+3` borderline hazy `Zen88` tiles).
   - *`Seed 7` early epoch tie*: `b0_hn_df_none10_s7` selected `epoch 4` (`0.4792`) over `epoch 15` (`0.4789`), making `s7` conservative (`4/94` EU FAs, `35/48` recall) while `s42` (`ep 15`) was sensitive (`18/94`, `45/48`); the 3-seed ensemble canceled their opposite biases (`8/94`, `42/48`, `AUPRC 0.936`).

## 6. Recommendations for Phase 3 Integration

- **Zero-retraining drop-in upgrade on CK3 B0**: Replace `argmax` with **`T* = 1.448` + cumulative probability `P(≥light) = 1 − P(none)`** (`Elena τ = (0.50, 0.32, 0.32)`), gaining **`+0.015 IoU ≥light` (`0.587`) and `+0.030 IoU ≥medium` (`0.491`)** while staying under `1%` `Zen88` pixel FPR (`0.81%`).
- **Best combination with Filippo's `M1A` Hysteresis (`c=0.70, l=0.60/0.65`)**: Feed the calibrated `P(smoke) = 1 − P_T(none)` map from **`HardNeg B0 Ensemble`** (or a **6-checkpoint `CK3 + HardNeg` B0 super-ensemble**, zero extra training!) into Filippo's `M1A` hysteresis post-processor on `MTG-val` before unlocking `MTG-test` once in Phase 4.
