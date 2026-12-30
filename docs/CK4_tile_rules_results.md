# Tile Decision Rules & GT-Coverage Evaluation on the Phase 3 Models (30 Dec 2026)

Results from `notebooks/smokeviz/ck4_phase3_tile_rules.ipynb`: the Phase 3 integration notebook (`ck4_phase3_integration.ipynb`, branch `amin/hard-negatives`) re-executed end to end, plus one extra cell at the end. No retraining: the same 6 checkpoints (CK3 B0 3 seeds + HardNeg B0 3 seeds) and the same post-processing rules (raw `argmax`, Elena, Marco, M1A 0.60 / 0.65).

Summary CSVs are on the shared Drive in `results/ck4_phase3_integration/`: `leo_cov_rule_eu36.csv`, `leo_cov_rule_eu36_curve.csv`, `leo_cov_rule_eu36_per_tile.csv`, `leo_decision_rules_all_models.csv`. **`MTG-test` (`90 no_smoke + 59 smoke`) was never loaded or touched.**

**Reproducibility check passed**: every table of the original Phase 3 notebook (master table, MTG-val statistics, per-scene EU-FCI table, tile-rule diagnostic) is reproduced digit for digit (e.g. CK3 B0 Ens raw: EU px IoU `0.415`, MTG-val `7/94` FA, `42/48` found, AUPRC `0.917`, Zen88 `7/88`).

---

## 1. Questions

1. **Evaluation**: the CK3 tile rule (`predicted smoke area > 1%`) counts a smoke tile as "found" even when the predicted smoke lies somewhere else in the tile, or covers an area many times larger than the plume. How many smoke tiles are *really* found, i.e. with the prediction on the plume?
2. **Decision**: the Phase 3 diagnostic suggested replacing `area > 1%` with a connected-blob rule (`max_cc >= 64 px`, largest connected smoke component of at least 64 px, ~0.1% of a 256×256 tile) to recover small plumes. What does it cost on **all** smoke-free sets, and how does the mentor model compare **under the same rule**?

## 2. Setup

### 2.1 GT-coverage hit (evaluation only, needs pixel GT)

A smoke tile is a **HIT** if both hold:

- **coverage** = `|pred ∩ GT| / |GT| ≥ 0.50` (the prediction covers at least half of the real plume);
- **precision** = `|pred ∩ GT| / |pred| ≥ 0.20` (at least 20% of the predicted smoke is on the plume; without this guard a model predicting the whole tile would always score 100% coverage).

Both thresholds were **fixed before running the evaluation** and were not changed afterwards; the full curve over coverage thresholds `0.10–0.90` is reported for transparency. A tile counts as **"found but wrong place"** if `area > 1%` fires but the tile is not a HIT.

Pixel GT exists only on the **36 EU pixel-GT tiles** (`splits/mtg_pixel_labels/`: `28` smoke, of which `10` with GT smoke `< 1%` of the tile and `18` from MTG-val, plus `8` negatives). The other MTG-val tiles have tile labels only; mentor softlabels are another model's predictions and are **not** used as GT. On smoke-free tiles there is no plume, so false alarms keep being measured with the decision rule.

### 2.2 Tile decision rules (operational, predictions only)

- `area > 1%`: more than 655 predicted smoke pixels in the tile (CK3 rule);
- `max_cc >= 64 px`: the largest connected predicted smoke component (8-connectivity) has at least 64 pixels.

Evaluated for all 18 pipelines and for the mentor softlabels on MTG-val (`94 no_smoke + 48 smoke`), Zen88 (`88` Zenodo smoke-free tiles of SmokeViz test 2022), NewS3 (`63` HMS-verified GOES-16 smoke-free tiles) and the `8` EU negatives.

---

## 3. Results — GT-Coverage Hits (36 EU Pixel-GT Tiles)

| Model | HIT (`/28`) | HIT small `<1%` (`/10`) | HIT MTG-val (`/18`) | Found `area>1%` | Found but wrong place | Median coverage | Median precision | EU px IoU (36) | EU neg FA `area>1%` / `max_cc≥64` (`/8`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CK3 B0 Ens (raw) | `20` | `4` | `13` | `25` | `7` | `1.00` | `0.29` | `0.415` | `0 / 1` |
| CK3 B0 Ens + Elena | `19` | `4` | `12` | `26` | `8` | `1.00` | `0.23` | `0.312` | `0 / 1` |
| CK3 B0 Ens + M1A (0.60) | `23` | `5` | `15` | `25` | `4` | `0.99` | `0.35` | `0.475` | `0 / 1` |
| CK3 B0 Ens + M1A (0.65) | `24` | `6` | `16` | `23` | `2` | `0.96` | `0.41` | `0.524` | `0 / 1` |
| HardNeg B0 Ens (raw) | `20` | `3` | `13` | `26` | `6` | `1.00` | `0.30` | `0.438` | `0 / 1` |
| HardNeg B0 Ens + Elena | `15` | `3` | `10` | `26` | `12` | `1.00` | `0.23` | `0.310` | `1 / 2` |
| HardNeg B0 Ens + M1A (0.65) | `24` | `6` | `16` | `23` | `2` | `0.95` | `0.44` | `0.542` | `0 / 1` |
| HardNeg B0 Ens (cal) + M1A (0.60) | `22` | `4` | `14` | `24` | `3` | `0.98` | `0.37` | `0.461` | `0 / 1` |
| **HardNeg B0 Ens (cal) + M1A (0.65)** | **`24`** | **`6`** | **`16`** | `22` | **`2`** | `0.94` | **`0.46`** | **`0.536`** | `0 / 1` |
| Super-Ens 6xB0 (raw) | `21` | `4` | `14` | `25` | `6` | `1.00` | `0.29` | `0.428` | `0 / 1` |
| Super-Ens 6xB0 (cal) + Elena* | `16` | `4` | `11` | `26` | `11` | `1.00` | `0.23` | `0.316` | `0 / 1` |
| Super-Ens 6xB0 (cal) + M1A (0.60) | `22` | `4` | `14` | `24` | `3` | `0.99` | `0.35` | `0.460` | `0 / 1` |
| Super-Ens 6xB0 (cal) + M1A (0.65) | `23` | `5` | `15` | `23` | `2` | `0.96` | `0.43` | `0.524` | `0 / 1` |
| *Ref: Mentor softlabels* (MTG-val tiles only) | *`15/18`* | *`5/7`* | *`15`* | *`14/18`* | *`3`* | *`0.95`* | *`0.36`* | *–* | *–* |

Remaining pipelines (Marco, `CK3 (cal) + M1A 0.60`, `HardNeg + M1A 0.60`, `Super-Ens + M1A 0.60` uncalibrated) are in the executed notebook and in `leo_cov_rule_eu36.csv`; none of them changes the reading below.

**Coverage curve**: for coverage thresholds `0.10 → 0.50` the number of HITs changes by at most 1 tile for every model, and drops only at `0.75–0.90`: the ranking does not depend on the exact coverage threshold.

**Smoke tiles not hit by `Super-Ens 6xB0 (cal) + M1A (0.60)`** (per-tile values for every model in `leo_cov_rule_eu36_per_tile.csv`):

| Tile | GT % | Coverage | Precision | Reading |
|---|---:|---:|---:|---|
| MTG-val e49609 (3 timestamps) | `0.12–0.37` | `1.00` | `0.13–0.16` | plume found, predicted blob ~7× larger than the plume |
| MTG-val e72238 T1240 | `0.41` | `0.00` | `0.00` | plume missed |
| Chalkidiki (GR) | `0.17` | `0.00` | `0.00` | plume missed |
| Arzana (Sardinia) | `0.21` | `0.70` | `0.01` | sea clouds predicted as smoke (prediction is 99% outside the plume); counted as "found" by `area > 1%` |

---

## 4. Results — Tile Decision Rules on All Smoke-Free Sets

| Model | MTG FA `area>1%` → `max_cc≥64` | MTG found `area>1%` → `max_cc≥64` | Zen88 FA | NewS3 FA |
|---|---|---|---|---|
| CK3 B0 Ens (raw) | `7 → 12 /94` | `42 → 47 /48` | `7 → 19 /88` | `4 → 10 /63` |
| CK3 B0 Ens + M1A (0.65) | `3 → 9` | `38 → 47` | `2 → 11` | `8 → 11` |
| HardNeg B0 Ens (raw) | `8 → 15` | `42 → 46` | `10 → 17` | `1 → 2` |
| HardNeg B0 Ens (cal) + M1A (0.60) | `3 → 7` | `40 → 44` | `7 → 11` | `1 → 1` |
| **HardNeg B0 Ens (cal) + M1A (0.65)** | **`2 → 7`** | **`38 → 44`** | **`5 → 11`** | **`1 → 1`** |
| Super-Ens 6xB0 (cal) + M1A (0.60) | `4 → 7` | `40 → 45` | `5 → 11` | `1 → 2` |
| Super-Ens 6xB0 (cal) + M1A (0.65) | `3 → 7` | `38 → 45` | `3 → 11` | `1 → 2` |
| *Ref: Mentor softlabels* | *`8 → 14`* | *`38 → 47`* | *–* | *–* |

---

## 5. Reading

1. **The models almost never miss the plume; they over-predict around it.** Median coverage is `0.94–1.00` for every pipeline: what separates them is precision. Under `area > 1%`, up to `7` (CK3 raw) and `8–12` (Elena) of the `28` smoke tiles are counted as found with the prediction mostly outside the plume or far wider than it.
2. **M1A (0.65) is the step that matters in Europe**: HITs go from `20/28` (CK3 raw) to `24/28`, small plumes from `4/10` to `6/10`, "found but wrong place" from `7` to `2`. CK3, HardNeg and HardNeg (cal) with M1A 0.65 are tied at `24/28`; the 6-model Super-Ensemble does not add anything (`23/28`).
3. **Elena thresholds are the worst choice for Europe** (`15–19/28` HITs, `8–12` wrong-place tiles, masks `3–4×` larger than GT). Their gain is real only on SmokeViz test 2022 (`IoU ≥light` up to `0.593`, `CK4_hardneg_results.md`), where wide HMS polygons reward wide light halos.
4. **`max_cc >= 64` buys recall with false alarms, also outside MTG-val.** On the proposed model it moves MTG-val from `2/94` FA, `38/48` found to `7/94`, `44/48`, but **doubles the US dark-land false alarms (Zen88 `5 → 11/88`)** and adds `1/8` EU negative false alarm. The Phase 3 diagnostic measured the rule on MTG-val only.
5. **Under `max_cc >= 64`, M1A 0.65 gives the same tile-level numbers as M1A 0.60** (HardNeg (cal): `7/94`, `44/48`, `11/88`, `1/63` for both) **with tighter masks** (EU px IoU `0.536` vs `0.461`, HITs `24` vs `22`): if the blob rule is adopted, M1A 0.65 should be used.
6. **Same rule, fair comparison with the mentor softlabels**: with `area > 1%`, `2/94` FA vs `8/94` at the same `38/48` found; with `max_cc >= 64`, `7/94` vs `14/94` at `44/48` vs `47/48`. On the 18 MTG-val smoke tiles with pixel GT, `16/18` HITs vs `15/18` for the mentor.
7. **Bright clouds**: CK3 with M1A keeps `8–11/63` false alarms on the bright GOES-16 negatives, HardNeg-based pipelines `1–2/63`: the hard-negative retraining is what makes the configuration robust there.

## 6. Honest Limits

- **Small samples**: `28` smoke tiles; the `10` small plumes come from **6 events** (MTG-val e49609 ×3, e72238 ×3, e89455 ×1, plus Arzana, Ierapetra, Chalkidiki). Differences of 1–2 tiles are within noise.
- **No significant MTG-val gain over CK3**: for `HardNeg (cal) + M1A 0.65` the AUPRC difference is `+0.015 [−0.046, +0.093]` (95% event bootstrap) and the tile changes are not significant (FA removed `5` / new `0`, `p = 0.062`; smoke tiles lost `4` / recovered `0`, `p = 0.125`; McNemar, indicative since tiles of the same event are not independent).
- **Model and rule are chosen on MTG-val and on the EU pixel-GT set**, so the numbers above are optimistic by construction. The final, unbiased check is the single `MTG-test` evaluation with the configuration fixed in advance.
- **EU pixel GT is drawn by the team** (blind to model outputs, protocol in `splits/mtg_pixel_labels/README.md`), not by an external annotator.
- **The 20% precision guard is strict for plumes `< 0.5%` of the tile** (e49609: plume fully covered, still not a HIT). It was kept as pre-registered.

## 7. Proposed Final Configuration (to confirm as a team before unlocking MTG-test)

- **Mask**: `HardNeg B0 Ens (cal) + M1A (0.65)` (3 checkpoints `b0_hn_df_none10{,_s123,_s7}`, `T* = 1.361`, hysteresis `tau_core = 0.70`, `tau_light = 0.65`, `min_cc_area = 25`).
- **Tile rule**: two operating points, one to be declared **primary** before MTG-test, the other reported as secondary:

| Operating point | MTG-val FA | MTG-val found | Zen88 FA | NewS3 FA | EU neg FA |
|---|---:|---:|---:|---:|---:|
| `area > 1%` (conservative) | `2/94` | `38/48` | `5/88` | `1/63` | `0/8` |
| `max_cc >= 64 px` (higher recall) | `7/94` | `44/48` | `11/88` | `1/63` | `1/8` |

- **To report on MTG-test**: tile FA and smoke tiles found under both rules, AUPRC (p99 score), and the same numbers for CK3 B0 Ens (raw) and the mentor softlabels as references.
- **To report on the EU pixel-GT set**: EU px IoU, GT-coverage HITs (`/28`, small `/10`), found-but-wrong-place count.
