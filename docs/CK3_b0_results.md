# SegFormer-B0 on SmokeViz Lite: seeds, loss, augmentation, ensemble (11–12 Dec 2026)

Results and decisions from three notebooks in `notebooks/smokeviz/`:

| Notebook | What it tests |
|---|---|
| `segformerb0_4combinations.ipynb` | loss (Dice+Focal vs CE+Dice) × smoke-free tiles per epoch (5% vs 10%), seed 42 |
| `smokeviz_lite_b0_seeds_none10.ipynb` | the two 10% configurations repeated with seeds 42, 123, 7 |
| `smokeviz_lite_b0_photo_none10.ipynb` | Dice+Focal 10% + photometric jitter (3 seeds); seed ensemble; smoothed epoch choice |

Executed notebooks (with all tables and figures) are in the repo; checkpoints, histories and result CSVs are on the shared Drive (`results/smokeviz_lite_b0_grid/`).

## Common setup

- **Model**: SegFormer with MiT-B0 encoder (`segmentation_models_pytorch`, ImageNet weights), 4 classes (none / light / medium / heavy).
- **Data**: `links-ads/smokeviz-lite` (train 2018–2021: 104,026 smoke tiles; val 2023: 14,665; test 2022: 15,809) plus the smoke-free tiles of the Zenodo sample split by year (415 / 77 / 88).
- **Training**: 20 epochs × 30,000 tiles, AdamW lr 2e-4, cosine schedule, batch 32, random flips; smoke-free tiles oversampled to 10% of each epoch (5% or 10% in the grid).
- **Epoch selection** (on val 2023 only): `mean cumulative IoU − 3 × smoke-pixel FPR on the 77 smoke-free val tiles` (λ = 3). λ = 0 means IoU only.
- **Evaluation**:
  - *SmokeViz test 2022*: cumulative IoU ≥light / ≥medium / heavy on smoke tiles; on the 88 smoke-free tiles, share of pixels predicted as smoke (pixel FPR) and share of tiles with more than 1% smoke pixels.
  - *MTG-val* (Meteosat-12, event split, 94 `no_smoke` + 48 `smoke` tiles; MTG-test not used in these notebooks): tile FPR = `no_smoke` tiles with >1% smoke pixels; tile recall = `smoke` tiles with >1% smoke pixels. Reference: the mentor model's softlabels (tile FPR 8.5%, recall 79.2%; another model's predictions, not ground truth).
- **Scale of the differences**: 1 tile ≈ 1.1 points of FPR on SmokeViz (88 tiles) and on MTG-val (94 tiles), ≈ 2.1 points of recall on MTG-val (48 tiles).

## 1. Loss: no difference beyond seed noise

Mean ± std over 3 seeds, 10% smoke-free tiles, λ = 3:

| | Dice+Focal | CE+Dice |
|---|---|---|
| SV IoU ≥light / ≥medium / heavy | 0.566 / 0.451 / 0.356 | 0.567 / 0.443 / 0.342 |
| SV pixel FPR | 0.9% ± 0.4 | 2.6% ± 1.1 |
| SV smoke-free tiles >1% | 13.3% ± 3.7 | 10.2% ± 3.0 |
| MTG tile FPR | 9.9% ± 2.2 | 8.5% ± 2.1 |
| MTG tile recall | 89.6% ± 5.5 | 86.1% ± 1.2 |

The IoU differences are small (at most 0.014) and comparable to the seed-to-seed variation. Comparing the two losses seed by seed (same seed = same initialisation and tile order), only a few differences have the same sign in all 3 seeds:
- Dice+Focal: IoU ≥medium higher by about 0.01, and fewer false smoke pixels on SmokeViz (−1.1 to −2.6 points);
- CE+Dice: equal or fewer false-alarm tiles, on SmokeViz (0–6 tiles) and on MTG (1–2 tiles).

**We keep Dice+Focal, but the two losses are equivalent within seed noise.**

## 2. The seed matters as much as the loss

With the same configuration, changing only the seed moves MTG tile FPR by about 4 tiles (Dice+Focal 7.4–11.7%, CE+Dice 6.4–10.6%). Seed 42, used in the architecture comparison and in the grid, gave the lowest MTG FPR for both losses.

This affects the grid (`segformerb0_4combinations.ipynb`, seed 42 only), where 10% smoke-free tiles looked better than 5%:

| Seed 42, λ = 3 | DF 5% | DF 10% | CE+Dice 5% | CE+Dice 10% |
|---|---|---|---|---|
| SV IoU ≥light / ≥medium / heavy | 0.575 / 0.453 / 0.360 | 0.568 / 0.459 / 0.367 | 0.569 / 0.448 / 0.365 | 0.565 / 0.452 / 0.348 |
| SV pixel FPR | 3.0% | 1.1% | 0.6% | 2.2% |
| MTG tile FPR | 10.6% | 7.4% | 13.8% | 6.4% |
| MTG tile recall | 85.4% | 93.8% | 91.7% | 85.4% |

On MTG, 10% had 3 (DF) and 7 (CE+Dice) fewer false-alarm tiles than 5%, but with seed 42, which turned out to be the best seed for the 10% runs; on SmokeViz the pixel FPR goes in opposite directions for the two losses. **"10% better than 5%" is plausible but not confirmed**; confirming it would need 5% with three seeds too.

## 3. Epoch selection with λ = 3 reduces false alarms

Dice+Focal 10%, same runs, epoch chosen with λ = 3 vs λ = 0 (IoU only):

| Seed | Epoch (λ=3 / λ=0) | SV IoU ≥light | SV pixel FPR | MTG tile FPR |
|---|---|---|---|---|
| 42 | 11 / 15 | 0.568 / 0.577 | 1.1% / 2.5% | 7.4% / 13.8% |
| 123 | 11 / 16 | 0.578 / 0.583 | 0.5% / 1.7% | 11.7% / 13.8% |
| 7 | 15 / 17 | 0.551 / 0.590 | 1.2% / 3.7% | 10.6% / 12.8% |

In the seeds notebook the chosen epoch changes in 4 of 6 runs (the 3 above and CE+Dice seed 7). In all 4, λ = 3 gives a lower SmokeViz pixel FPR and a lower or equal MTG tile FPR (equal for CE+Dice seed 7), at a cost of 0.005–0.04 IoU ≥light. Caveat: the val FPR is measured on only 77 tiles, so its minimum is partly noise: at the chosen epoch it is 0.3–0.6% in all 6 runs of the seeds notebook, while their test pixel FPR ranges from 0.5% to 3.8%.

## 4. Photometric jitter: not useful

Training-only jitter: contrast and brightness ×[0.9, 1.1], gain per band ×[0.95, 1.05], gamma [0.9, 1.1]. Same seeds, same tile order and flips as the runs without jitter (paired comparison). Decision rule fixed before the runs: useful only if MTG tile FPR goes down (or recall up) in all 3 seeds or by ≥3 tiles on average, without losing more than 0.01 IoU ≥light.

| Mean over 3 seeds | without jitter | with jitter |
|---|---|---|
| SV IoU ≥light / ≥medium / heavy | 0.566 / 0.451 / 0.356 | 0.565 / 0.439 / 0.361 |
| SV pixel FPR | 0.9% | 2.8% |
| MTG tile FPR | 9.9% | 16.0% |
| MTG tile recall | 89.6% | 90.3% |

No gain in IoU (IoU ≥medium is 0.002–0.018 lower in all 3 seeds) or recall. MTG tile FPR and SmokeViz pixel FPR increase in all 3 seeds (MTG: +12, +4, +1 tiles, so most of the increase comes from seed 42). **Verdict: not useful.** An earlier comparison of U-Net jitter models on the 8 EU scenes used the old RGB conversion, with which all models marked most of each scene as smoke, so it could not rank the models. This is the first measurement of the jitter on labelled MTG tiles rendered with the mentor's recipe.

## 5. Smoothed epoch choice: no gain

Averaging the selection score over three neighbouring epochs changed the chosen epoch in 4 of 6 runs, with effects of mixed sign and no consistent gain (Dice+Focal: MTG tile FPR 9.9% → 11.0%, IoU ≥light 0.566 → 0.565; with jitter: MTG tile FPR 16.0% → 13.5%, IoU ≥light 0.565 → 0.559). **We keep the single-epoch choice.**

## 6. Seed ensemble: best result so far

The three selected checkpoints of a configuration are run on each tile; their class probabilities are averaged and the most likely class is taken. No extra training; 3 forward passes instead of 1.

| Dice+Focal 10%, no jitter | mean of the 3 single models | ensemble of the 3 |
|---|---|---|
| SV IoU ≥light / ≥medium / heavy | 0.566 / 0.451 / 0.356 | 0.572 / 0.461 / 0.371 |
| SV pixel FPR | 0.9% | 0.3% |
| SV smoke-free tiles >1% | 13.3% | 8.0% |
| MTG tile FPR | 9.9% | 7.4% |
| MTG tile recall | 89.6% | 87.5% |

Compared with the single seeds, the ensemble is better than all three on SmokeViz IoU ≥medium and heavy and on both SmokeViz false-alarm metrics; on IoU ≥light the best single seed is higher (0.578). On MTG it equals the best single seed in tile FPR (7.4%) but has lower recall than that seed (87.5% vs 93.8%). The ensemble also lowers false alarms for the jitter runs (MTG tile FPR 16.0% → 9.6%). Many false alarms appear in one seed but not in the others (see the MTG qualitative figure), so averaging removes them. Caveats: one ensemble per configuration (no standard deviation); on MTG the gain is about 2 tiles; the comparison with a single model (e.g. the mentor's) is not like-for-like, since the ensemble uses three models.

On MTG-val the ensemble (tile FPR 7.4%, recall 87.5%) is **comparable** to the mentor model's softlabels (8.5%, 79.2%).

## Decisions

- **Reference model on SmokeViz**: SegFormer-B0, 0.7·Dice + 0.3·Focal, 10% smoke-free tiles, no jitter, epoch chosen with λ = 3, **ensemble of seeds 42, 123, 7**. Checkpoints: `results/smokeviz_lite_b0_grid/b0_df_none10{,_s123,_s7}.pt`.
- Dropped: photometric jitter, smoothed epoch choice. Not repeated: rotations (no gain with the U-Net).
- Any future variant is judged on 3 seeds, compared seed by seed with the reference.

## Next steps

1. **8 EU scenes** (`notebooks/mtg_eu/eu_scenes_b0_ensemble.ipynb`): qualitative zero-shot comparison of the ensemble, its 3 single seeds and the jitter ensemble, with the SWIR-NIR panel as a visual check. No ground truth.
2. **Fine-tuning with MTG `no_smoke` tiles** (proposed, not decided yet): start from the 3 reference checkpoints, a few epochs at lower lr, MTG tiles as a small share of each epoch mixed with SmokeViz, plus a control run without MTG tiles; then re-evaluate the ensemble on MTG-val. This is domain adaptation with European negatives only (there are no European smoke masks), not few-shot learning.
3. Open points: 5% vs 10% smoke-free tiles not confirmed on 3 seeds; Lovász loss not tried on B0; MTG-test to be used only for the final results.

## Note on comparability

The MTG numbers in this document are on **MTG-val (event split, 142 labelled tiles)**. MTG numbers computed on other tile sets are not directly comparable with these. For example, the mentor's softlabels have tile FPR 8.5% and recall 79.2% on MTG-val, but 15.2% and 62.6% on all 450 labelled tiles (`notebooks/mtg_eu/mtg_mentor_benchmark.ipynb`). SmokeViz numbers are on the same test 2022 set (15,809 smoke + 88 smoke-free tiles) used in the other smokeviz-lite notebooks.
