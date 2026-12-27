# Frozen DINOv3 (satellite pre-training) vs SegFormer-B0 (27 Dec 2026)

Notebook: `notebooks/smokeviz/smokeviz_lite_dinov3_frozen.ipynb` (executed, with all tables and figures). Heads, histories and result CSVs are on the shared Drive (`results/dinov3_frozen/`).

**Question.** Does a large encoder pre-trained on satellite imagery, kept **frozen**, transfer from GOES to Meteosat-12 better than the CK3 reference (ensemble of 3 SegFormer-B0 trained end to end)?

## Setup

- **Encoder**: DINOv3 ViT-L/16 `facebook/dinov3-vitl16-pretrain-sat493m` (303M parameters), **frozen** (no fine-tuning). Input 256×256, i.e. a 16×16 token grid.
- **Heads** (the only trained parameters, both trained in the same run on the same encoder pass):
  - `linear`: BatchNorm + 1×1 conv on the last layer, logits upsampled ×16 (~6k parameters);
  - `fuse`: 4 encoder layers (6, 12, 18, 24) + a small conv stem on the RGB tile at ½ and ¼ resolution for fine detail (~2.2M parameters).
- **Everything else as the B0 recipe** (`docs/CK3_b0_results.md`): SmokeViz Lite + Zenodo smoke-free tiles, 0.7·Dice + 0.3·Focal, 10% smoke-free tiles per epoch, 20 epochs × 30,000 tiles, flips, epoch chosen on val 2023 with λ = 3. Learning rate 1e-3 (heads start from scratch). **Seed 42 only** (go / no-go probe).
- **Evaluation**: SmokeViz test 2022 and MTG-val (event split, 94 `no_smoke` + 48 `smoke` tiles), tile metrics with the 1% rule as in CK3; on MTG-val also AUPRC (area under the precision-recall curve, tile score = 99th percentile of P(smoke)) with an event-level bootstrap of the difference vs B0, and an exact McNemar test vs B0.
- **Sanity check passed**: the B0 ensemble recomputed in the notebook gives the CK3 numbers (SV 0.572 / 0.461 / 0.371, 8.0% smoke-free tiles >1%; MTG-val 7/94 false alarms, 42/48 smoke tiles found).

**Decision rule (fixed before the run)**: *beats B0* if the AUPRC difference has its 95% interval above 0, or significantly fewer MTG false alarms without significantly losing smoke tiles; *worth continuing* if the `fuse` head is within 0.03 IoU ≥light of B0 on SmokeViz and the AUPRC interval includes 0; *stop* otherwise.

## Results

| | DINOv3 linear | DINOv3 fuse | B0 single seeds (CK3, range) | B0 ensemble (CK3) |
|---|---|---|---|---|
| SV IoU ≥light / ≥medium / heavy | 0.438 / 0.384 / 0.295 | 0.556 / 0.446 / 0.362 | ≥light 0.551–0.578 | 0.572 / 0.461 / 0.371 |
| SV pixel FPR | 2.9% | 1.5% | 0.5–1.2% | 0.3% |
| SV smoke-free tiles >1% | 25.0% | 13.6% | 13.3% (mean) | 8.0% |
| MTG false alarms (`no_smoke` >1%) | 50/94 | 44/94 | 7–11/94 | 7/94 |
| MTG smoke tiles found (>1%) | 48/48 | 46/48 | – | 42/48 |
| MTG AUPRC | 0.748 | 0.769 | – | 0.917 |

Single-seed B0 ranges are the three Dice+Focal 10% runs (seeds 42, 123, 7, λ = 3) from `docs/CK3_b0_results.md`.

vs the B0 ensemble on MTG-val:

| | AUPRC difference [95% event bootstrap] | False alarms: B0 ones removed / new / p | Smoke tiles: B0 misses found / new misses / p |
|---|---|---|---|
| DINOv3 linear | −0.169 [−0.397, +0.053] | 0 / 43 / p < 0.001 | 6 / 0 / p = 0.031 |
| DINOv3 fuse | −0.148 [−0.355, −0.015] | 3 / 40 / p < 0.001 | 5 / 1 / p = 0.219 |

McNemar p-values are indicative: tiles of the same event are not independent.

## Reading

- **SmokeViz (GOES): the `fuse` head is on par with a single B0.** IoU ≥light 0.556 is inside the range of the three single B0 seeds, and its smoke-free-tile false alarms (13.6%) match their mean (13.3%). It is slightly below the ensemble (−0.016 IoU ≥light).
- **MTG-val (Meteosat-12): much worse.** 44/94 false alarms vs 7–11/94 for every single B0 seed and 7/94 for the ensemble. The AUPRC is also lower, with the bootstrap interval entirely below 0, so the model ranks tiles worse: raising the threshold would not fix it.
- The `linear` head finds all 48 smoke tiles only because it predicts smoke almost everywhere (50/94 false alarms).
- In the qualitative MTG figure the `fuse` head draws large low-density blobs over coasts and sea, where B0 predicts little or nothing; on the clearest plumes it is more confident than B0.
- Possible reasons (not tested): as far as we know, SAT-493M is very high-resolution imagery (~0.6 m), not geostationary data at 1–2 km; frozen features may encode mostly surface appearance, so heads trained on US scenes do not transfer to European backgrounds. B0 adapts its whole encoder to the task.

## Decision

**Verdict from the rule: STOP for both heads.** A frozen 300M-parameter satellite encoder with light heads matches a single B0 on SmokeViz but transfers worse to Meteosat-12 than a 3.7M-parameter B0 trained end to end.

Scope of the result: it applies to the **frozen** encoder only. Fine-tuning DINOv3 (full, last blocks, or LoRA) was not tried; it would be a separate experiment, much more expensive than B0, with no guarantee of helping on MTG since it would still be trained on GOES only. Not run either, by the decision rule: the web-image variant (`lvd1689m`), input 512, 3 seeds.
