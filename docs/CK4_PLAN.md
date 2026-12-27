# Post-CK3 Plan: Upgrades and Work Split (Leo · Amin · Filippo)

> Starting point: the CK3 deck (`checkpoints/checkpoint_3/…Checkpoint #3….pdf`, slide 17 "From Limits to Next Steps") and `docs/CK3_b0_results.md`.
> Goal: three **independent** workstreams running in parallel, one specific problem per person, merged once at the end.

---

## 1. Where we are (CK3 recap)

**Reference model**: SegFormer-B0 (3.7M params), 0.7·Dice + 0.3·Focal, 10% Zenodo smoke-free tiles, epoch chosen with λ = 3, **3-seed ensemble (42, 123, 7)**.
Checkpoints: `results/smokeviz_lite_b0_grid/b0_df_none10{,_s123,_s7}.pt` (shared Drive).

| Metric | CK3 ensemble | Target / reference |
|---|---|---|
| SmokeViz test 2022: IoU ≥light / ≥medium / heavy | 0.572 / 0.461 / 0.371 | ≥ 0.60 (**not met**) / ≥ 0.42 / ≥ 0.18 |
| SmokeViz smoke pixels on smoke-free tiles (88 tiles) | 0.33% | ≤ 1% |
| SmokeViz false-alarm tiles (/88) | 7 | – |
| MTG-val false alarms (/94 no_smoke) | 7 | mentor model: 8 |
| MTG-val smoke tiles found (/48) | 42 | mentor model: 38 |
| Light F1 / F1 | 0.519 / 0.728 | – |

**What CK3 demonstrated**: a US-trained model (GOES/SmokeViz) transfers zero-shot to Meteosat-12 **at tile level**, on par with the mentor's model. Fine-tuning with European negatives only teaches a shortcut ("European look = no smoke").

---

## 2. Limits (not demonstrated yet) → Next steps

| # | Limit | → Next step | Owner |
|---|---|---|---|
| L1 | **No pixel-level check in Europe**: MTG labels are per tile; masks are still wider than the plumes (Patras, Ourense: open "halo" of light/medium smoke) | **Tighter masks** + a small pixel-level European set to measure them | Filippo |
| L2 | **Small European validation set**: 94 + 48 tiles, 1 tile ≈ 1% FPR; MTG-test locked | **Unbiased final evaluation**: unlock MTG-test (90 no_smoke + 59 smoke) **once**, at the end | Filippo (gatekeeper) |
| L3 | **Light & heavy smoke still hard**: IoU ≥light 0.572 < 0.60 target; heavy IoU 0.371 | **Other architectures: foundation-model encoders** with fine-tuning / adaptation / transfer learning | Leo |
| L4 | **False alarms vs smoke found**: on MTG-val, every false alarm removed by thresholding costs about one smoke tile | **Hard negative mining** + calibration / thresholds | Amin |

Additional known limits to keep in mind:
- Only **88 smoke-free tiles** in the SmokeViz test (580 Zenodo None tiles in total) → FPR estimates are noisy.
- **Seed noise is as large as many effects** (MTG FPR moves ~4 tiles between seeds) → every variant must be run on 3 seeds.
- "5% vs 10% smoke-free tiles" is plausible but **not confirmed** on 3 seeds.
- The mentor's softlabels are **another model's predictions**, not ground truth.

---

## 3. Background: what is a foundation model?

A foundation model is a large network **pre-trained once on a huge, mostly unlabelled dataset** (self-supervised: masked image modelling such as MAE, or self-distillation such as DINO), then **adapted** to many downstream tasks with little labelled data. The pre-trained part is usually a ViT encoder; for segmentation we add a light decoder and fine-tune.

Why it matters for us: B0 starts from ImageNet weights (object photos) and learns smoke only from US GOES tiles. An encoder pre-trained on millions of diverse (satellite) images should generalise better to a **new domain** (Meteosat-12), which is exactly our research question.

| Model | Pre-training | Relevance | Caveat |
|---|---|---|---|
| **DINOv2 / DINOv3** (Meta) | Huge RGB corpora; DINOv3 also has a satellite-imagery variant | Works directly on our RGB tiles; easiest to try | RGB only |
| **Prithvi-EO-2.0** (IBM/NASA) | Landsat + Sentinel-2 (HLS), 6 bands, 30 m | Already fine-tuned for burn scars/floods; supported by **TerraTorch** | Different sensor & resolution (we are at ~1–2 km, geostationary) |
| **DOFA** | Multi-sensor, wavelength-conditioned | Accepts **any set of bands** → GOES ABI vs MTG FCI band mismatch | Needs multispectral inputs to shine |
| **SatVision-TOA** (NASA) | MODIS top-of-atmosphere, ~1 km | Closest to our setting (atmosphere, clouds, km resolution) | Heavy model |
| **SAM / SAM 2** (Meta) | Promptable generic segmentation | Mask **refinement** and **annotation assistant**, not a replacement | Weak on diffuse, semi-transparent smoke |

Three ways to use them:
- **A. Backbone swap**: FM encoder + segmentation decoder trained on SmokeViz (Leo).
- **B. Multispectral FM**: Prithvi/DOFA on NIR/SWIR bands (stretch goal, see §6).
- **C. SAM**: refine our masks / help annotate European tiles (Filippo).

---

## 4. Work split

### 4.1 Leo: Foundation-model encoders (Experiment A)
**Problem attacked**: L3 (IoU ≥light < 0.60, light & heavy smoke).
**Why Leo**: he owns the SmokeViz Lite training pipeline and the B0 reference; only the encoder changes.

Tasks:
1. **Linear probe** (frozen encoder + light decoder): DINOv2 ViT-S/14 and ViT-B/14 (and DINOv3 if available). Resize tiles 256 → 224 or 252 (patch 14). 3 seeds.
2. **Fine-tuning** of the best encoder: full fine-tuning or **LoRA**, lower lr for the encoder than for the decoder (e.g. 1e-5 vs 2e-4). 3 seeds.
3. Optional: Prithvi-EO-2.0 / DOFA through **TerraTorch** using the RGB bands only.
4. Report params and inference time next to the metrics (B0 beat B2 at 6.6× fewer params: size must be justified).

Deliverable: `notebooks/smokeviz/fm_*.ipynb` + `docs/CK4_fm_results.md` with the CK3 table format (SV IoU per class, SV px FPR, SV false-alarm tiles, MTG-val FPR & recall), seed-by-seed vs the B0 ensemble, plus an ensemble of the 3 FM seeds.

### 4.2 Amin: Hard negatives & false alarms (persona Marco)
**Problem attacked**: L4 (false alarms vs smoke found).
**Why Amin**: he already worked on losses and class balance (Dice+Focal, ordinal, class weighting).

Tasks:
1. **Hard negative mining**: run the CK3 ensemble on all smoke-free (and cloudy) tiles, rank by predicted smoke fraction / max probability, **audit the top-k visually** (some may contain unlabelled smoke → remove or relabel), then oversample the confirmed hard negatives in training.
2. **Enlarge the smoke-free pool** beyond the 580 Zenodo None tiles (e.g. cloudy GOES tiles from NOAA S3 on days/areas without HMS smoke polygons). Keep new test None tiles separate so the test grows too.
3. **Calibration & thresholds**: temperature scaling on val 2023, per-class thresholds instead of argmax, minimum-area rule for the tile decision. Report a **FPR-vs-recall curve**, not a single point.
4. If time allows: confirm 5% vs 10% smoke-free share on 3 seeds (open point from CK3).

Deliverable: `notebooks/smokeviz/hardneg_*.ipynb` + `docs/CK4_hardneg_results.md`; a shared CSV list of audited hard negatives (`splits/hard_negatives.csv`) that the others can reuse.

### 4.3 Filippo: Tighter masks + European pixel-level ground truth (Experiment C)
**Problems attacked**: L1 (wide masks, no pixel check in Europe) and L2 (final evaluation).
**Why Filippo**: owns the MTG pipeline (eumdac + Satpy, mentor RGB recipe, SWIR-NIR panels) and the post-processing notebook.

Tasks:
1. **European pixel-level set (do this first)**: hand-annotate ~20–40 MTG tiles from **MTG-val events only** (never MTG-test), with SAM-assisted drawing and SWIR-NIR / IR 3.8 µm as physical checks. At least a binary smoke mask; light/medium/heavy if feasible. Include cloud-only tiles as negatives.
2. **Mask refinement**, evaluated on that set and on SmokeViz test:
   - SAM / SAM 2 prompted with boxes/points from the ensemble's medium/heavy core;
   - physical constraints from MTG bands (cloud mask, IR 3.8 µm, active-fire hotspots);
   - probability thresholds / CRF-style smoothing on the light class.
3. **MTG-test gatekeeper**: prepares the final evaluation script and runs it **once** on the integrated model.

Deliverable: `splits/mtg_pixel_labels/` (masks + README on how they were drawn), `notebooks/mtg_eu/mtg_tight_masks_eval.ipynb`, `docs/CK4_tightmasks_results.md`.

### 4.4 Summary

| Person | Workstream | Limit | Changes… | Main metric |
|---|---|---|---|---|
| Leo | Foundation-model encoders | L3 | the **model** | SV IoU ≥light / heavy, MTG FPR & recall |
| Amin | Hard negatives & calibration | L4 | the **data & thresholds** | FPR-vs-recall curve (SV + MTG) |
| Filippo | Tighter masks + EU pixel GT | L1, L2 | the **output & the EU evaluation** | IoU on EU pixel set, % smoke px outside plume |

---

## 5. Who starts first and in what order

All three can start **immediately and in parallel**; there is only one soft dependency.

1. **Filippo: European pixel-level set first** (week 1). It is the only thing others depend on: without it, "tighter masks" cannot be measured, and FM / hard-negative models can only be judged at tile level in Europe. Share it as soon as a first batch (~15 tiles) is ready.
2. **Leo: linear probe first** (week 1). Cheap, no dependency, tells us quickly whether FMs are worth the compute.
3. **Amin: mining with the existing CK3 ensemble** (week 1). No dependency; the audited list is useful to Leo too.

Suggested phases:

| Phase | Leo | Amin | Filippo |
|---|---|---|---|
| **1. Setup & cheap baselines** | Linear probe DINOv2 S/B (3 seeds) | Rank + audit hard negatives; calibration of CK3 ensemble | First ~15–20 EU pixel masks; share them |
| **2. Main experiments** | Fine-tune / LoRA best encoder (3 seeds); optional Prithvi/DOFA | Retrain B0 with hard negatives (3 seeds); enlarge None pool | SAM + physical refinement; evaluate on EU pixel set + SV |
| **3. Integration** | Best encoder | Hard-negative sampling + thresholds | Best post-processing |
| **4. Final** | – | – | **MTG-test unlocked once** on the integrated model; results for the final report |

Sync: short call once a week (each person: 1 table + 1 figure). Mentor call: bring the EU pixel-set idea and the FM linear-probe results.

---

## 6. Compute

- Filippo's Colab compute units **reset next month with a large budget** → enough for full FM fine-tuning and 3 seeds.
- Suggested use: Leo's FM fine-tuning (heaviest job) can run on Filippo's Colab if his own quota is short; Amin's B0 retraining is light (L4, ~1 min/epoch with the current pipeline).
- Always copy data from Drive to the local session disk before training (never train from the Drive mount).
- With spare compute, **Experiment B (multispectral FM)** becomes a realistic **stretch goal**: Prithvi/DOFA on NIR/SWIR bands. Blocker: SmokeViz tiles are RGB, so we need raw GOES ABI bands for the same tiles → **ask the mentor first** whether he has them. MTG FCI has matching bands (0.86, 1.6, 2.2 µm), and SWIR-NIR already separates clouds from fire/smoke in our panels.

---

## 7. Common rules (to work in parallel without conflicts)

1. **One branch per person**: `leo/foundation-models`, `amin/hard-negatives`, `filippo/tight-masks`. Merge into `main` only executed, documented notebooks (style of `CK3_b0_results.md`).
2. **Same splits, same `eval` function, same reference**: SmokeViz Lite train 2018–21 / val 2023 / test 2022 + Zenodo None split; MTG-val event split (94 + 48). Epoch selection with λ = 3 on val only.
3. **3 seeds (42, 123, 7)** for every variant, compared seed by seed with the B0 reference; a variant "wins" only if the gain is consistent across seeds or larger than seed noise (~4 MTG tiles).
4. **Decision rule written before the runs** (as done for photometric jitter in CK3).
5. **MTG-test stays locked** until the final evaluation; the EU pixel set is built from MTG-val events only.
6. Results CSVs and checkpoints on the shared Drive under `results/ck4/<workstream>/`.

---

## 8. Risks and open questions

- **FM cost vs gain**: a ViT-B is ~20–25× larger than B0; 3 seeds + ensemble multiply the cost. Mitigation: full fine-tuning only for the best linear-probe candidate; report accuracy-vs-size.
- **SAM on smoke**: SAM likes sharp object boundaries; thin/diffuse smoke may be missed. Mitigation: use it only to *trim* the ensemble mask (intersection), evaluate on the EU pixel set.
- **Annotation subjectivity**: EU pixel masks are drawn by us → document the protocol, have a second person check a subset.
- **Hard negatives may contain real smoke**: audit before oversampling, otherwise we teach the model to miss light smoke (same shortcut risk as CK3).
- **Integration may not be additive**: test the combinations explicitly (FM + hard negatives, FM + refinement) before touching MTG-test.
- Questions for the mentor: raw GOES multispectral bands for SmokeViz tiles? More European events with smoke? Is a small hand-labelled EU pixel set acceptable as evaluation?

---

## 9. Final deliverable (what the final presentation should show)

1. CK3 → final table on SmokeViz test 2022, MTG-val **and MTG-test (once)**.
2. **First pixel-level European evaluation** (IoU on the EU pixel set).
3. Foundation model vs B0: accuracy, size, inference time.
4. FPR-vs-recall curve showing the operating point chosen for Marco (civil protection) and density quality for Elena (ARPA analyst).
