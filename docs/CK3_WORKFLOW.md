# Checkpoint #3 — Workflow, Work Division & Team Coordination

**Project:** Wildfire Smoke Segmentation from Space (GOES ABI → Meteosat-12 MTG-FCI)  
**Team 15:** Filippo Manca, Leonardo Recchia, Mohammadamin Rahmati  
**Dataset:** [`links-ads/smokeviz-sample`](https://huggingface.co/datasets/links-ads/smokeviz-sample) (30 GB train+val + 35 GB full 2022 test) & EUMETSAT MTG-FCI L1c

---

## 1. Overview & Targets (CK2 → CK3 + Next Thursday Mentor Call)

### Next Thursday Mentor Check-In Priorities
Based on our mentor's feedback for next Thursday's meeting, our immediate priorities are:
1. **More in-depth results on SmokeViz so far** — scale up onto the new 65 GB Hugging Face sample, compute the missing CK1 metrics (`Macro-F1`, `Light F1`, real `Cloud FPR`), and improve rare-class performance.
2. **First zero-shot inference on European MTG-FCI scenes** — test if/how the current US-trained model scales to Europe before full labeling.

### Checkpoint #3 KPI Targets (from CK2 Slide 12)

| CK1 Metric | Persona (CK1) | CK2 Value (187 tiles, 1 seed) | CK3 Target | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`IoU ≥ light`** (smoke vs. no smoke) | Elena · Marco | `0.612` | **`≥ 0.60`** (mean ± std over 3 seeds) | Also compare 1:1 vs. SmokeViz paper (`0.587–0.591`) on full 2022 test set |
| **`IoU ≥ medium`** | Elena | `0.375` | **`≥ 0.42`** (+0.05) | Paper baseline: `0.385–0.397` |
| **`IoU heavy`** | Elena | `0.128` | **`≥ 0.18`** (+0.05) | Heavy is only ~1.7% of training pixels; paper baseline: `0.260–0.277` |
| **`Smoke on smoke-free / Cloud FPR`** | Marco | `0.22% px` (proxy on 37 tiles) | **`≤ 1% px`** (real Cloud FPR) | Must be measured on scenes with **dense clouds and zero smoke** |
| **`Macro-F1` & `Light F1`** | Elena · Marco | *Not yet computed* | Compute & report (`mean ± std`) | Promised at CK1; add directly to shared eval |
| **EU Zero-Shot Transfer (MTG-FCI)** | Marco · Elena | `0 / 30–50` scenes labeled | **30–50 labeled EU scenes** (+ cloud-only EU scenes) | CK1 stretch target: Macro-F1 `≥ 0.65`, Cloud FPR `< 10%` |

---

## 2. Shared Agreements & Technical Prerequisites (Before Heavy Runs)

1. **Compute Platform & Mentor Feedback (Day 1–2):**
   - Benchmark the mentor's 2 HF notebooks (`links-ads/smokeviz-sample`: 30 GB train+val + 35 GB full 2022 test) on **Lightning AI** (400 GB persistent disk; verify actual free GPU hour/credit limits) vs. **Colab Pro (L4/A100) + Google Drive cache copied to local session disk** (never train directly off Drive mount due to slow I/O).
   - **Stay on the 65 GB HF sample first** — do not ask the mentor for the 300+ GB full dataset yet. Send quick technical feedback on whether his 2 notebooks run cleanly and how long download/copy takes.

2. **One Shared Lazy Dataloader + Cloudy Smoke-Free Tiles:**
   - The CK2 notebook loaded all 1,388 tiles into RAM (~1.1 GB). With **30 GB train+val and 35 GB test**, we must switch to a **lazy disk-backed PyTorch `Dataset`** (`num_workers`, `pin_memory=True`, AMP).
   - Full SmokeViz on S3/HF contains **no smoke-free (`None`) tiles**. We must explicitly add cloudy smoke-free (`None`) tiles (e.g., from the Zenodo sample) to both training and evaluation so we can measure a real **Cloud FPR**.

3. **One Unified Evaluation & Checkpoint Contract:**
   - All experiments (Leo's and Amin's) must run on the **exact same splits and shared `eval` function**, reporting:
     - Cumulative IoU (`≥ light`, `≥ medium`, `heavy`) + exclusive IoU per class (`none`, `light`, `medium`, `heavy`)
     - Per-class F1, **`Macro-F1`**, and **`Light F1`**
     - **`Cloud FPR`** (on cloudy smoke-free tiles) + confusion matrix
   - Standardize every saved checkpoint as **`.pt` weights + JSON/config** containing the exact training `mean/std`, architecture, formulation, and tuned thresholds so Filippo can run EU MTG-FCI inference without guesswork.

4. **Git & Branch Discipline:**
   - Merge shared core utilities into `main` first (`src/` lazy dataloader, `src/metrics.py`, checkpoint loader).
   - Keep individual experiments on dedicated feature branches (`filippo/...`, `leo/...`, `amin/...`) and log every experiment in Section 5 below so we never duplicate runs or compare inconsistent setups.

---

## 3. Work Division — 3 Parallel Tracks

### Track 1 — Filippo: Cross-Sensor Transfer & European MTG-FCI

#### Before Next Thursday (Mentor Call)
- [ ] **Implement both RGB variants in `src/eumetsat/`** to solve the *Green Gap*:
  - **Variant A (Real Green):** `[vis_06, vis_05, vis_04]`
  - **Variant B (GOES-like Synthetic Green):** `[vis_06, 0.45*vis_06 + 0.10*vis_08 + 0.45*vis_04, vis_04]`
- [ ] **Align radiometric scaling `[0, 1]`, resolution (~1 km/px), and `256×256` crops** with SmokeViz (compare Satpy `true_color` / Rayleigh + gamma correction vs. percentile clipping) and compare RGB histograms/stats against the SmokeViz training set.
- [ ] **Run first qualitative EU zero-shot inference** using Leo's CK2 Multiclass `.pt` checkpoint (or first 30 GB checkpoint if ready) on **EMSR921 + 1–2 new EU fires + 2–3 cloudy no-smoke EU scenes**, comparing Variant A vs. Variant B with visual overlays and pixel confidence maps.

#### After Thursday → Checkpoint #3
- [ ] **Build the full European MTG-FCI dataset (3–5 fires + cloud-only scenes):** retrieve and save clean `256×256` crops for **30–50 smoke scenes** across 3–5 Copernicus EMS / EFFIS fires + **10–15 cloudy smoke-free EU scenes** (preserving `ir_38` and NIR false-color panels for visual verification).
- [ ] **Set up & coordinate the 3-way EU labeling sprint:** package the 30–50 scenes (+ NIR/`ir_38` reference views) in an annotation tool (CVAT / LabelMe / QGIS) and split labeling 3 ways (~15 scenes each + 3–5 shared scenes for inter-annotator consistency).
- [ ] **Final quantitative EU zero-shot evaluation:** run the winning 3-seed US model on all 30–50 labeled EU scenes comparing **Real Green vs. Synthetic Green** (and optionally per-band normalization matching), computing EU IoU / F1 / Cloud FPR and generating HCD confidence/uncertainty visualizations for Marco & Elena.

---

### Track 2 — Leonardo: SmokeViz 65 GB Scaling, Unified Metrics & Rare Classes

#### Before Next Thursday (Mentor Call)
- [ ] **Share CK2 Multiclass `.pt` checkpoint + exact training `mean/std`** with Filippo immediately so EU testing starts unblocked.
- [ ] **Refactor `smokeviz_baselines.ipynb` to a lazy disk-backed PyTorch `Dataset`** for the 65 GB HF sample (`30 GB` train+val + `35 GB` full 2022 test) with `num_workers`, `pin_memory=True`, and AMP, and compute `mean/std` on the scaled training set.
- [ ] **Integrate cloudy smoke-free (`None`) tiles** into training/validation/test so Cloud FPR is measured on real cloud distractors.
- [ ] **Unify evaluation (`src/metrics.py` or shared module)** to output `Macro-F1`, `Light F1`, per-class F1, `Cloud FPR`, confusion matrix, and cumulative/exclusive IoU on the full 35 GB 2022 test set.

#### After Thursday → Checkpoint #3
- [ ] **Boost rare classes (`Heavy` & `Light`):** tune per-class / per-channel loss weights and perform **validation threshold tuning** for both Multiclass and Ordinal (checking whether calibrated thresholds unlock Ordinal on `Heavy`).
- [ ] **US Error Analysis & Paper Benchmark:** analyze light-smoke misses and adjacent-density confusion, produce before/after qualitative comparisons, and compile the 1:1 comparison table against the SmokeViz NeurIPS 2025 paper baselines (`Heavy 0.260–0.277`, `≥Medium 0.385–0.397`, `≥Light 0.587–0.591`).
- [ ] **EU test set labeling (shared sprint):** label ~10–15 EU MTG-FCI scenes + 3–5 shared calibration scenes.

---

### Track 3 — Amin: Compute Setup, Loss/Architecture Ablations & Multi-Seed

#### Before Next Thursday (Mentor Call)
- [x] **Benchmark the mentor's 2 HF notebooks (`links-ads/smokeviz-sample`)** on **Lightning AI** vs. **Colab Pro + Drive cache** (I/O speed, time per epoch, and remaining free GPU hours/credits), share the fast setup script with the team, and report feedback to the mentor.
- [x] **Port the warm-up loss (`0.7·Dice + 0.3·Focal`) onto scaled SmokeViz** using Leo's shared lazy dataloader and `eval` module, testing whether it lifts `Heavy` and `Light` over `CE + Dice`, and share first deeper results for Thursday's call.

#### After Thursday → Checkpoint #3
- [x] **Architecture comparison on scaled SmokeViz (30 GB + 35 GB test):** compare **`U-Net + ResNet34`** vs. **`SegFormer` (`MiT-B0` / `MiT-B2`)** (and optionally **`EfficientNet + DeepLabV3+ / PSPNet`** for a direct benchmark against the SmokeViz paper) on the exact same dataloader and `eval`.
- [ ] **Final 3-seed validation (`42, 123, 2026`):** once the team freezes the winning setup (architecture + formulation + loss + Leo's tuned weights/thresholds), run all 3 seeds (splitting across Amin's and Filippo's Colab Pro if helpful for speed) and export final `.pt` weights + `mean ± std` KPI table for Filippo.
- [ ] **EU test set labeling (shared sprint):** label ~10–15 EU MTG-FCI scenes + 3–5 shared calibration scenes.

---

## 4. Coordination Protocol & Sync Points

- **Sync 0 — Today (Unblock Everything & Lock the Base):**
  - **Leo → Filippo:** send the CK2 Multiclass `.pt` checkpoint + training `mean/std`.
  - **Amin → Team & Mentor:** share Lightning AI vs. Colab Pro benchmark + feedback on the 2 HF notebooks.
  - **Leo ↔ Amin:** merge the shared lazy PyTorch `Dataset`, cloudy `None` tile integration, and unified `eval` module before starting full 30 GB ablations.

- **Sync 1 — Next Wednesday (Prep for Thursday's Mentor Call):**
  - Combine first deeper SmokeViz results (Leo + Amin) and first qualitative EU zero-shot overlays comparing Real Green (`vis_05`) vs. Synthetic Green (Filippo).

- **Sync 2 — Mid-Sprint (Model Freeze & 3-Way EU Labeling Sprint):**
  - **Model Freeze (Leo + Amin):** compare all ablations (`Multiclass` vs. `Ordinal`, class weights/thresholds, `Dice+Focal`, `U-Net` vs. `SegFormer`/`DeepLabV3+`), lock **one winning configuration**, and launch the 3-seed runs (`42, 123, 2026`).
  - **EU Labeling Sprint (Filippo + Leo + Amin):** label the 30–50 MTG-FCI scenes prepared by Filippo (~15 each + 3–5 shared scenes).

- **Sync 3 — Final Handoff (Pre-CK3):**
  - **Amin / Leo → Filippo:** deliver final 3-seed `.pt` weights + thresholds for quantitative EU zero-shot evaluation.
  - **All 3:** consolidate final KPI tables, error analysis, and CK3 presentation slides.

---

## 5. Shared Experiment Log

Log every significant run here so results remain comparable across branches and team members.

| Run ID | Owner / Branch | Dataset | Arch + Formulation | Loss | Seeds | IoU ≥ Light | IoU ≥ Med | IoU Heavy | Macro-F1 | Light F1 | Cloud FPR | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ck2-mc-baseline` | Leo (`main`) | Zenodo + S3 2022 (`1000/201/187`) | `U-Net + ResNet34` (Multiclass) | Class-weighted `CE + Dice` | `42` | `0.612` | `0.375` | `0.128` | *TBD* | *TBD* | `0.22%` *(37 None tiles)* | CK2 baseline reference |
| `hf-bin-dicefocal` | Amin (`amin/smokeviz-hf-baseline`) | `smokeviz-sample` (`11,000/2,200/15,809`, no `None`) | `U-Net + ResNet34` (Binary) | `0.7·Dice + 0.3·Focal` | `42` | `0.552` | `–` | `–` | `–` *(bin F1 `0.711`)* | `–` | *N/A (0 None tiles)* | T4 GPU (~218s/ep), best ep 3 (val IoU `0.591`); folder IoU L/M/H: `0.361 / 0.603 / 0.756` |
| `hf-mc-cedice` | Amin (`amin/smokeviz-hf-baseline`) | `smokeviz-sample` + Zenodo `None` (`11,415/2,277/15,897`) | `U-Net + ResNet34` (Multiclass) | Class-weighted `0.5·CE + 0.5·Dice` | `42` | `0.543` | `0.427` | `0.287` | `0.540` | `0.452` | `4.91% px` *(`12.50%` tiles >1%, 88 None)* | L4 GPU (~58s/ep), best ep 11; scaled baseline (`Heavy` `0.128 → 0.287`) |
| `hf-mc-dicefocal` | Amin (`amin/smokeviz-hf-baseline`) | `smokeviz-sample` + Zenodo `None` (`11,415/2,277/15,897`) | `U-Net + ResNet34` (Multiclass) | Class-weighted `0.7·Dice + 0.3·SoftmaxFocal` | `42` | **`0.552`** | **`0.430`** | **`0.332`** | **`0.569`** | **`0.488`** | `7.26% px` *(`22.73%` tiles >1%; val `3.57%`)* | L4 GPU (~58s/ep), best ep 15; **`+4.5` pts Heavy IoU, `+3.6` pts Light F1, `+2.9` pts Macro-F1 vs CE+Dice** |
| `hf-ord-bcedice` | Amin (`amin/smokeviz-hf-baseline`) | `smokeviz-sample` + Zenodo `None` (`11,415/2,277/15,897`) | `U-Net + ResNet34` (Ordinal) | `0.5·BCE(1,2,3) + 0.5·Dice` | `42` | `0.524` | `0.422` | `0.285` | `0.524` | `0.449` | `7.47% px` *(`23.86%` tiles >1%, 88 None)* | L4 GPU (~56s/ep), best ep 6; scaled ordinal baseline |
| `hf-ord-dicefocal` | Amin (`amin/smokeviz-hf-baseline`) | `smokeviz-sample` + Zenodo `None` (`11,415/2,277/15,897`) | `U-Net + ResNet34` (Ordinal) | `0.7·Dice + 0.3·SigmoidFocal(1,2,3)` | `42` | `0.535` | **`0.431`** | `0.325` | `0.552` | `0.452` | `5.83% px` *(`18.18%` tiles >1%; val `2.31%`)* | L4 GPU (~57s/ep), best ep 14; **`+4.1` pts Heavy IoU & `-1.6` pts lower Cloud FPR vs BCE+Dice** |
| `lite-unet-r34-df-n5` | Amin (`smokeviz_lite_arch_comparison`) | `smokeviz-lite` + `5% None` (`30k×20ep` / `14,742` / `15,897`) | `U-Net + ResNet34` (`24.4M`, Multiclass) | Class-weighted `0.7·Dice + 0.3·SoftmaxFocal` | `42` | `0.552` | `0.440` | `0.349` | `0.583` | `0.491` | `3.42% px` *(`18.18%` tiles >1%; val `1.50%`)* | A100 (~1.8m/ep), best ep 19; `5% None` cuts Cloud FPR >2× vs natural `8.29%` |
| `lite-segformer-b0-df-n5` | Amin (`smokeviz_lite_arch_comparison`) | `smokeviz-lite` + `5% None` (`30k×20ep` / `14,742` / `15,897`) | **`SegFormer + MiT-B0`** (`3.7M`, Multiclass) | Class-weighted `0.7·Dice + 0.3·SoftmaxFocal` | `42` | **`0.590`** | **`0.460`** | **`0.361`** | **`0.601`** | **`0.526`** | `2.93% px` *(`17.05%` tiles >1%; val **`0.73%`**)* | A100 (~1.6m/ep), best ep 14; **breaks CNN `0.556` `≥light` ceiling (`+3.9` pts vs U-Net), `6.6×` fewer params!** |
| `lite-segformer-b2-df-n5` | Amin (`smokeviz_lite_arch_comparison`) | `smokeviz-lite` + `5% None` (`30k×20ep` / `14,742` / `15,897`) | **`SegFormer + MiT-B2`** (`24.7M`, Multiclass) | Class-weighted `0.7·Dice + 0.3·SoftmaxFocal` | `42` | **`0.578`** | **`0.453`** | **`0.365`** | **`0.599`** | **`0.524`** | **`1.92% px`** *(`11.36%` tiles >1%; val **`0.48%`**)* | A100 (~2.5m/ep), best ep 18; **best Heavy IoU (`0.365`) & lowest Cloud FPR (`1.92%` test, `0.48%` val)** |
| `lite-deeplabv3p-effb0-df-n5` | Amin (`smokeviz_lite_arch_comparison`) | `smokeviz-lite` + `5% None` (`30k×20ep` / `14,742` / `15,897`) | `DeepLabV3+ + EfficientNet-B0` (`4.9M`, Multiclass) | Class-weighted `0.7·Dice + 0.3·SoftmaxFocal` | `42` | `0.558` | `0.457` | `0.346` | `0.582` | `0.473` | `3.19% px` *(`19.32%` tiles >1%; val `1.72%`)* | A100 (~1.8m/ep), best ep 5; 1:1 paper arch #1 |
| `lite-pspnet-effb0-df-n5` | Amin (`smokeviz_lite_arch_comparison`) | `smokeviz-lite` + `5% None` (`30k×20ep` / `14,742` / `15,897`) | `PSPNet + EfficientNet-B0` (`4.1M`, Multiclass) | Class-weighted `0.7·Dice + 0.3·SoftmaxFocal` | `42` | `0.546` | `0.412` | `0.321` | `0.562` | `0.487` | `2.64% px` *(`17.05%` tiles >1%; val `3.45%`)* | A100 (~1.2m/ep), best ep 17; 1:1 paper arch #2 |
| | | | | | | | | | | | | |
