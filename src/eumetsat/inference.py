"""Zero-shot US-to-EU smoke segmentation inference, Green Gap comparison, and diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.eumetsat.read_mtg import SMOKEVIZ_REF_STATS, build_rgb_variants

if TYPE_CHECKING:
    from src.eumetsat.eu_scenes import EUSceneSpec

NORM_PRESETS: dict[str, tuple[list[float], list[float]]] = {
    "imagenet": (SMOKEVIZ_REF_STATS["imagenet_mean"], SMOKEVIZ_REF_STATS["imagenet_std"]),
    "smokeviz_ck2": (SMOKEVIZ_REF_STATS["ck2_train_mean"], SMOKEVIZ_REF_STATS["ck2_train_std"]),
}


@dataclass
class LoadedSmokeModel:
    """Loaded segmentation model paired with its formulation and exact RGB normalization."""

    model: Any
    task: str  # "multiclass", "ordinal", or "binary"
    mean: np.ndarray
    std: np.ndarray
    device: str
    ckpt_name: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _infer_out_channels(state_dict: dict[str, Any]) -> int:
    for key in ("segmentation_head.0.weight", "module.segmentation_head.0.weight"):
        if key in state_dict:
            return int(state_dict[key].shape[0])
    # Fallback: last 4D conv weight in state_dict
    for key in reversed(list(state_dict.keys())):
        val = state_dict[key]
        if hasattr(val, "ndim") and val.ndim == 4:
            return int(val.shape[0])
    raise ValueError("Could not infer output channels from checkpoint state_dict.")


def _task_from_channels(out_channels: int) -> str:
    if out_channels == 4:
        return "multiclass"
    if out_channels == 3:
        return "ordinal"
    if out_channels == 1:
        return "binary"
    raise ValueError(f"Unsupported output channel count {out_channels} (expected 1, 3, or 4).")


def load_smokeviz_checkpoint(
    ckpt_path: str | Path,
    device: str | None = None,
    norm_mode: str = "auto",
    arch: str = "unet",
    encoder_name: str = "resnet34",
) -> LoadedSmokeModel:
    """Load Amin's HF (.pt dict, ImageNet norm) or Leo's CK2 (.pt state_dict, SmokeViz norm) model."""
    import segmentation_models_pytorch as smp
    import torch

    ckpt_file = Path(ckpt_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    raw = torch.load(ckpt_file, map_location=dev, weights_only=False)

    sidecar_meta: dict[str, Any] = {}
    sidecar_json = ckpt_file.with_suffix(".json")
    if sidecar_json.exists():
        sidecar_meta = json.loads(sidecar_json.read_text(encoding="utf-8"))

    is_wrapped = isinstance(raw, dict) and "model_state_dict" in raw
    state_dict = raw["model_state_dict"] if is_wrapped else raw
    state_dict = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }

    ckpt_meta: dict[str, Any] = {}
    if isinstance(raw, dict) and is_wrapped:
        ckpt_meta = {k: v for k, v in raw.items() if k != "model_state_dict"}
    merged_meta = {**ckpt_meta, **sidecar_meta}

    out_channels = _infer_out_channels(state_dict)
    task = str(merged_meta.get("task") or _task_from_channels(out_channels))
    resolved_arch = str(merged_meta.get("arch") or arch)
    resolved_encoder = str(merged_meta.get("encoder") or merged_meta.get("encoder_name") or encoder_name)

    if "mean" in merged_meta and "std" in merged_meta:
        mean_vals = merged_meta["mean"]
        std_vals = merged_meta["std"]
        resolved_norm = "checkpoint_metadata"
    else:
        if norm_mode == "auto":
            resolved_norm = "imagenet" if is_wrapped else "smokeviz_ck2"
        else:
            resolved_norm = norm_mode
        if resolved_norm not in NORM_PRESETS:
            raise ValueError(
                f"Unknown norm_mode '{resolved_norm}'. Expected 'auto', 'imagenet', or 'smokeviz_ck2'."
            )
        mean_vals, std_vals = NORM_PRESETS[resolved_norm]

    model = smp.create_model(
        arch=resolved_arch,
        encoder_name=resolved_encoder,
        encoder_weights=None,
        in_channels=3,
        classes=out_channels,
    ).to(dev)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    merged_meta.setdefault("arch", resolved_arch)
    merged_meta.setdefault("encoder", resolved_encoder)
    merged_meta.setdefault("norm_source", resolved_norm)

    return LoadedSmokeModel(
        model=model,
        task=task,
        mean=np.asarray(mean_vals, dtype=np.float32).reshape(3, 1, 1),
        std=np.asarray(std_vals, dtype=np.float32).reshape(3, 1, 1),
        device=dev,
        ckpt_name=ckpt_file.name,
        metadata=merged_meta,
    )


def discover_checkpoints(search_dirs: list[Path]) -> list[Path]:
    """Scan directories for .pt/.pth checkpoints, prioritizing recommended density models."""
    priority = [
        "multiclass_none10.pt",
        "multiclass_none10_rot_photo.pt",
        "multiclass_none5_photo.pt",
        "multiclass_dice_focal_best.pt",
        "multiclass_ce_dice_best.pt",
        "ordinal_dice_focal_best.pt",
        "ordinal_bce_dice_best.pt",
        "multiclass_none5.pt",
        "multiclass.pt",
        "ordinal.pt",
        "binary.pt",
        "best.pth",
    ]
    found: list[tuple[int, Path]] = []
    seen: set[Path] = set()
    for dir_idx, d in enumerate(search_dirs):
        p = Path(d)
        if not p.exists():
            continue
        for ext in ("*.pt", "*.pth"):
            for f in sorted(p.rglob(ext)):
                rf = f.resolve()
                if rf not in seen:
                    seen.add(rf)
                    found.append((dir_idx, f))

    def _rank(item: tuple[int, Path]) -> tuple[int, int, int, str]:
        dir_idx, path = item
        is_aux = 1 if path.stem.endswith(("_last", "_bestiou")) else 0
        try:
            prio_idx = priority.index(path.name)
        except ValueError:
            prio_idx = len(priority)
        return (dir_idx, is_aux, prio_idx, str(path))

    return [path for _, path in sorted(found, key=_rank)]


def predict_tile(
    loaded: LoadedSmokeModel,
    rgb_chw: np.ndarray,
    smoke_threshold: float | None = None,
    ordinal_thresholds: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> dict[str, np.ndarray]:
    """Run zero-shot inference on a (3, H, W) [0, 1] tile and return maps + uncertainty."""
    import torch

    arr = np.asarray(rgb_chw, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W) [0, 1] RGB input, got {arr.shape}")
    arr = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 1.0)

    x_norm = (arr - loaded.mean) / loaded.std
    x_tensor = torch.from_numpy(np.ascontiguousarray(x_norm)).unsqueeze(0).to(loaded.device)

    with torch.no_grad():
        logits = loaded.model(x_tensor).float()[0]

    if loaded.task == "multiclass":
        probs = torch.softmax(logits, dim=0).cpu().numpy()  # (4, H, W)
        smoke_prob = (1.0 - probs[0]).astype(np.float32)
        medium_prob = (probs[2] + probs[3]).astype(np.float32)
        heavy_prob = probs[3].astype(np.float32)
        if smoke_threshold is None:
            pred_label = np.argmax(probs, axis=0).astype(np.uint8)
        else:
            smoke_class = (1 + np.argmax(probs[1:], axis=0)).astype(np.uint8)
            pred_label = np.where(smoke_prob >= smoke_threshold, smoke_class, 0).astype(np.uint8)
        confidence = np.max(probs, axis=0).astype(np.float32)
        entropy = (
            -(probs * np.log(np.clip(probs, 1e-7, 1.0))).sum(axis=0) / np.log(4.0)
        ).astype(np.float32)

    elif loaded.task == "ordinal":
        cum = torch.cummin(torch.sigmoid(logits), dim=0).values.cpu().numpy()  # (3, H, W)
        smoke_prob = cum[0].astype(np.float32)
        medium_prob = cum[1].astype(np.float32)
        heavy_prob = cum[2].astype(np.float32)

        t0 = float(smoke_threshold if smoke_threshold is not None else ordinal_thresholds[0])
        t1, t2 = float(ordinal_thresholds[1]), float(ordinal_thresholds[2])
        m1 = smoke_prob >= t0
        m2 = m1 & (medium_prob >= t1)
        m3 = m2 & (heavy_prob >= t2)
        pred_label = (m1.astype(np.uint8) + m2.astype(np.uint8) + m3.astype(np.uint8)).astype(np.uint8)

        # Exclusive class probabilities derived from monotone cumulative probabilities
        p0 = np.clip(1.0 - cum[0], 0.0, 1.0)
        p1 = np.clip(cum[0] - cum[1], 0.0, 1.0)
        p2 = np.clip(cum[1] - cum[2], 0.0, 1.0)
        p3 = np.clip(cum[2], 0.0, 1.0)
        probs4 = np.stack([p0, p1, p2, p3], axis=0)
        probs4 = probs4 / np.clip(probs4.sum(axis=0, keepdims=True), 1e-7, None)
        confidence = np.max(probs4, axis=0).astype(np.float32)
        entropy = (
            -(probs4 * np.log(np.clip(probs4, 1e-7, 1.0))).sum(axis=0) / np.log(4.0)
        ).astype(np.float32)

    elif loaded.task == "binary":
        smoke_prob = torch.sigmoid(logits[0]).cpu().numpy().astype(np.float32)
        thr = float(0.5 if smoke_threshold is None else smoke_threshold)
        pred_label = (smoke_prob >= thr).astype(np.uint8)
        medium_prob = np.zeros_like(smoke_prob, dtype=np.float32)
        heavy_prob = np.zeros_like(smoke_prob, dtype=np.float32)
        confidence = np.maximum(smoke_prob, 1.0 - smoke_prob).astype(np.float32)
        p = np.clip(smoke_prob, 1e-7, 1.0 - 1e-7)
        entropy = (-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)).astype(np.float32)

    else:
        raise ValueError(f"Unsupported model task '{loaded.task}'.")

    return {
        "pred_label": pred_label,
        "smoke_prob": smoke_prob,
        "medium_prob": medium_prob,
        "heavy_prob": heavy_prob,
        "confidence": confidence,
        "entropy": entropy,
    }


def evaluate_scene_variants(
    loaded: LoadedSmokeModel,
    scene: "EUSceneSpec",
    bands: dict[str, np.ndarray],
    scaling_mode: str = "true_color_cira",
    **pred_kwargs,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Variant A (Real Green) vs. Variant B (Synthetic Green) inference and summarize metrics."""
    rgb_variants = build_rgb_variants(bands, scaling_mode=scaling_mode)
    rgb_real = rgb_variants["real_green"]
    rgb_syn = rgb_variants["synthetic_green"]

    pred_real = predict_tile(loaded, rgb_real, **pred_kwargs)
    pred_syn = predict_tile(loaded, rgb_syn, **pred_kwargs)

    lab_r = pred_real["pred_label"]
    lab_s = pred_syn["pred_label"]
    smoke_r = lab_r >= 1
    smoke_s = lab_s >= 1

    union = int((smoke_r | smoke_s).sum())
    inter = int((smoke_r & smoke_s).sum())
    ab_smoke_iou = float(inter / union) if union > 0 else 1.0

    real_smoke_pct = float(smoke_r.mean() * 100.0)
    syn_smoke_pct = float(smoke_s.mean() * 100.0)
    is_cloudy_none = scene.category == "cloudy_none"

    summary = {
        "scene_id": scene.scene_id,
        "title": scene.title,
        "country": scene.country,
        "category": scene.category,
        "scaling_mode": scaling_mode,
        "real_smoke_pct": round(real_smoke_pct, 2),
        "syn_smoke_pct": round(syn_smoke_pct, 2),
        "delta_smoke_pct": round(syn_smoke_pct - real_smoke_pct, 2),
        "real_med_plus_pct": round(float((lab_r >= 2).mean() * 100.0), 2),
        "syn_med_plus_pct": round(float((lab_s >= 2).mean() * 100.0), 2),
        "real_heavy_pct": round(float((lab_r == 3).mean() * 100.0), 2),
        "syn_heavy_pct": round(float((lab_s == 3).mean() * 100.0), 2),
        "ab_smoke_iou": round(ab_smoke_iou, 4),
        "ab_label_agreement_pct": round(float((lab_r == lab_s).mean() * 100.0), 2),
        "mean_abs_prob_diff": round(float(np.abs(pred_syn["smoke_prob"] - pred_real["smoke_prob"]).mean()), 4),
        "cloud_fpr_real_pct": round(real_smoke_pct, 2) if is_cloudy_none else np.nan,
        "cloud_fpr_syn_pct": round(syn_smoke_pct, 2) if is_cloudy_none else np.nan,
    }
    details = {
        "rgb_real": rgb_real,
        "rgb_syn": rgb_syn,
        "pred_real": pred_real,
        "pred_syn": pred_syn,
    }
    return summary, details


def plot_green_gap_diagnostic(
    scene_title: str,
    rgb_real: np.ndarray,
    rgb_syn: np.ndarray,
    bands: dict[str, np.ndarray],
    save_path: Path | None = None,
) -> None:
    """Plot Variant A (Real Green), Variant B (Synthetic Green), G_syn - G_real, and NIR false-color."""
    import matplotlib.pyplot as plt
    from src.eumetsat.read_mtg import build_verification_composites

    verif = build_verification_composites(bands)
    img_a = np.transpose(rgb_real, (1, 2, 0))
    img_b = np.transpose(rgb_syn, (1, 2, 0))
    g_diff = img_b[:, :, 1] - img_a[:, :, 1]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    axes[0].imshow(img_a)
    axes[0].set_title("Variant A: Real Green\n[vis_06, vis_05, vis_04]", fontsize=10)
    axes[1].imshow(img_b)
    axes[1].set_title("Variant B: GOES Synthetic Green\n[vis_06, 0.45R+0.10NIR+0.45B, vis_04]", fontsize=10)

    vlim = max(float(np.percentile(np.abs(g_diff), 99)), 0.05)
    im = axes[2].imshow(g_diff, cmap="RdBu_r", vmin=-vlim, vmax=vlim)
    axes[2].set_title(f"Green Gap: G_syn - G_real\n(mean={g_diff.mean():+.3f})", fontsize=10)
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    if "nir_false_color" in verif:
        axes[3].imshow(verif["nir_false_color"])
        axes[3].set_title("NIR False-Color\n[vis_06, vis_08, vis_04]", fontsize=10)
    else:
        axes[3].text(0.5, 0.5, "vis_08 unavailable", ha="center", va="center")
        axes[3].set_title("NIR False-Color", fontsize=10)

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"Green Gap Diagnostic — {scene_title}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_radiometric_histograms(
    mode_to_tiles: dict[str, list[np.ndarray]],
    save_path: Path | None = None,
) -> None:
    """Plot R/G/B pixel distributions across scaling modes against SmokeViz reference statistics."""
    import matplotlib.pyplot as plt

    ch_names = ("Red (vis_06)", "Green (vis_05 / synthetic)", "Blue (vis_04)")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), sharey=True)
    bins = np.linspace(0.0, 1.0, 51)

    for ch_idx, ax in enumerate(axes):
        p5 = SMOKEVIZ_REF_STATS["p5"][ch_idx]
        p95 = SMOKEVIZ_REF_STATS["p95"][ch_idx]
        ref_mean = SMOKEVIZ_REF_STATS["mean"][ch_idx]
        ax.axvspan(p5, p95, color="gray", alpha=0.15, label="SmokeViz [p5, p95]")
        ax.axvline(ref_mean, color="black", linestyle="--", linewidth=1.6, label=f"SmokeViz mean ({ref_mean:.2f})")

        for mode_label, tiles in mode_to_tiles.items():
            if not tiles:
                continue
            vals = np.concatenate([t[ch_idx].ravel() for t in tiles])
            ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=1.8, label=mode_label)

        ax.set_title(ch_names[ch_idx], fontsize=10)
        ax.set_xlabel("Pixel value [0, 1]")
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, alpha=0.25)
        if ch_idx == 0:
            ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    fig.suptitle("MTG-FCI Radiometric Alignment vs. SmokeViz (GOES) Reference", fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_zero_shot_scene(
    scene_title: str,
    category: str,
    rgb_real: np.ndarray,
    rgb_syn: np.ndarray,
    verif: dict[str, np.ndarray],
    pred_real: dict[str, np.ndarray],
    pred_syn: dict[str, np.ndarray],
    save_path: Path | None = None,
) -> None:
    """Render 2x4 mentor-ready zero-shot inference panel comparing Variant A vs. Variant B."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    density_cmap = ListedColormap(["yellow", "orange", "red"])  # 1=light, 2=medium, 3=heavy

    img_a = np.transpose(rgb_real, (1, 2, 0))
    img_b = np.transpose(rgb_syn, (1, 2, 0))
    lab_a = pred_real["pred_label"]
    lab_b = pred_syn["pred_label"]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))

    # Row 0: Inputs & non-RGB verification
    axes[0, 0].imshow(img_a)
    axes[0, 0].set_title("1. Variant A RGB (Real Green)", fontsize=10)

    axes[0, 1].imshow(img_b)
    axes[0, 1].set_title("2. Variant B RGB (Synthetic Green)", fontsize=10)

    if "swir_false_color" in verif:
        axes[0, 2].imshow(verif["swir_false_color"])
        axes[0, 2].set_title("3. SWIR-NIR Verification\n[nir_22, vis_08, vis_04]", fontsize=10)
    elif "nir_false_color" in verif:
        axes[0, 2].imshow(verif["nir_false_color"])
        axes[0, 2].set_title("3. NIR Verification\n[vis_06, vis_08, vis_04]", fontsize=10)
    else:
        axes[0, 2].text(0.5, 0.5, "NIR/SWIR unavailable", ha="center", va="center")
        axes[0, 2].set_title("3. Verification Panel", fontsize=10)

    if "ir_38" in verif:
        im_ir = axes[0, 3].imshow(verif["ir_38"], cmap="inferno")
        axes[0, 3].set_title("4. IR 3.8 um Brightness Temp [K]", fontsize=10)
        plt.colorbar(im_ir, ax=axes[0, 3], fraction=0.046, pad=0.04)
    else:
        axes[0, 3].text(0.5, 0.5, "ir_38 unavailable", ha="center", va="center")
        axes[0, 3].set_title("4. IR 3.8 um", fontsize=10)

    # Row 1: Predictions, Probability & Disagreement
    axes[1, 0].imshow(img_a)
    axes[1, 0].imshow(np.ma.masked_equal(lab_a, 0), cmap=density_cmap, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
    axes[1, 0].set_title(f"5. Pred Density — Variant A\n(smoke {(lab_a >= 1).mean() * 100:.1f}%)", fontsize=10)

    axes[1, 1].imshow(img_b)
    axes[1, 1].imshow(np.ma.masked_equal(lab_b, 0), cmap=density_cmap, vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
    axes[1, 1].set_title(f"6. Pred Density — Variant B\n(smoke {(lab_b >= 1).mean() * 100:.1f}%)", fontsize=10)

    im_prob = axes[1, 2].imshow(pred_syn["smoke_prob"], cmap="magma", vmin=0.0, vmax=1.0)
    axes[1, 2].set_title(
        f"7. P(smoke >= light) — Variant B\n(mean entropy={pred_syn['entropy'].mean():.2f})",
        fontsize=10,
    )
    plt.colorbar(im_prob, ax=axes[1, 2], fraction=0.046, pad=0.04)

    smoke_a = lab_a >= 1
    smoke_b = lab_b >= 1
    diff_overlay = img_b * 0.55
    diff_overlay[smoke_a & smoke_b] = [0.15, 0.85, 0.30]     # green: both agree
    diff_overlay[smoke_a & ~smoke_b] = [0.00, 0.85, 0.95]    # cyan: Real Green only
    diff_overlay[~smoke_a & smoke_b] = [0.95, 0.20, 0.85]    # magenta: Synthetic Green only
    union = int((smoke_a | smoke_b).sum())
    ab_iou = float((smoke_a & smoke_b).sum() / union) if union > 0 else 1.0

    axes[1, 3].imshow(diff_overlay)
    axes[1, 3].set_title(f"8. Variant A vs. B Disagreement\n(Binary Smoke IoU={ab_iou:.3f})", fontsize=10)
    axes[1, 3].legend(
        handles=[
            Patch(facecolor=(0.15, 0.85, 0.30), label="Both"),
            Patch(facecolor=(0.00, 0.85, 0.95), label="Real Green only"),
            Patch(facecolor=(0.95, 0.20, 0.85), label="Synth Green only"),
        ],
        loc="lower right",
        fontsize=7.5,
        framealpha=0.85,
    )

    for ax in axes.ravel():
        ax.axis("off")

    tag = "CLOUDY CONTROL (No Smoke)" if category == "cloudy_none" else "WILDFIRE SMOKE SCENE"
    fig.suptitle(
        f"[{tag}] {scene_title}  |  yellow=light, orange=medium, red=heavy",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
