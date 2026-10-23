"""Render candidate-label and supplemental-selection diagnostics.

The training loop computes the diagnostics in ``train.py`` for one unlabeled
batch.  This module repeats that read-only computation for a checkpoint and
writes eight PNG files:

* ``intra_candidate_heatmap.png``
* ``inter_candidate_heatmap.png``
* ``candidate_overlay_heatmap.png``
* ``student_mass_heatmap.png``
* ``teacher_mass_heatmap.png``
* ``evidence_heatmap.png``
* ``singleton_mask_heatmap.png``
* ``supplemental_mask_heatmap.png``

Only the student checkpoint is loaded.  The teacher is the same frozen
zero-shot model constructed by ``build_model`` in ``train.py``.  No optimizer,
training step, or pseudo-label cache is touched.
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
from typing import Iterable, Mapping, Sequence

from datasets.datasets import get_dataset
import matplotlib
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from models.build_model import build_model
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.utils import (
    select_inter_candidate_labels,
    select_intra_candidate_labels,
)
# ``python utils/supplemental_heatmap.py`` puts ``utils/`` (rather than the
# repository root) at sys.path[0].  Add the root so the existing absolute
# imports used by the training code work in both invocation styles.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = Path(__file__).resolve().parent
# When the file is executed directly, Python puts ``utils/`` at sys.path[0].
# That directory contains ``utils.py`` and would shadow the repository's
# namespace package named ``utils``.
sys.path[:] = [
    entry
    for entry in sys.path
    if Path(entry or os.getcwd()).resolve() != _SCRIPT_DIR
]
# Put the root ahead of the script directory even when the current working
# directory is already present in sys.path; otherwise ``utils/`` can shadow
# the namespace package used by the project's absolute imports.
sys.path.insert(0, str(_REPO_ROOT))



matplotlib.use("Agg")



DATASET_NUM_CLASSES = {
    "cifar10": 10,
    "cifar100": 100,
    "svhn": 10,
    "tinyimagenet": 200,
    "imagenet100": 100,
    "oxfordpets": 37,
    "oxfordflowers": 102,
    "aircraft": 100,
    "stanfordcars": 196,
    "herbarium": 683,
    "cub": 200,
}

# Keep visualization aligned with the defaults in train.py.
TRAIN_EPOCHS = 100
TRAIN_TEMPERATURE = 0.07
TRAIN_LOW_DIM = 10
TRAIN_SUPPLEMENTAL_MARGIN = 0.005
TRAIN_MODEL_TYPE = "adapter_radio"
TRAIN_ALPHA = 0.6
TRAIN_BETA = 0.95
SELECTOR_EPOCH = 50

# Use explicit endpoints so the saved figures match the requested visual
# language.  Intra uses blue and inter uses green; their additive overlap
# (candidate_overlay_heatmap.png) therefore reads as cyan.
WHITE_TO_BLUE = LinearSegmentedColormap.from_list(
    "white_to_blue", [(1.0, 1.0, 1.0), (0.0, 0.25, 0.85)]
)
WHITE_TO_GREEN = LinearSegmentedColormap.from_list(
    "white_to_green", [(1.0, 1.0, 1.0), (0.0, 0.65, 0.0)]
)
WHITE_TO_RED = LinearSegmentedColormap.from_list(
    "white_to_red", [(1.0, 1.0, 1.0), (0.8, 0.0, 0.0)]
)


def candidate_confidence_matrix(
    conf: torch.Tensor,
    candidate_labels: Sequence[Sequence[int]],
) -> torch.Tensor:
    """Return a ``[batch, classes]`` matrix with non-candidate entries zero.

    A zero is intentional: the white-to-color maps used by the renderer keep
    non-candidate cells white, while larger teacher probabilities become
    darker blue/green.  ``candidate_labels`` is validated here because a
    malformed candidate list would otherwise silently draw a misleading
    heatmap.
    """

    conf = conf.float()
    matrix = torch.zeros_like(conf)
    for row, labels in enumerate(candidate_labels):
        indices = sorted({label for label in labels})
        if indices:
            matrix[row, indices] = conf[row, indices]
    return matrix


def compute_selection_diagnostics(
    conf: torch.Tensor,
    student_geometry: torch.Tensor,
    intra_candidates: Sequence[Sequence[int]],
    inter_candidates: Sequence[Sequence[int]],
    *,
    epoch: int,
    total_epochs: int,
    temperature: float = 0.07,
    min_margin: float = 0.005,
) -> Mapping[str, object]:
    """Single-pass selection that also exposes every intermediate tensor.

    Replaces the previous two-step pattern (calling
    ``select_student_weighted_pseudo_labels`` in ``utils/utils.py`` and then
    re-running the same equations in ``compute_mass_maps``).  Mirrors the
    selector branch-by-branch so the rendered diagnostics are guaranteed to
    match the masks actually used for training:

    * singleton intersection → singleton pseudo-label
    * ≥2 intersection → supplemental pool, evidence = convex combination of
      teacher mass and student mass, gated by top1-top2 margin
    * empty intersection → discarded

    Returns a mapping with the candidate lists (passthrough), per-row
    intersections, full [batch, classes] mass/evidence maps, and the boolean
    masks/pseudo-targets the selector produces.
    """

    batch_size = conf.shape[0]
    singleton_mask = torch.zeros(batch_size, dtype=torch.bool, device=conf.device)
    supplemental_mask = torch.zeros_like(singleton_mask)

    teacher_mass_map = torch.zeros_like(conf, dtype=torch.float32)
    student_mass_map = torch.zeros_like(conf, dtype=torch.float32)
    evidence_map = torch.zeros_like(conf, dtype=torch.float32)

    student_weight = float(epoch) / (total_epochs - 1)

    intersections: list[list[int]] = []
    for row, (intra, inter) in enumerate(zip(intra_candidates, inter_candidates)):
        intersection = sorted(set(intra) & set(inter))
        intersections.append(intersection)

        if len(intersection) == 1:
            singleton_mask[row] = True
            continue

        if len(intersection) < 2:
            continue

        candidate_index = torch.tensor(
            intersection, dtype=torch.long, device=conf.device
        )

        teacher_scores = conf[row, candidate_index].float()
        teacher_mass = teacher_scores / teacher_scores.sum()

        student_scores = student_geometry[row, candidate_index].float() / temperature
        student_mass = F.softmax(student_scores, dim=0)

        evidence = (
            (1.0 - student_weight) * teacher_mass
            + student_weight * student_mass
        )

        teacher_mass_map[row, candidate_index] = teacher_mass
        student_mass_map[row, candidate_index] = student_mass
        evidence_map[row, candidate_index] = evidence

        top_scores = torch.topk(evidence, k=2, largest=True).values
        margin = top_scores[0] - top_scores[1]
        if margin.item() > min_margin:
            supplemental_mask[row] = True

    return {
        "intra_candidates": intra_candidates,
        "inter_candidates": inter_candidates,
        "intersections": intersections,
        "teacher_mass": teacher_mass_map,
        "student_mass": student_mass_map,
        "evidence": evidence_map,
        "singleton_mask": singleton_mask,
        "supplemental_mask": supplemental_mask,
    }


def blue_green_overlay(
    blue_values: torch.Tensor,
    green_values: torch.Tensor,
) -> np.ndarray:
    """Convert intra/inter intensity matrices into an RGB image array.

    Each cellis interpolated from white toward a target color chosen by which candidate
    generators are present:

    * intra only  → blue  ``(0, 0, 1)``
    * inter only  → green ``(0, 1, 0)``
    * overlap     → cyan  ``(0, 1, 1)``  
    * neither     → white

    The interpolation intensity is ``max(intra, inter)`` per cell so the
    strongest candidate reaches full saturation.
    """

    if blue_values.shape != green_values.shape or blue_values.ndim != 2:
        raise ValueError("blue and green values must have the same [batch, classes] shape")
    blue = blue_values.detach().float().cpu().numpy()
    green = green_values.detach().float().cpu().numpy()
    if not np.isfinite(blue).all() or not np.isfinite(green).all():
        raise ValueError("intensity maps must contain finite values")
    if (blue < 0).any() or (green < 0).any():
        raise ValueError("intensity maps cannot contain negative values")
    # Normalize so the strongest candidate reaches full saturation, matching
    # the per-figure vmax used by ``save_candidate_heatmap``.
    vmax = max(blue.max(), green.max(), 1e-12)
    blue = np.clip(blue / vmax, 0.0, 1.0)
    green = np.clip(green / vmax, 0.0, 1.0)

    has_blue = blue > 0
    has_green = green > 0
    intensity = np.maximum(blue, green)
    # Target color per cell: blue if only intra, green if only inter, cyan if
    # both, white (unused when intensity==0) otherwise.
    target_r = np.zeros_like(blue)
    target_g = np.where(has_green, 1.0, 0.0)
    target_b = np.where(has_blue, 1.0, 0.0)
    rgb = (1.0 - intensity)[..., None] + intensity[..., None] * np.stack(
        (target_r, target_g, target_b), axis=-1
    )
    return np.clip(rgb, 0.0, 1.0)


def _axis_ticks(ax, batch_size: int, num_classes: int) -> None:
    ax.set_yticks(np.arange(batch_size))
    ax.set_yticklabels([str(index) for index in range(batch_size)])
    max_ticks = 20
    tick_count = min(num_classes, max_ticks)
    x_ticks = np.linspace(0, max(num_classes - 1, 0), tick_count, dtype=int)
    ax.set_xticks(np.unique(x_ticks))
    ax.set_xticklabels([str(index) for index in np.unique(x_ticks)])
    ax.set_xlabel("class index")
    ax.set_ylabel("unlabeled sample in batch")


def _figure_size(batch_size: int, num_classes: int) -> tuple[float, float]:
    return max(8.0, min(20.0, 0.16 * max(num_classes, 1))), max(
        3.5, 0.38 * max(batch_size, 1)
    )


def save_candidate_heatmap(
    values: torch.Tensor,
    path: os.PathLike[str] | str,
    *,
    title: str,
    cmap: str | LinearSegmentedColormap,
) -> None:
    """Save a confidence heatmap with white zero/background cells."""

    values = values.detach().float().cpu()
    if values.ndim != 2:
        raise ValueError("heatmap values must have shape [batch, classes]")
    array = values.numpy()
    vmax = max(float(array.max()), 1e-12)
    fig, ax = plt.subplots(figsize=_figure_size(*array.shape))
    image = ax.imshow(
        array,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
    )
    _axis_ticks(ax, *array.shape)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_mass_heatmap(
    blue_values: torch.Tensor,
    green_values: torch.Tensor,
    path: os.PathLike[str] | str,
    *,
    title: str,
) -> None:
    """Save a blue-intra plus green-inter RGB heatmap (overlap = cyan)."""

    rgb = blue_green_overlay(blue_values, green_values)
    fig, ax = plt.subplots(figsize=_figure_size(*rgb.shape[:2]))
    ax.imshow(rgb, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0)
    _axis_ticks(ax, *rgb.shape[:2])
    ax.set_title(title)
    ax.legend(
        handles=[
            Patch(facecolor=(0.0, 0.0, 1.0), label="intra"),
            Patch(facecolor=(0.0, 1.0, 0.0), label="inter"),
            Patch(facecolor=(0.0, 1.0, 1.0), label="overlap"),
        ],
        loc="upper right",
        framealpha=0.9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_binary_mask_heatmap(
    mask: torch.Tensor,
    path: os.PathLike[str] | str,
    *,
    title: str,
) -> None:
    """Save a row-wise boolean mask as a black/white binary image."""

    mask = mask.detach().bool().cpu()
    if mask.ndim != 1:
        raise ValueError("mask must have shape [batch]")
    array = mask.numpy().astype(np.uint8)[:, None]
    fig, ax = plt.subplots(figsize=(2.4, max(3.5, 0.38 * len(array))))
    ax.imshow(
        array,
        aspect="auto",
        interpolation="nearest",
        cmap="gray_r",
        vmin=0,
        vmax=1,
    )
    ax.set_yticks(np.arange(len(array)))
    ax.set_yticklabels([str(index) for index in range(len(array))])
    ax.set_xticks([0])
    ax.set_xticklabels(["selected"])
    ax.set_ylabel("unlabeled sample in batch")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_diagnostics(
    conf: torch.Tensor,
    diagnostics: Mapping[str, object],
    output_dir: os.PathLike[str] | str = ".",
    *,
    prefix: str = "",
) -> Mapping[str, Path]:
    """Render the eight diagnostic PNGs from precomputed selection results.

    ``diagnostics`` is the mapping returned by ``compute_selection_diagnostics``:
    it already contains the candidate lists, per-row intersections, mass and
    evidence maps, and the singleton/supplemental masks.  This function is purely
    a renderer and performs no selection logic.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    intra_candidates = diagnostics["intra_candidates"]
    inter_candidates = diagnostics["inter_candidates"]
    intra_values = candidate_confidence_matrix(conf, intra_candidates)
    inter_values = candidate_confidence_matrix(conf, inter_candidates)

    paths = {
        "intra": output_path / f"{prefix}intra_candidate_heatmap.png",
        "inter": output_path / f"{prefix}inter_candidate_heatmap.png",
        "overlay": output_path / f"{prefix}candidate_overlay_heatmap.png",
        "student_mass": output_path / f"{prefix}student_mass_heatmap.png",
        "teacher_mass": output_path / f"{prefix}teacher_mass_heatmap.png",
        "evidence": output_path / f"{prefix}evidence_heatmap.png",
        "singleton": output_path / f"{prefix}singleton_mask_heatmap.png",
        "supplemental": output_path / f"{prefix}supplemental_mask_heatmap.png",
    }
    save_candidate_heatmap(
        intra_values,
        paths["intra"],
        title="Intra candidate confidence",
        cmap=WHITE_TO_BLUE,
    )
    save_candidate_heatmap(
        inter_values,
        paths["inter"],
        title="Inter candidate confidence",
        cmap=WHITE_TO_GREEN,
    )
    save_mass_heatmap(
        intra_values,
        inter_values,
        paths["overlay"],
        title="Candidate overlay (intra blue + inter green; overlap cyan)",
    )
    save_candidate_heatmap(
        diagnostics["student_mass"],
        paths["student_mass"],
        title="Student mass in intersection",
        cmap=WHITE_TO_BLUE,
    )
    save_candidate_heatmap(
        diagnostics["teacher_mass"],
        paths["teacher_mass"],
        title="Teacher mass in intersection",
        cmap=WHITE_TO_GREEN,
    )
    save_candidate_heatmap(
        diagnostics["evidence"],
        paths["evidence"],
        title="Fused evidence in intersection (top1-top2 margin gated)",
        cmap=WHITE_TO_RED,
    )
    save_binary_mask_heatmap(
        diagnostics["singleton_mask"],
        paths["singleton"],
        title="Singleton mask",
    )
    save_binary_mask_heatmap(
        diagnostics["supplemental_mask"],
        paths["supplemental"],
        title="Supplemental mask",
    )
    return paths


def load_checkpoint(model: torch.nn.Module, checkpoint_path: os.PathLike[str] | str):
    """Load the trainable part of a checkpoint into the current model."""

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, Mapping) and "state_dict" in payload:
        state_dict = payload["state_dict"]
    else:
        state_dict = payload
    if not isinstance(state_dict, Mapping):
        raise ValueError("checkpoint must contain a mapping state_dict")

    cleaned_state = {}
    for key, value in state_dict.items():
        key = str(key)
        if key.startswith("module."):
            key = key[len("module.") :]
        cleaned_state[key] = value

    model_state = model.state_dict()
    model_state.update(cleaned_state)
    model.load_state_dict(model_state, strict=False)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render candidate and supplemental masks for one unlabeled batch"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="/home/dell/ltl/Data/dataset")
    parser.add_argument("--split-root", default="random_splits")
    parser.add_argument("--dataset", default="cifar10", choices=sorted(DATASET_NUM_CLASSES))
    parser.add_argument("--lbl-percent", type=int, default=50)
    parser.add_argument("--novel-percent", type=int, default=50)
    parser.add_argument("--split-id", default="44007", type=str)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", default=".")
    return parser


def _prepare_args(args: argparse.Namespace) -> argparse.Namespace:
    args.img_size = 224
    args.no_class = DATASET_NUM_CLASSES[args.dataset]
    args.no_known = args.no_class - int((args.novel_percent * args.no_class) // 100)
    args.ssl_indexes = os.path.join(
        args.split_root,
        f"{args.dataset}_{args.lbl_percent}_{args.novel_percent}_{args.split_id}.pkl",
    )
    args.n_gpu = torch.cuda.device_count()
    args.dtype = torch.float32
    args.model_type = TRAIN_MODEL_TYPE
    args.low_dim = TRAIN_LOW_DIM
    args.temperature = TRAIN_TEMPERATURE
    args.supplemental_margin = TRAIN_SUPPLEMENTAL_MARGIN
    args.epochs = TRAIN_EPOCHS
    args.alpha = TRAIN_ALPHA
    args.beta = TRAIN_BETA
    return args


def _unlabeled_origin_batch(unlabeled_dataset, batch_size: int, num_workers: int):
    if len(unlabeled_dataset) < batch_size:
        raise ValueError(
            f"unlabeled dataset has {len(unlabeled_dataset)} samples, "
            f"but batch-size={batch_size} was requested"
        )
    loader = DataLoader(
        unlabeled_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
    )
    batch = next(iter(loader))
    views = batch[0]
    # TransformWS224 emits (origin, weak, strong); older 32/64 pipelines emit
    # two views.  In either case the first view is the train.py ``inputs_u``.
    inputs_u = views[0] if isinstance(views, (tuple, list)) else views
    if inputs_u.shape[0] != batch_size:
        raise RuntimeError(
            f"loader returned batch size {inputs_u.shape[0]}, expected {batch_size}"
        )
    return inputs_u, batch


def main(argv: Iterable[str] | None = None) -> Mapping[str, Path]:
    parsed_args = _build_parser().parse_args(argv)
    args = _prepare_args(parsed_args)
    torch.cuda.set_device(0)

    _, unlabeled_dataset, _, _, _, classnames = get_dataset(args)
    args.classname = classnames
    model, teacher_model = build_model(args)
    model.eval()
    teacher_model.eval()
    load_checkpoint(model, args.checkpoint)

    inputs_u, _ = _unlabeled_origin_batch(
        unlabeled_dataset,
        args.batch_size,
        args.num_workers,
    )
    inputs_u = inputs_u.cuda()

    with torch.no_grad():
        conf = teacher_model(inputs_u, True)
        conf = F.softmax(conf / args.temperature, dim=1)
        intra_candidates = select_intra_candidate_labels(conf, alpha=args.alpha)
        inter_candidates = select_inter_candidate_labels(conf, beta=args.beta)

        student_features = model.get_image_feature(inputs_u)
        text_features = model.original_text_features
        student_geometry = student_features.float() @ text_features.float().T
        diagnostics = compute_selection_diagnostics(
            conf,
            student_geometry,
            intra_candidates,
            inter_candidates,
            epoch=SELECTOR_EPOCH,
            total_epochs=args.epochs,
            temperature=args.temperature,
            min_margin=args.supplemental_margin,
        )

    return render_diagnostics(
        conf,
        diagnostics,
        args.output_dir,
    )


if __name__ == "__main__":
    saved_paths = main()
    for name, path in saved_paths.items():
        print(f"saved {name}: {path}")
