"""Offline-first loaders for the CLIP checkpoints used by this project."""

from pathlib import Path
import os
from typing import Optional, Tuple

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_pretrained_dir(cache_dir: Optional[os.PathLike] = None) -> Path:
    """Return the project checkpoint directory, independent of the cwd."""
    if cache_dir is not None:
        path = Path(cache_dir).expanduser()
        return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
    configured = os.environ.get("OSSL_PRETRAINED_DIR")
    return Path(configured).expanduser().resolve() if configured else PROJECT_ROOT / "pretrained"


def _require_file(path: Path, description: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"{description} was not found at {path}. "
            "Place the checkpoint in the project's pretrained/ directory or "
            "set OSSL_PRETRAINED_DIR. Network downloads are disabled."
        )
    return path


def load_clip_to_cpu(backbone_name: str = "ViT-B/16", cache_dir: Optional[os.PathLike] = None):
    """Load an OpenAI CLIP checkpoint from the local project cache.

    This is the loader used by commit 982ab1d, with the download step replaced
    by an explicit local-file lookup so a missing or misplaced file cannot
    trigger a network request.
    """
    from models.clip import clip

    if backbone_name not in clip._MODELS:
        raise ValueError(f"Unknown OpenAI CLIP backbone: {backbone_name}")
    filename = Path(clip._MODELS[backbone_name]).name
    model_path = _require_file(get_pretrained_dir(cache_dir) / filename, "OpenAI CLIP checkpoint")
    try:
        model = torch.jit.load(str(model_path), map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(str(model_path), map_location="cpu")
        model = None
    return clip.build_model(state_dict or model.state_dict())


def _openclip_cache_candidates(cache_dir: Path, model_name: str, pretrained: str):
    """Yield common OpenCLIP files, including Hugging Face snapshot caches."""
    explicit = Path(pretrained).expanduser()
    if explicit.is_file():
        yield explicit.resolve()

    for env_name in ("OPENCLIP_PRETRAINED_PATH", "OSSL_OPENCLIP_CHECKPOINT"):
        configured = os.environ.get(env_name)
        if configured:
            yield Path(configured).expanduser().resolve()

    model_slug = model_name.replace("/", "-")
    tag_slug = pretrained.replace("/", "-")
    for filename in (
        f"{model_slug}.pt",
        f"{model_slug}.bin",
        f"{tag_slug}.pt",
        f"{tag_slug}.bin",
        "open_clip_model.safetensors",
        "open_clip_pytorch_model.bin",
        "pytorch_model.bin",
        "model.safetensors",
    ):
        yield cache_dir / filename

    # open_clip's HF cache layout is models--ORG--REPO/snapshots/HASH/file.
    try:
        from open_clip import pretrained as openclip_pretrained

        cfg = openclip_pretrained.get_pretrained_cfg(model_name, pretrained)
        repo_id = cfg.get("hf_hub", "").rstrip("/")
        if repo_id:
            repo_dir = cache_dir / ("models--" + repo_id.replace("/", "--"))
            for snapshot_dir in (repo_dir / "snapshots").glob("*"):
                for filename in (
                    "open_clip_model.safetensors",
                    "open_clip_pytorch_model.bin",
                    "pytorch_model.bin",
                    "model.safetensors",
                ):
                    yield snapshot_dir / filename
    except (ImportError, KeyError):
        pass


def find_openclip_checkpoint(
    model_name: str = "ViT-H-14",
    pretrained: str = "laion2B-s32B-b79K",
    cache_dir: Optional[os.PathLike] = None,
) -> Optional[Path]:
    cache_root = get_pretrained_dir(cache_dir)
    seen = set()
    for candidate in _openclip_cache_candidates(cache_root, model_name, pretrained):
        # Keep the snapshot filename intact.  Hugging Face caches safetensors
        # as symlinks into ``blobs/``; resolving such a link drops the
        # ``.safetensors`` suffix and makes open_clip choose torch.load.
        candidate = Path(candidate).expanduser().absolute()
        identity = candidate.resolve()
        if identity in seen:
            continue
        seen.add(identity)
        if candidate.is_file():
            return candidate
    return None


def load_open_clip_to_device(
    model_name: str = "ViT-H-14",
    pretrained: str = "laion2B-s32B-b79K",
    device: str = "cuda:0",
    cache_dir: Optional[os.PathLike] = None,
):
    """Load OpenCLIP from a local checkpoint without contacting Hugging Face."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("OPENCLIP_OFFLINE", "1")

    cache_root = get_pretrained_dir(cache_dir)
    checkpoint = find_openclip_checkpoint(model_name, pretrained, cache_root)
    if checkpoint is None:
        raise FileNotFoundError(
            f"OpenCLIP checkpoint for {model_name}/{pretrained} was not found under {cache_root}. "
            "Network downloads are disabled; set OPENCLIP_PRETRAINED_PATH to a local file."
        )

    import open_clip

    return open_clip.create_model_and_transforms(
        model_name=model_name,
        pretrained=str(checkpoint),
        cache_dir=str(cache_root),
        device=device,
    )


load_clip_text_encoder_to_cpu = load_clip_to_cpu
