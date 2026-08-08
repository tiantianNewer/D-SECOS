"""
Shared utilities for loading NVIDIA RADIO models as visual encoders.

RADIO (https://github.com/NVlabs/RADIO) provides state-of-the-art vision
foundation models trained with multi-teacher distillation. This module wraps
torch.hub loading with local caching and provides dimension detection helpers.

Environment:
    Set HF_ENDPOINT=https://hf-mirror.com before loading to use HF mirror
    (required in mainland China where huggingface.co is blocked).
"""

import os
import sys
import logging
import importlib.util
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Known configurations for C-RADIOv3 variants used in OSSL-Classification
RADIO_CONFIGS = {
    "c-radio_v3-b": {"patch_size": 16, "embed_dim": 768,  "arch": "ViT-B",
                     "url": "https://huggingface.co/nvidia/C-RADIOv3-B/resolve/main/c-radio_v3-b_half.pth.tar?download=true"},
    "c-radio_v3-h": {"patch_size": 16, "embed_dim": 1280, "arch": "ViT-H",
                     "url": "https://huggingface.co/nvidia/C-RADIOv3-H/resolve/main/c-radio_v3-h_half.pth.tar?download=true"},
}

# Local cache for RADIO hub directory to avoid re-downloading
_HUB_CACHE_DIR = None


def get_hub_cache_dir() -> str:
    """Get or create the torch hub cache directory for RADIO."""
    global _HUB_CACHE_DIR
    if _HUB_CACHE_DIR is None:
        _HUB_CACHE_DIR = os.path.join(
            os.path.expanduser("~"), ".cache", "torch", "hub", "NVlabs_RADIO_main"
        )
    return _HUB_CACHE_DIR


def _mirror_url(url: str) -> str:
    """Rewrite HuggingFace URL to use mirror if HF_ENDPOINT is set."""
    mirror = os.environ.get("HF_ENDPOINT", "")
    if mirror and "huggingface.co" in url:
        # Extract the host from HF_ENDPOINT (e.g. "https://hf-mirror.com")
        mirror_host = mirror.rstrip("/")
        url = url.replace("https://huggingface.co", mirror_host)
        logger.info(f"Using HF mirror: {url}")
    return url


def download_radio_checkpoint(
    version: str,
    cache_dir: str = "./pretrained",
) -> str:
    """
    Download a RADIO model checkpoint to a local directory.

    Uses HF_ENDPOINT mirror if set (for users in mainland China).

    Args:
        version: RADIO model version (e.g. 'c-radio_v3-b').
        cache_dir: Directory to save the checkpoint.

    Returns:
        Path to the downloaded checkpoint file.
    """
    import urllib.request

    if version not in RADIO_CONFIGS:
        raise ValueError(f"Unknown RADIO version: {version}. Known: {list(RADIO_CONFIGS.keys())}")

    url = _mirror_url(RADIO_CONFIGS[version]["url"])
    filename = os.path.basename(url.split("?")[0])  # Remove query params
    local_path = os.path.join(cache_dir, filename)

    if os.path.exists(local_path):
        logger.info(f"RADIO checkpoint already exists: {local_path}")
        return local_path

    os.makedirs(cache_dir, exist_ok=True)
    logger.info(f"Downloading RADIO checkpoint from {url} ...")
    logger.info(f"Saving to {local_path}")

    try:
        urllib.request.urlretrieve(url, local_path)
    except Exception as e:
        logger.error(f"Download failed: {e}")
        logger.error(f"Try setting HF_ENDPOINT=https://hf-mirror.com and retry.")
        raise

    logger.info(f"Download complete: {local_path}")
    return local_path


def _get_hub_dir() -> str:
    """Get the local torch.hub cache directory for NVlabs/RADIO."""
    hub_dir = os.path.join(
        os.path.expanduser("~"), ".cache", "torch", "hub", "NVlabs_RADIO_main"
    )
    return hub_dir


def _load_from_hubconf(version: str, device: str, progress: bool) -> nn.Module:
    """
    Load RADIO model by importing hubconf.py directly from the cached repo.

    This bypasses torch.hub.load() which tries to verify the GitHub repo
    (blocked in some network environments). Instead, we import the cached
    hubconf.py and call radio_model() directly.
    """
    import importlib.util

    hub_dir = _get_hub_dir()

    if not os.path.isdir(hub_dir):
        raise FileNotFoundError(
            f"RADIO hub cache not found at {hub_dir}. "
            f"Please run once with GitHub access to cache the repo, "
            f"or clone NVlabs/RADIO to that path."
        )

    # Add hub directory to Python path so that `from radio...` imports work
    if hub_dir not in sys.path:
        sys.path.insert(0, hub_dir)

    # Import hubconf from the cached directory
    hubconf_path = os.path.join(hub_dir, "hubconf.py")
    spec = importlib.util.spec_from_file_location("radio_hubconf", hubconf_path)
    hubconf = importlib.util.module_from_spec(spec)
    sys.modules["radio_hubconf"] = hubconf
    spec.loader.exec_module(hubconf)

    logger.info(f"Loading RADIO from cached hubconf: {hubconf_path}")
    model = hubconf.radio_model(
        version=version,
        progress=progress,
        skip_validation=True,
    )
    model = model.to(device)
    model.eval()
    return model


def load_radio(
    version: str = "c-radio_v3-b",
    cache_dir: Optional[str] = None,
    device: str = "cuda",
    progress: bool = True,
) -> nn.Module:
    """
    Load a RADIO model from torch.hub or a local checkpoint.

    Loading priority:
    1. If `version` is a file path ending in .pth.tar, load from that file.
    2. If a local checkpoint exists in `cache_dir`, use it.
    3. Otherwise, download from HuggingFace via torch.hub.

    In environments without GitHub access, the RADIO hub repo must be
    pre-cached at ~/.cache/torch/hub/NVlabs_RADIO_main/ and checkpoints
    pre-downloaded via download_radio_checkpoint().

    Args:
        version: RADIO model version (e.g. 'c-radio_v3-b') or path to a .pth.tar.
        cache_dir: Directory for local checkpoints (default: ./pretrained).
        device: Device to load model onto.
        progress: Show download progress bar.

    Returns:
        RADIOModel instance (nn.Module with .forward() returning RadioOutput).
    """
    if cache_dir is None:
        cache_dir = os.path.join(os.getcwd(), "pretrained")

    # Strategy 1: version is a file path — load from local checkpoint
    if os.path.isfile(version):
        logger.info(f"Loading RADIO from local checkpoint: {version}")
        return _load_from_hubconf(version=version, device=device, progress=False)

    # Strategy 2: Check for local checkpoint in cache_dir
    if version in RADIO_CONFIGS:
        url = RADIO_CONFIGS[version]["url"]
        filename = os.path.basename(url.split("?")[0])
        local_path = os.path.join(cache_dir, filename)
        if os.path.exists(local_path):
            logger.info(f"Found local checkpoint: {local_path}")
            return load_radio(version=local_path, device=device, progress=False)

    # Strategy 3: Download via torch.hub
    logger.info(f"Loading RADIO model: {version} (via torch.hub)")
    logger.info(f"If download fails, set HF_ENDPOINT and run: "
                f"download_radio_checkpoint('{version}') first.")

    # Try torch.hub first (requires GitHub access)
    try:
        model = torch.hub.load(
            "NVlabs/RADIO",
            "radio_model",
            version=version,
            progress=progress,
            skip_validation=True,
            trust_repo=True,
        )
        model = model.to(device)
        model.eval()
        return model
    except Exception as e:
        logger.warning(f"torch.hub.load failed: {e}")
        logger.info("Falling back to cached hubconf...")
        return _load_from_hubconf(version=version, device=device, progress=progress)


def get_summary_dim(radio_model: nn.Module) -> int:
    """
    Get the summary (global embedding) dimension of a RADIO model.

    The summary dimension is embed_dim × num_summary_tokens, where
    num_summary_tokens depends on the number of teacher models used
    during RADIO's training.

    Args:
        radio_model: Loaded RADIOModel instance.

    Returns:
        int: Dimension of the summary vector.
    """
    if hasattr(radio_model, "summary_dim"):
        return radio_model.summary_dim
    # Fallback: use embed_dim (may be an underestimate if multiple teachers)
    if hasattr(radio_model, "embed_dim"):
        return radio_model.embed_dim
    # Last resort: infer from model parameters
    logger.warning("Cannot determine summary_dim from model — trying embed_dim")
    return radio_model.model.embed_dim


def get_nearest_resolution(
    radio_model: nn.Module, height: int, width: int
) -> Tuple[int, int]:
    """
    Get the nearest valid input resolution for a RADIO model.

    RADIO requires input dimensions to be multiples of min_resolution_step
    (typically patch_size × window_size).

    Args:
        radio_model: Loaded RADIOModel instance.
        height, width: Desired input resolution.

    Returns:
        (height, width) tuple of nearest valid resolution.
    """
    res = radio_model.get_nearest_supported_resolution(height, width)
    return res.height, res.width


class ProjectionHead(nn.Module):
    """
    MLP projection from RADIO summary space to CLIP text embedding space.

    Architecture: Linear(in_dim, hidden_dim) → GELU → Dropout → Linear(hidden_dim, out_dim)

    This replaces the AdaptFormer + adapter_proj architecture from the original
    CLIP-based models. It is more parameter-heavy (~4-8M vs ~300K) but works
    with any frozen visual backbone without requiring access to internal blocks.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RadioImageEncoder(nn.Module):
    """
    Wraps a RADIO model as an image encoder with a consistent interface.

    Handles:
    - Resolution adaptation (rounding to nearest valid resolution)
    - Extracting summary (global) features from RadioOutput
    - Applying the trainable projection head
    """

    def __init__(
        self,
        radio_model: nn.Module,
        projection: ProjectionHead,
    ):
        super().__init__()
        self.radio_model = radio_model
        self.projection = projection
        self.patch_size = radio_model.patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Image tensor [B, C, H, W] in [0, 1] range (RADIO expects this).

        Returns:
            Projected image features [B, projection_out_dim], normalized.
        """
        # Adapt resolution if needed
        h, w = x.shape[-2:]
        nearest_h, nearest_w = get_nearest_resolution(self.radio_model, h, w)
        if (h, w) != (nearest_h, nearest_w):
            x = F.interpolate(x, size=(nearest_h, nearest_w), mode="bilinear", align_corners=False)

        with torch.no_grad():
            output = self.radio_model(x)
            # output is RadioOutput(summary, features)
            summary = output.summary  # [B, summary_dim]

        # Project to CLIP text space
        projected = self.projection(summary)
        return F.normalize(projected, dim=-1)
