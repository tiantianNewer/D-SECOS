import torch
from .CoOp import coop
from .adapter_openai import adapter_openai
from .adapter_open_clip import adapter_open_clip
from .adapter_radio import adapter_radio
from .teacher_radio import teacher_radio
from .LoRA import lora
import logging


def build_model(args, ema=False):
    """
    Build student and teacher models based on args.model_type.

    Args:
        args: Must contain `model_type`:
              - 'adapter_openai' (default): Original CLIP ViT-B/16 + AdaptFormer student
                                           + OpenCLIP ViT-H-14 teacher
              - 'adapter_radio': RADIO + Projection MLP student + RADIO teacher
        ema: If True, detach student model parameters (EMA mode).

    Returns:
        (model, teacher_model) tuple.
    """
    model_type = getattr(args, 'model_type', 'adapter_openai')

    if model_type == 'adapter_radio':
        # RADIO student + OpenCLIP teacher (teacher keeps zero-shot for pseudo-labels)
        logging.info("Building RADIO-based student + OpenCLIP teacher...")
        model = adapter_radio(args)
        teacher_model = adapter_open_clip(args)
    elif model_type == 'adapter_radio_full':
        # RADIO student + RADIO teacher (experimental: teacher needs warmup training)
        logging.info("Building RADIO-based student + RADIO teacher (full)...")
        model = adapter_radio(args)
        teacher_model = teacher_radio(args)
    elif model_type == 'adapter_open_clip':
        model = adapter_open_clip(args)
        teacher_model = adapter_open_clip(args)
    elif model_type == 'lora':
        model = lora(args)
        teacher_model = adapter_open_clip(args)
    elif model_type == 'coop':
        model = coop(args)
        teacher_model = adapter_open_clip(args)
    else:
        # Default: original architecture
        model = adapter_openai(args)
        teacher_model = adapter_open_clip(args)

    if ema:
        for param in model.parameters():
            param.detach_()

    return model, teacher_model
