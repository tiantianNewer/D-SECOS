"""
Teacher model with RADIO visual encoder and OpenCLIP text encoder.

Architecture:
    RADIO (frozen) → Projection MLP (warmup-trained, then frozen) → CLIP text space → zero-shot

The teacher provides zero-shot pseudo-labels for novel classes. Since RADIO lacks
multimodal alignment, the projection is first trained on labeled data (warmup phase),
then frozen and used for zero-shot inference on novel classes.

This replaces the OpenCLIP ViT-H-14 teacher from adapter_open_clip.py.
"""

import os
import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
from models.pretrained import load_open_clip_to_device
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Offline mode for HuggingFace/open_clip (cache only, no network)
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OPENCLIP_OFFLINE", "1")

from models.radio_utils import (
    load_radio,
    get_summary_dim,
    ProjectionHead,
    RadioImageEncoder,
)

CUSTOM_TEMPLATES = {
    "OxfordPets": "a photo of a {}, a type of pet.",
    "oxfordflowers": "a photo of a {}, a type of flower.",
    "FGVCAircraft": "a photo of a {}, a type of aircraft.",
    "DescribableTextures": "{} texture.",
    "EuroSAT": "a centered satellite photo of {}.",
    "stanfordcars": "a photo of a {}, a type of car.",
    "Food101": "a photo of {}, a type of food.",
    "SUN397": "a photo of a {}.",
    "Caltech101": "a photo of a {}.",
    "UCF101": "a photo of a person doing {}.",
    "ImageNet": "a photo of a {}.",
    "ImageNetSketch": "a photo of a {}.",
    "ImageNetV2": "a photo of a {}.",
    "ImageNetA": "a photo of a {}.",
    "ImageNetR": "a photo of a {}.",
    "cifar100": "a photo of a {}.",
    "cifar10": "a photo of a {}.",
    "imagenet100": "a photo of a {}.",
    "cub": "a photo of a {}, a type of bird.",
}


def teacher_radio(args):
    """
    Build the teacher model with RADIO visual encoder.

    Args:
        args: Must contain:
            - classname: class names
            - dataset: dataset name
            - radio_version_teacher (optional): RADIO variant, default 'c-radio_v3-h'
            - radio_proj_hidden_teacher (optional): hidden dim, default 4096

    Returns:
        RadioTeacher instance on CUDA.
    """
    radio_version = getattr(args, "radio_version_teacher", "c-radio_v3-h")
    proj_hidden = getattr(args, "radio_proj_hidden_teacher", 4096)
    classnames = args.classname

    # 1. Load RADIO visual backbone (frozen)
    radio_model = load_radio(version=radio_version, device="cuda")
    radio_model.eval()
    summary_dim = get_summary_dim(radio_model)
    logging.info(f"RADIO teacher summary_dim={summary_dim}")

    # 2. Load OpenCLIP model to get text encoder (ViT-H-14 text dim = 1024)
    clip_model, _, _ = load_open_clip_to_device(
        model_name="ViT-H-14",
        pretrained="laion2B-s32B-b79K",
        cache_dir="./pretrained",
        device="cuda",
    )
    clip_model.eval()
    clip_model = clip_model.to("cuda", dtype=torch.float32)
    text_dim = clip_model.text_projection.shape[0]  # 1024 for ViT-H-14
    logging.info(f"OpenCLIP text dim={text_dim}")

    # 3. Build projection head
    projection = ProjectionHead(
        in_dim=summary_dim,
        out_dim=text_dim,
        hidden_dim=proj_hidden,
    )

    # 4. Build full model
    model = RadioTeacher(
        classnames=classnames,
        radio_model=radio_model,
        clip_model=clip_model,
        projection=projection,
    )

    # Initially freeze everything (projection will be trained in warmup)
    for param in model.parameters():
        param.requires_grad_(False)

    model.cuda()
    model.get_text_feature(args.dataset, classnames)
    return model


class RadioTeacher(nn.Module):
    """
    Teacher model: RADIO visual encoder + projection + OpenCLIP text encoder.

    Provides zero-shot pseudo-labels after warmup training of the projection
    on labeled data.
    """

    def __init__(self, classnames, radio_model, clip_model, projection):
        super().__init__()
        self.radio_model = radio_model
        self.clip_model = clip_model
        self.projection = projection

        self.image_encoder = RadioImageEncoder(radio_model, projection)
        self.dtype = next(clip_model.parameters()).dtype
        self.logit_scale = clip_model.logit_scale
        self.original_text_features = None

    def forward(self, image, clip_zs=False, return_feat=False):
        """
        Forward pass.

        Args:
            image: Input image tensor [B, C, H, W].
            clip_zs: If True, use the RADIO+projection path (trained/zero-shot).
                     This is the main path for pseudo-label generation.
                     If False, same behavior (for API compatibility).
            return_feat: If True, also return image features.

        Returns:
            logits or (logits, image_features).
        """
        # For RADIO teacher, clip_zs=True means "use the RADIO path"
        # (as opposed to raw OpenCLIP which we don't use)
        image_features = self.image_encoder(image.type(self.dtype))

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ self.original_text_features.T

        if return_feat:
            return logits, image_features
        return logits

    def get_image_feature(self, image):
        return self.image_encoder(image.type(self.dtype))

    def get_text_feature(self, dataset_name, classnames):
        """Pre-compute text features using OpenCLIP text encoder."""
        tokenizer = open_clip.get_tokenizer("ViT-H-14")

        if dataset_name == "imagenet100":
            temp = CUSTOM_TEMPLATES[dataset_name]
            prompts = [temp.format(c.replace("_", " ")) for c in classnames]
            prompts = torch.cat([tokenizer(p) for p in prompts])
            prompts = prompts.cuda()
            with torch.no_grad():
                original_text_features = self.clip_model.encode_text(prompts)
                original_text_features = original_text_features / original_text_features.norm(dim=-1, keepdim=True)
            logging.info(f"classnames={classnames}")
        else:
            all_sentence_features = []
            class_mapping = []

            for class_idx, (class_name, sentences) in enumerate(classnames.items()):
                sentences_token = tokenizer(sentences).cuda()
                with torch.no_grad():
                    sentence_features = self.clip_model.encode_text(sentences_token)
                    sentence_features = sentence_features / sentence_features.norm(dim=-1, keepdim=True)

                all_sentence_features.append(sentence_features)
                class_mapping.extend([class_idx] * len(sentences))

            all_sentence_features = torch.cat(all_sentence_features, dim=0)
            class_mapping = torch.tensor(class_mapping, device=sentences_token.device)

            num_classes = len(classnames)
            feature_dim = all_sentence_features.shape[1]
            class_features = torch.zeros((num_classes, feature_dim), device=sentences_token.device)

            for class_idx in range(num_classes):
                class_mask = (class_mapping == class_idx)
                class_sentence_features = all_sentence_features[class_mask]

                if class_sentence_features.shape[0] > 0:
                    class_features[class_idx] = class_sentence_features.mean(dim=0)
                    class_features[class_idx] = class_features[class_idx] / class_features[class_idx].norm(dim=-1, keepdim=True)

            original_text_features = class_features
            logging.info(f"classnames={list(classnames.keys())}")

        self.original_text_features = original_text_features

    def set_projection_trainable(self, trainable: bool = True):
        """Toggle projection head training mode."""
        for param in self.projection.parameters():
            param.requires_grad_(trainable)
        if trainable:
            self.projection.train()
        else:
            self.projection.eval()


def warmup_teacher_projection(
    teacher: RadioTeacher,
    labeled_loader,
    args,
    epochs: int = 10,
    lr: float = 1e-3,
):
    """
    Train the teacher's projection head on labeled (known-class) data.

    After warmup, the projection maps RADIO visual features to CLIP text space
    for known classes. Since CLIP text encoder can embed any class name, this
    mapping generalizes to novel classes for zero-shot pseudo-labeling.

    Args:
        teacher: RadioTeacher model.
        labeled_loader: DataLoader for labeled data.
        args: Training arguments (needs no_known, no_class, iteration).
        epochs: Number of warmup epochs.
        lr: Learning rate for projection training.

    Returns:
        float: Final training accuracy.
    """
    logging.info(f"Starting teacher projection warmup ({epochs} epochs)...")

    # Enable training for projection only
    teacher.set_projection_trainable(True)

    optimizer = AdamW(
        [p for p in teacher.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-5,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    teacher.train()
    for epoch in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, data_lbl in enumerate(labeled_loader):
            (inputs_l, inputs_l_w, _), targets_l, _ = data_lbl
            inputs_l = inputs_l.cuda()
            targets_l = targets_l.cuda()

            optimizer.zero_grad()

            # Only train on known classes (targets < no_known)
            known_mask = targets_l < (args.no_known if hasattr(args, 'no_known') else args.no_class)
            if not known_mask.any():
                continue

            # Forward through RADIO teacher
            logits = teacher(inputs_l, clip_zs=True)

            loss = F.cross_entropy(logits, targets_l)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == targets_l).sum().item()
            total += targets_l.size(0)

        scheduler.step()
        avg_loss = total_loss / max(1, (batch_idx + 1))
        acc = correct / max(1, total) * 100
        logging.info(f"  Teacher warmup epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}, acc={acc:.2f}%")

    # Freeze projection after warmup
    teacher.set_projection_trainable(False)
    teacher.eval()
    logging.info("Teacher projection warmup complete — projection frozen.")
    return acc


if __name__ == "__main__":
    import os
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["OPENCLIP_OFFLINE"] = "1"

    from datasets.cub import get_cub
    from torch.utils.data import DataLoader

    class Args:
        dataset = "cub"
        data_root = "/home/dell/ltl/Data/dataset/CUB/CUB_200_2011"
        lbl_percent = 50
        novel_percent = 50
        split_root = "random_splits"
        split_id = "44007"
        no_class = 200
        no_known = 100
        radio_version_teacher = "c-radio_v3-h"

    args = Args()
    args.ssl_indexes = f'{args.split_root}/{args.dataset}_{args.lbl_percent}_{args.novel_percent}_{args.split_id}.pkl'

    _, _, _, _, test_dataset, cnames = get_cub(args)
    args.classname = cnames

    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    print(f"Loading RADIO teacher model (version={args.radio_version_teacher})...")
    model = teacher_radio(args)
    model.eval()

    ground_truth = []
    pred_label = []

    with torch.no_grad():
        for idx, (image, label) in enumerate(test_loader):
            image = image.cuda()
            logits = model(image, clip_zs=True)
            preds = logits.argmax(dim=1)
            pred_label.append(preds)
            ground_truth.append(label)
            if idx % 10 == 0:
                print(f"  Batch {idx}/{len(test_loader)}")

    ground_truth = torch.cat(ground_truth, dim=0).cpu()
    pred_label = torch.cat(pred_label, dim=0).cpu()
    acc = (pred_label == ground_truth).float().mean()
    print(f"\nRADIO Teacher Accuracy (CUB, random projection, no warmup): {acc:.4f} ({acc*100:.2f}%)")
    print("Note: Low accuracy is expected — projection is randomly initialized and untrained.")
