"""
Student model with RADIO visual encoder and CLIP text encoder.

Architecture:
    RADIO (frozen) → Projection MLP (trainable) → CLIP text space → classification

Replaces the CLIP ViT-B/16 + AdaptFormer architecture from adapter_openai.py.
The CLIP text encoder is retained for computing class text prototypes.
"""

import logging
import torch
import torch.nn as nn
from models.clip import clip
from models.clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from models.radio_utils import (
    load_radio,
    get_summary_dim,
    ProjectionHead,
    RadioImageEncoder,
)

_tokenizer = _Tokenizer()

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


def load_clip_text_encoder_to_cpu(backbone_name: str = "ViT-B/16"):
    """Load CLIP model to get the text encoder only."""
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url, root="./pretrained")
    logging.info(f"Loading CLIP text encoder from {model_path}")
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model = clip.build_model(state_dict or model.state_dict())
    return model


def adapter_radio(args):
    """
    Build the student model with RADIO visual encoder.

    Args:
        args: Must contain:
            - classname: class names (list or dict)
            - dataset: dataset name
            - radio_version_student (optional): RADIO variant, default 'c-radio_v3-b'
            - radio_proj_hidden (optional): hidden dim for projection MLP

    Returns:
        CLIPRadioAdapter instance on CUDA.
    """
    radio_version = getattr(args, "radio_version_student", "c-radio_v3-b")
    proj_hidden = getattr(args, "radio_proj_hidden", 2048)
    classnames = args.classname

    # 1. Load RADIO visual backbone (frozen)
    radio_model = load_radio(version=radio_version, device="cuda")
    radio_model.eval()
    summary_dim = get_summary_dim(radio_model)
    logging.info(f"RADIO student summary_dim={summary_dim}")

    # 2. Load CLIP text encoder (we use ViT-B/16's text transformer, output=512)
    clip_model = load_clip_text_encoder_to_cpu("ViT-B/16")
    clip_model.float()
    text_dim = clip_model.text_projection.shape[0]  # typically 512
    logging.info(f"CLIP text dim={text_dim}")

    # 3. Build projection head: RADIO summary → CLIP text space
    projection = ProjectionHead(
        in_dim=summary_dim,
        out_dim=text_dim,
        hidden_dim=proj_hidden,
    )

    # 4. Build full model
    model = CLIPRadioAdapter(
        classnames=classnames,
        radio_model=radio_model,
        clip_model=clip_model,
        projection=projection,
    )

    # 5. Freeze all except projection
    for name, param in model.named_parameters():
        if "projection" in name:
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)

    model.cuda()
    model.get_text_feature(args.dataset, classnames)
    return model


class CLIPRadioAdapter(nn.Module):
    """
    Student model: RADIO visual encoder + trainable projection + CLIP text encoder.

    Analogous to CLIPAdapter in adapter_openai.py but uses RADIO instead of
    CLIP ViT-B/16 with AdaptFormer adapters.
    """

    def __init__(self, classnames, radio_model, clip_model, projection):
        super().__init__()
        self.radio_model = radio_model
        self.clip_model = clip_model
        self.projection = projection

        self.image_encoder = RadioImageEncoder(radio_model, projection)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.original_text_features = None

    def forward(self, image, clip_zs=False, return_feat=False):
        """
        Forward pass.

        Args:
            image: Input image tensor [B, C, H, W].
            clip_zs: If True, use raw CLIP zero-shot (for comparison).
                     Requires CLIP visual encoder to be accessible.
            return_feat: If True, also return image features.

        Returns:
            logits or (logits, image_features).
        """
        if clip_zs:
            # Use raw CLIP for zero-shot reference (CLIP visual + text)
            image_features = self.clip_model.encode_image(image.type(self.dtype))
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = image_features @ self.original_text_features.T
        else:
            image_features = self.image_encoder(image.type(self.dtype))
            logit_scale = self.logit_scale.exp()
            logits = logit_scale * image_features @ self.original_text_features.t()

        if return_feat:
            return logits, image_features
        return logits

    def get_image_feature(self, image):
        """Extract projected image features."""
        return self.image_encoder(image.type(self.dtype))

    def get_text_feature(self, dataset_name, classnames):
        """
        Pre-compute class text features using CLIP text encoder.
        Same logic as adapter_openai.py.
        """
        if dataset_name == "imagenet100":
            temp = CUSTOM_TEMPLATES[dataset_name]
            prompts = [temp.format(c.replace("_", " ")) for c in classnames]
            prompts = torch.cat([clip.tokenize(p) for p in prompts])
            prompts = prompts.cuda()
            with torch.no_grad():
                original_text_features = self.clip_model.encode_text(prompts)
                original_text_features = original_text_features / original_text_features.norm(dim=-1, keepdim=True)
            logging.info(f"classnames={classnames}")
        else:
            all_sentence_features = []
            class_mapping = []

            for class_idx, (class_name, sentences) in enumerate(classnames.items()):
                sentence_tokens = clip.tokenize(sentences).cuda()
                with torch.no_grad():
                    sentence_features = self.clip_model.encode_text(sentence_tokens)
                    sentence_features = sentence_features / sentence_features.norm(dim=-1, keepdim=True)

                all_sentence_features.append(sentence_features)
                class_mapping.extend([class_idx] * len(sentences))

            all_sentence_features = torch.cat(all_sentence_features, dim=0)
            class_mapping = torch.tensor(class_mapping, device=sentence_tokens.device)

            num_classes = len(classnames)
            feature_dim = all_sentence_features.shape[1]
            class_features = torch.zeros((num_classes, feature_dim), device=sentence_tokens.device)

            for class_idx in range(num_classes):
                class_mask = (class_mapping == class_idx)
                class_sentence_features = all_sentence_features[class_mask]

                if class_sentence_features.shape[0] > 0:
                    class_features[class_idx] = class_sentence_features.mean(dim=0)
                    class_features[class_idx] = class_features[class_idx] / class_features[class_idx].norm(dim=-1, keepdim=True)

            original_text_features = class_features
            logging.info(f"classnames={list(classnames.keys())}")

        self.original_text_features = original_text_features


if __name__ == "__main__":
    import os
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    from datasets.cub import get_cub
    from torch.utils.data import DataLoader
    from torchvision import transforms

    # --- Test on CUB dataset ---
    class Args:
        dataset = "cub"
        data_root = "/home/dell/ltl/Data/dataset/CUB/CUB_200_2011"
        lbl_percent = 50
        novel_percent = 50
        split_root = "random_splits"
        split_id = "44007"
        no_class = 200
        no_known = 100
        radio_version_student = "c-radio_v3-b"

    args = Args()
    args.ssl_indexes = f'{args.split_root}/{args.dataset}_{args.lbl_percent}_{args.novel_percent}_{args.split_id}.pkl'

    # Use get_cub to obtain test dataset and hierarchical classnames
    _, _, _, _, test_dataset, cnames = get_cub(args)
    args.classname = cnames

    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    print(f"Loading RADIO student model (version={args.radio_version_student})...")
    model = adapter_radio(args)
    model.eval()

    ground_truth = []
    pred_label = []

    with torch.no_grad():
        for idx, (image, label) in enumerate(test_loader):
            image = image.cuda()
            logits = model(image, clip_zs=False)
            preds = logits.argmax(dim=1)
            pred_label.append(preds)
            ground_truth.append(label)
            if idx % 10 == 0:
                print(f"  Batch {idx}/{len(test_loader)}")

    ground_truth = torch.cat(ground_truth, dim=0).cpu()
    pred_label = torch.cat(pred_label, dim=0).cpu()
    acc = (pred_label == ground_truth).float().mean()
    print(f"\nRADIO Student Accuracy (CUB, projection only, no training): {acc:.4f} ({acc*100:.2f}%)")
    print("Note: Low accuracy is expected — projection is randomly initialized and untrained.")
