"""Zero-shot CLIP ViT-B/16 as a classifier f0 for the TTA menu (ARCH=clip_b16).

The image tower and projection of CLIP (Radford et al., 2021) are followed by a fixed
linear head whose rows are the normalised text embeddings of "a photo of a {class}."
times CLIP's logit scale, so that logits = scale * cos(image, text) as in zero-shot
CLIP. The head has no bias. Inputs arrive with the ImageNet normalisation used by the
build scripts (resize 256, centre crop 224) and are renormalised with CLIP's mean and
standard deviation inside forward(). The model has no BatchNorm, so tta_modern.py
adapts the LayerNorm parameters of the image tower; head() finds the text head as
net.head, and the AETTA dropout sites are the encoder blocks (net.blocks).

Weights: the Hugging Face checkpoint openai/clip-vit-base-patch16 (main branch) in a
local directory ($CLIP_B16) holding config.json, pytorch_model.bin (or model.safetensors)
and the tokenizer files (vocab.json, merges.txt, tokenizer_config.json,
special_tokens_map.json). The model is built from config.json with transformers and the
weights are loaded with torch.load(weights_only=True) (or safetensors); every weight must
match except position-id buffers. No remote code.
"""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TEMPLATE = "a photo of a {}."
IN_MEAN, IN_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]


class ZeroShotCLIP(nn.Module):
    def __init__(self, vision, proj, text_head):
        super().__init__()
        self.vision, self.proj = vision, proj
        self.head = nn.Linear(text_head.shape[1], text_head.shape[0], bias=False)
        with torch.no_grad():
            self.head.weight.copy_(text_head)
        a = torch.tensor(IN_STD) / torch.tensor(CLIP_STD)
        b = (torch.tensor(IN_MEAN) - torch.tensor(CLIP_MEAN)) / torch.tensor(CLIP_STD)
        self.register_buffer("scale_in", a[None, :, None, None])
        self.register_buffer("shift_in", b[None, :, None, None])

    @property
    def blocks(self):
        return self.vision.encoder.layers

    def forward(self, x):
        x = x * self.scale_in + self.shift_in
        pooled = self.vision(pixel_values=x).pooler_output
        return self.head(F.normalize(self.proj(pooled), dim=-1))


def text_head(model, tok, classnames, bs=256):
    """Normalised text embeddings of the prompts times the logit scale, one row per class."""
    rows = []
    with torch.no_grad():
        for i in range(0, len(classnames), bs):
            t = tok([TEMPLATE.format(c) for c in classnames[i:i + bs]], padding=True, return_tensors="pt")
            pooled = model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output
            rows.append(F.normalize(model.text_projection(pooled), dim=-1))
    return torch.cat(rows) * model.logit_scale.exp()


def clip_b16(classnames, model_dir=None):
    from transformers import CLIPTokenizer
    model_dir = Path(model_dir or os.environ["CLIP_B16"])
    tok = CLIPTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    return from_model(load_model(model_dir), tok, classnames)


def load_model(model_dir):
    from transformers import CLIPConfig, CLIPModel
    model = CLIPModel(CLIPConfig.from_pretrained(str(model_dir), local_files_only=True))
    st = Path(model_dir) / "model.safetensors"
    if st.exists():
        from safetensors.torch import load_file
        sd = load_file(str(st))
    else:
        sd = torch.load(Path(model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in list(missing) + list(unexpected) if not k.endswith("position_ids")]
    if bad:
        raise ValueError(f"CLIP weights do not match the config: {bad[:5]}")
    return model.eval()


def from_model(model, tok, classnames):
    model = model.float().eval()
    net = ZeroShotCLIP(model.vision_model, model.visual_projection, text_head(model, tok, classnames))
    return net.eval()


def imagenet_classnames():
    """The 1000 ImageNet class names in class-index order, one per line: $IMAGENET_CLASSNAMES,
    else imagenet_classnames.txt next to this file (the category list of torchvision 0.20.0,
    torchvision/models/_meta.py), else the list bundled with an installed torchvision."""
    path = os.environ.get("IMAGENET_CLASSNAMES")
    if not path and (Path(__file__).resolve().parent / "imagenet_classnames.txt").is_file():
        path = str(Path(__file__).resolve().parent / "imagenet_classnames.txt")
    if path:
        names = [s.strip() for s in open(path, encoding="utf-8") if s.strip()]
    else:
        from torchvision.models import ResNet50_Weights
        names = list(ResNet50_Weights.IMAGENET1K_V1.meta["categories"])
    if len(names) != 1000:
        raise ValueError(f"expected 1000 ImageNet class names, found {len(names)}")
    return names


def readable(folder_name):
    return folder_name.replace("_", " ")


def check(net, n_classes):
    """Shape check on random input."""
    with torch.no_grad():
        out = net(torch.tensor(np.random.default_rng(0).standard_normal((2, 3, 224, 224)), dtype=torch.float32))
    if out.shape != (2, n_classes):
        raise ValueError(f"CLIP head gives {tuple(out.shape)}")
