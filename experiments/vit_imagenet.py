"""ViT-B/16 for ImageNet with parameter names matching the torchvision checkpoints
(vit_b_16, IMAGENET1K_V1), so that their state dicts load with strict=True
(weights_only=True or safetensors) without importing torchvision.

The forward pass follows torchvision's VisionTransformer: 16 x 16 patch
embedding, class token, learned position embedding, pre-norm encoder blocks
(LayerNorm eps 1e-6, multi-head self-attention, GELU MLP), final LayerNorm and
a linear head on the class token. Dropout rates are 0, as in the checkpoint.
Older checkpoints name the MLP layers linear_1 / linear_2; they are renamed on
loading.
"""
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn


class EncoderBlock(nn.Module):
    def __init__(self, dim, heads, mlp_dim):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim, eps=1e-6)
        self.self_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln_2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(0.0),
                                 nn.Linear(mlp_dim, dim), nn.Dropout(0.0))

    def forward(self, x):
        y = self.ln_1(x)
        y, _ = self.self_attention(y, y, y, need_weights=False)
        x = x + y
        return x + self.mlp(self.ln_2(x))


class Encoder(nn.Module):
    def __init__(self, seq_len, depth, dim, heads, mlp_dim):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, dim))
        self.layers = nn.Sequential(OrderedDict(
            (f"encoder_layer_{i}", EncoderBlock(dim, heads, mlp_dim)) for i in range(depth)))
        self.ln = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        return self.ln(self.layers(x + self.pos_embedding))


class ViT(nn.Module):
    def __init__(self, image_size=224, patch=16, depth=12, dim=768, heads=12, mlp_dim=3072, num_classes=1000):
        super().__init__()
        self.patch = patch
        self.conv_proj = nn.Conv2d(3, dim, patch, patch)
        self.class_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.encoder = Encoder((image_size // patch) ** 2 + 1, depth, dim, heads, mlp_dim)
        self.heads = nn.Sequential(OrderedDict(head=nn.Linear(dim, num_classes)))

    def forward(self, x):
        x = self.conv_proj(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.class_token.expand(x.shape[0], -1, -1), x], 1)
        return self.heads(self.encoder(x)[:, 0])


def vit_b16(weights: Path) -> ViT:
    net = ViT()
    weights = Path(weights)
    if weights.suffix == ".safetensors":
        from safetensors.torch import load_file
        sd = load_file(str(weights))
    else:
        sd = torch.load(weights, map_location="cpu", weights_only=True)
    sd = {k.replace("mlp.linear_1.", "mlp.0.").replace("mlp.linear_2.", "mlp.3."): v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)
    return net
