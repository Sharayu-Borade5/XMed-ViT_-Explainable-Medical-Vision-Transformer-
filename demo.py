import torch
from models.xmed_vit import XMedViT

cfg = {
    "patch_size": 16,
    "embed_dim": 768,
    "num_heads": 12,
    "num_layers": 8,
    "num_classes": 2,
    "dropout": 0.1
}

model = XMedViT(cfg)
x = torch.randn(1, 3, 224, 224)
print("Prediction:", model(x))
