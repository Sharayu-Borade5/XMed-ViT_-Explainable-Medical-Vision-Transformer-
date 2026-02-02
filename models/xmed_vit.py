import torch.nn as nn
from models.vit import PatchEmbedding, ViT
from models.classifier import Classifier

class XMedViT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.patch = PatchEmbedding(cfg["patch_size"], cfg["embed_dim"])
        self.vit = ViT(cfg["embed_dim"], cfg["num_heads"], cfg["num_layers"])
        self.classifier = Classifier(cfg["embed_dim"], cfg["num_classes"])
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, x):
        x = self.patch(x)
        x = self.vit(x)
        x = self.dropout(x)
        return self.classifier(x)
