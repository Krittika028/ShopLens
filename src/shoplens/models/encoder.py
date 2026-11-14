import timm
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """Backbone + optional linear projection, output is L2-normalized.

    embed_dim=None -> raw backbone features (baseline).
    embed_dim=256  -> adds a Linear projection head (used when fine-tuning).
    """

    def __init__(self, backbone: str = "resnet50", embed_dim=None, pretrained: bool = True):
        super().__init__()
        # num_classes=0 removes the classifier and returns pooled features
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features
        self.head = nn.Linear(feat_dim, embed_dim) if embed_dim else nn.Identity()
        self.out_dim = embed_dim or feat_dim

    def forward(self, x):
        return F.normalize(self.head(self.backbone(x)), dim=-1)
