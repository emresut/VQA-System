import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class TemporalAttentionModel(nn.Module):
    def __init__(self, num_classes=4, pretrained_backbone=True, feat_dim=512):
        super().__init__()

        base_model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained_backbone else None
        )
        base_model.fc = nn.Identity()
        self.feature_extractor = base_model

        self.feat_dim = feat_dim

        self.attn_w = nn.Linear(self.feat_dim, 128)
        self.attn_v = nn.Linear(128, 1)

        self.classifier = nn.Linear(self.feat_dim, num_classes)

    def _extract_frame_feats(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        x_flat = x.view(B * T, C, H, W)
        feats = self.feature_extractor(x_flat)
        feats = feats.view(B, T, self.feat_dim)
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self._extract_frame_feats(x)
        a = torch.tanh(self.attn_w(feats))
        scores = self.attn_v(a).squeeze(-1)
        weights = F.softmax(scores, dim=1)
        attended = torch.einsum("bt,btd->bd", weights, feats)
        logits = self.classifier(attended)
        return logits

    def forward_with_attention(self, x: torch.Tensor):
        feats = self._extract_frame_feats(x)
        a = torch.tanh(self.attn_w(feats))
        scores = self.attn_v(a).squeeze(-1)
        weights = F.softmax(scores, dim=1)

        attended = torch.einsum("bt,btd->bd", weights, feats)
        logits = self.classifier(attended)

        B, T, D = feats.shape
        per_frame_logits = self.classifier(
            feats.view(B * T, D)
        ).view(B, T, -1)
        per_frame_probs = torch.sigmoid(per_frame_logits)

        return logits, per_frame_probs, weights