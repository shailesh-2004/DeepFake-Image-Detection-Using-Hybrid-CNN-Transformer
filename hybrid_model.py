import torch
import torch.nn as nn
import timm

class HybridCNNTransformer(nn.Module):
    def __init__(self, num_classes=2, d_model=256, nhead=8, num_layers=2, pretrained=True, freeze_backbone=True):
        super(HybridCNNTransformer, self).__init__()

        # 1️⃣ EfficientNet backbone
        self.backbone = timm.create_model('efficientnet_b0', pretrained=pretrained, features_only=True)
        self.back_idx = -1  # last feature map
        c_out = self.backbone.feature_info[self.back_idx]['num_chs']

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # 2️⃣ Project CNN output to d_model
        self.proj = nn.Conv2d(c_out, d_model, kernel_size=1)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # 3️⃣ Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, dropout=0.1, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 4️⃣ Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(d_model // 2, num_classes)
        )

    def forward(self, x):
        # CNN feature extraction
        feats = self.backbone(x)[self.back_idx]  # (B, C, H, W)
        feats = self.proj(feats)                 # (B, d_model, H, W)

        B, D, H, W = feats.shape
        seq = feats.flatten(2).permute(0, 2, 1)  # (B, N, D)
        cls_token = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls_token, seq], dim=1) # (B, N+1, D)
        seq = seq.permute(1, 0, 2)               # (S, B, D)

        out = self.transformer(seq)              # (S, B, D)
        cls_out = out[0]                         # (B, D)
        logits = self.head(cls_out)              # (B, num_classes)
        return logits
