import torch
import torch.nn as nn
import torch.nn.functional as F

from minerva_weakly.models.backbone.dinov2 import DINOv2
from minerva_weakly.models.util.blocks import FeatureFusionBlock, _make_scratch

# DPT feature config per backbone size
DPT_CONFIGS = {
    "small": {"features": 64, "out_channels": [48, 96, 192, 384]},
    "base": {"features": 128, "out_channels": [96, 192, 384, 768]},
    "large": {"features": 256, "out_channels": [256, 512, 1024, 1024]},
    "giant": {"features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}

INTERMEDIATE_LAYER_IDX = {
    "small": [2, 5, 8, 11],
    "base": [2, 5, 8, 11],
    "large": [4, 11, 17, 23],
    "giant": [9, 19, 29, 39],
}


def _make_fusion_block(features: int, use_bn: bool) -> FeatureFusionBlock:
    return FeatureFusionBlock(
        features,
        nn.ReLU(False),
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=True,
    )


class DPTHead(nn.Module):
    """Dense Prediction Transformer head.

    Projects four intermediate ViT feature maps to multi-scale outputs and
    fuses them bottom-up via ``FeatureFusionBlock``.
    """

    def __init__(
        self,
        nclass: int,
        in_channels: int,
        features: int = 256,
        use_bn: bool = False,
        out_channels: list = None,
    ):
        super().__init__()
        if out_channels is None:
            out_channels = [256, 512, 1024, 1024]

        self.projects = nn.ModuleList(
            [
                nn.Conv2d(in_channels, out_channel, kernel_size=1, stride=1, padding=0)
                for out_channel in out_channels
            ]
        )

        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(
                    out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0
                ),
                nn.ConvTranspose2d(
                    out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0
                ),
                nn.Identity(),
                nn.Conv2d(
                    out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1
                ),
            ]
        )

        self.scratch = _make_scratch(out_channels, features, groups=1, expand=False)
        self.scratch.stem_transpose = None

        self.scratch.refinenet1 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)

        self.scratch.output_conv = nn.Sequential(
            nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(features, nclass, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, out_features, patch_h: int, patch_w: int):
        out = []
        for i, x in enumerate(out_features):
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], patch_h, patch_w)
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            out.append(x)

        layer_1, layer_2, layer_3, layer_4 = out

        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)

        return self.scratch.output_conv(path_1)


class DPT(nn.Module):
    """DINOv2 ViT + DPT head for dense prediction.

    Parameters
    ----------
    encoder_size : {'small', 'base', 'large', 'giant'}
        DINOv2 backbone size.
    nclass : int
        Number of output classes.
    features : int
        DPT intermediate feature dimension. Defaults are set per encoder_size
        via ``DPT_CONFIGS`` if not provided.
    out_channels : list of int
        Per-scale projection output widths. Defaults via ``DPT_CONFIGS``.
    use_bn : bool
        Use batch norm inside FeatureFusionBlocks.
    pretrained_backbone : str, optional
        Path to a ``.pth`` state dict to load into the backbone after init.
    lock_backbone : bool
        Freeze backbone parameters after (optionally) loading pretrained weights.
    """

    def __init__(
        self,
        encoder_size: str = "base",
        nclass: int = 21,
        features: int = None,
        out_channels: list = None,
        use_bn: bool = False,
        pretrained_backbone: str = None,
        lock_backbone: bool = False,
    ):
        super().__init__()

        cfg = DPT_CONFIGS[encoder_size]
        features = features or cfg["features"]
        out_channels = out_channels or cfg["out_channels"]

        self.encoder_size = encoder_size
        self.backbone = DINOv2(model_name=encoder_size)
        self.head = DPTHead(
            nclass, self.backbone.embed_dim, features, use_bn, out_channels
        )

        self._intermediate_layer_idx = INTERMEDIATE_LAYER_IDX[encoder_size]
        self._binomial = torch.distributions.binomial.Binomial(probs=0.5)

        if pretrained_backbone is not None:
            self.load_backbone(pretrained_backbone)

        if lock_backbone:
            self.lock_backbone()

    def load_backbone(self, path: str) -> None:
        """Load backbone weights from a ``.pth`` state dict."""
        state_dict = torch.load(path, map_location="cpu")
        self.backbone.load_state_dict(state_dict)

    def lock_backbone(self) -> None:
        """Freeze all backbone parameters."""
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor, comp_drop: bool = False) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor  [B, 3, H, W]
        comp_drop : bool
            If True, apply Complementary Dropout to the ViT features. The
            batch must contain an even number of samples (two paired views
            concatenated: ``torch.cat([img_s1, img_s2])``). Each of the two
            halves receives complementary channel dropout masks — channels
            dropped in view 1 are kept in view 2 and vice versa, forcing
            each view to rely on disjoint feature subsets.
        """
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14

        features = self.backbone.get_intermediate_layers(
            x, self._intermediate_layer_idx
        )

        if comp_drop:
            bs, dim = features[0].shape[0], features[0].shape[-1]

            # Complementary masks for the two halves of the batch
            dropout_mask1 = self._binomial.sample((bs // 2, dim)).to(x.device) * 2.0
            dropout_mask2 = 2.0 - dropout_mask1

            # Keep a random subset of samples unmasked (they receive identity mask)
            dropout_prob = 0.5
            num_kept = int(bs // 2 * (1 - dropout_prob))
            kept_indexes = torch.randperm(bs // 2)[:num_kept]
            dropout_mask1[kept_indexes] = 1.0
            dropout_mask2[kept_indexes] = 1.0

            dropout_mask = torch.cat((dropout_mask1, dropout_mask2))
            features = [f * dropout_mask.unsqueeze(1) for f in features]

        out = self.head(features, patch_h, patch_w)
        return F.interpolate(
            out, (patch_h * 14, patch_w * 14), mode="bilinear", align_corners=True
        )
