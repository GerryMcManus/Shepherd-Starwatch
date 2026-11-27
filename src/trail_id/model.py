"""A small U-Net for learning binary segmentation. Outputs logits, not probabilities."""
import torch
from torch import nn
from torch.nn import functional as F


def block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.ReLU(),
    )


class TinyUNet(nn.Module):
    def __init__(self, width: int = 8):
        super().__init__()
        self.enc1 = block(1, width)
        self.enc2 = block(width, width * 2)
        self.middle = block(width * 2, width * 4)
        self.dec2 = block(width * 6, width * 2)
        self.dec1 = block(width * 3, width)
        self.output = nn.Conv2d(width, 1, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(image)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        middle = self.middle(F.max_pool2d(e2, 2))
        up2 = F.interpolate(middle, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([up2, e2], dim=1))
        up1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(self.dec1(torch.cat([up1, e1], dim=1)))


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE plus soft Dice: avoid judging sparse trails by background accuracy."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prediction = logits.sigmoid()
    axes = (1, 2, 3)
    intersection = (prediction * target).sum(dim=axes)
    denominator = prediction.sum(dim=axes) + target.sum(dim=axes)
    dice = (2 * intersection + 1e-6) / (denominator + 1e-6)
    return bce + (1 - dice).mean()
