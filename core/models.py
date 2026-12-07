"""Model exports and self-contained ResNet-50-IBN-a backbone builder.

ResNet-50-IBN-a implementation follows Pan et al. (ECCV 2018, XingangPan/IBN-Net,
MIT License) and is inlined here so inference and training require zero runtime
`torch.hub` GitHub repository fetches.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from core.vlm_wrappers import CLIPReIDWrapper, OpenAICLIPWrapper, SigLIP2Wrapper, _CLIPReIDVisual
from core.tta_adapters import AdaptableCLIPReID

_RESNET50_IBN_A_IMAGENET_URL = (
    "https://github.com/XingangPan/IBN-Net/releases/download/v1.0/resnet50_ibn_a-d9d0bb7b.pth"
)


class IBN(nn.Module):
    """Instance-Batch Normalization (half IN, half BN) from IBN-Net (ECCV 2018)."""

    def __init__(self, planes: int, ratio: float = 0.5):
        super().__init__()
        self.half = int(planes * ratio)
        self.IN = nn.InstanceNorm2d(self.half, affine=True)
        self.BN = nn.BatchNorm2d(planes - self.half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        split = torch.split(x, self.half, 1)
        out1 = self.IN(split[0].contiguous())
        out2 = self.BN(split[1].contiguous())
        return torch.cat((out1, out2), 1)


class Bottleneck_IBN(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, ibn: str | None = None, stride: int = 1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = IBN(planes) if ibn == "a" else nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.IN = nn.InstanceNorm2d(planes * 4, affine=True) if ibn == "b" else None
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out = out + residual
        if self.IN is not None:
            out = self.IN(out)
        return self.relu(out)


class ResNet_IBN(nn.Module):
    """Self-contained ResNet-IBN matching XingangPan/IBN-Net state_dict keys exactly."""

    def __init__(self, block=Bottleneck_IBN, layers=(3, 4, 6, 3), ibn_cfg=("a", "a", "a", None), num_classes: int = 1000):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.InstanceNorm2d(64, affine=True) if ibn_cfg[0] == "b" else nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0], ibn=ibn_cfg[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, ibn=ibn_cfg[1])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, ibn=ibn_cfg[2])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, ibn=ibn_cfg[3])
        self.avgpool = nn.AvgPool2d(7)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1, ibn: str | None = None) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, None if ibn == "b" else ibn, stride, downsample)]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, None if (ibn == "b" and i < blocks - 1) else ibn))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


def build_resnet50_ibn_a(pretrained: bool = False) -> ResNet_IBN:
    """Build ResNet-50-IBN-a locally with zero runtime torch.hub GitHub repo fetches."""
    model = ResNet_IBN(block=Bottleneck_IBN, layers=(3, 4, 6, 3), ibn_cfg=("a", "a", "a", None))
    if pretrained:
        state_dict = torch.hub.load_state_dict_from_url(_RESNET50_IBN_A_IMAGENET_URL, map_location="cpu")
        model.load_state_dict(state_dict)
    return model


__all__ = [
    "CLIPReIDWrapper",
    "OpenAICLIPWrapper",
    "SigLIP2Wrapper",
    "_CLIPReIDVisual",
    "AdaptableCLIPReID",
    "IBN",
    "Bottleneck_IBN",
    "ResNet_IBN",
    "build_resnet50_ibn_a",
]
