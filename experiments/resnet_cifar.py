"""ResNet-20 for CIFAR-10. Parameter names match the public
pytorch-cifar-models checkpoints, so they load with strict=True.
"""
from pathlib import Path

import torch
import torch.nn as nn


def conv3x3(i, o, s=1):
    return nn.Conv2d(i, o, 3, s, 1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, i, o, s=1, down=None):
        super().__init__()
        self.conv1, self.bn1 = conv3x3(i, o, s), nn.BatchNorm2d(o)
        self.relu = nn.ReLU(inplace=True)
        self.conv2, self.bn2 = conv3x3(o, o), nn.BatchNorm2d(o)
        self.downsample = down

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + idt)


class CifarResNet(nn.Module):
    def __init__(self, layers=(3, 3, 3), num_classes=10):
        super().__init__()
        self.inplanes = 16
        self.conv1, self.bn1 = conv3x3(3, 16), nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make(16, layers[0], 1)
        self.layer2 = self._make(32, layers[1], 2)
        self.layer3 = self._make(64, layers[2], 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def _make(self, planes, n, stride):
        down = None
        if stride != 1 or self.inplanes != planes:
            down = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                                 nn.BatchNorm2d(planes))
        blocks = [BasicBlock(self.inplanes, planes, stride, down)]
        self.inplanes = planes
        blocks += [BasicBlock(planes, planes) for _ in range(1, n)]
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(torch.flatten(self.avgpool(x), 1))


def resnet20(weights: Path) -> CifarResNet:
    net = CifarResNet()
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=True)
    return net.eval()


def cifar_resnet(weights: Path, depth: int = 20, num_classes: int = 10) -> CifarResNet:
    """ResNet-20/32/44/56 for CIFAR-10 or CIFAR-100 (pytorch-cifar-models parameter names)."""
    n = (depth - 2) // 6
    net = CifarResNet((n, n, n), num_classes)
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=True)
    return net.eval()
