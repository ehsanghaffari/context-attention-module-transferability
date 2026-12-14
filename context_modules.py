from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(channels: int) -> nn.Module:
    # GroupNorm is stable for small batch sizes and identical across all hosts.
    groups = min(32, channels)
    while channels % groups != 0 or (channels // groups < 2 and groups > 1):
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        dilation: int = 1,
        groups: int = 1,
        activation: bool = True,
    ):
        padding = dilation * (kernel_size // 2)
        layers = [
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            _norm(out_ch),
        ]
        if activation:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class IdentityContext(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class ASPPContext(nn.Module):
    def __init__(self, channels: int, rates=(1, 2, 4)):
        super().__init__()
        branch = max(32, channels // 4)
        self.b0 = ConvNormAct(channels, branch, kernel_size=1)
        self.branches = nn.ModuleList(
            [ConvNormAct(channels, branch, kernel_size=3, dilation=r) for r in rates]
        )
        self.pool_conv = ConvNormAct(channels, branch, kernel_size=1)
        n = 2 + len(rates)
        self.project = nn.Sequential(
            nn.Conv2d(branch * n, channels, kernel_size=1, bias=False),
            _norm(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        pooled = F.adaptive_avg_pool2d(x, 1)
        pooled = self.pool_conv(pooled)
        pooled = F.interpolate(pooled, size=(h, w), mode="bilinear", align_corners=False)
        feats = [self.b0(x)] + [b(x) for b in self.branches] + [pooled]
        return self.project(torch.cat(feats, dim=1))


class PPMContext(nn.Module):
    def __init__(self, channels: int, bins=(1, 2, 3, 6)):
        super().__init__()
        branch = max(32, channels // len(bins))
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(bin_size),
                    ConvNormAct(channels, branch, kernel_size=1),
                )
                for bin_size in bins
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels + branch * len(bins), channels, kernel_size=1, bias=False),
            _norm(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        feats = [x]
        for stage in self.stages:
            y = stage(x)
            y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
            feats.append(y)
        return self.fuse(torch.cat(feats, dim=1))


class StripPoolingContext(nn.Module):
    """Horizontal/vertical strip pooling for elongated spatial context."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(32, channels // 4)
        self.pre = ConvNormAct(channels, hidden, kernel_size=1)
        self.h_conv = nn.Sequential(nn.Conv2d(hidden, hidden, (1,3), padding=(0,1), bias=False), _norm(hidden), nn.ReLU(inplace=True))
        self.w_conv = nn.Sequential(nn.Conv2d(hidden, hidden, (3,1), padding=(1,0), bias=False), _norm(hidden), nn.ReLU(inplace=True))
        self.mix = nn.Sequential(
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            _norm(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pre(x)
        h, w = z.shape[-2:]
        zh = F.adaptive_avg_pool2d(z, (1, w))
        zw = F.adaptive_avg_pool2d(z, (h, 1))
        zh = self.h_conv(zh)
        zw = self.w_conv(zw)
        zh = F.interpolate(zh, size=(h, w), mode="bilinear", align_corners=False)
        zw = F.interpolate(zw, size=(h, w), mode="bilinear", align_corners=False)
        gate = torch.sigmoid(self.mix(F.relu(zh + zw, inplace=True)))
        return x * (1.0 + gate)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAMContext(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.ca(x)
        return x * self.sa(x)


class HSigmoid(nn.Module):
    def forward(self, x):
        return F.relu6(x + 3.0, inplace=True) / 6.0


class HSwish(nn.Module):
    def __init__(self):
        super().__init__()
        self.hsig = HSigmoid()

    def forward(self, x):
        return x * self.hsig(x)


class CoordAttentionContext(nn.Module):
    def __init__(self, channels: int, reduction: int = 32):
        super().__init__()
        mip = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = HSwish()
        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        n, c, h, w = x.size()
        x_h = torch.mean(x, dim=3, keepdim=True)
        x_w = torch.mean(x, dim=2, keepdim=True).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))
        return identity * a_h * a_w


class GlobalContextBlock(nn.Module):
    """GCNet-style attention pooling plus additive channel transform."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mask = nn.Conv2d(channels, 1, kernel_size=1)
        self.transform = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.LayerNorm([hidden, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        weights = self.mask(x).reshape(n, 1, h * w)
        weights = torch.softmax(weights, dim=-1)
        feats = x.reshape(n, c, h * w)
        context = torch.bmm(feats, weights.transpose(1, 2)).reshape(n, c, 1, 1)
        return x + self.transform(context)


class ResidualConvContext(nn.Module):
    """Conventional local bottleneck: 1x1 reduction, dense 3x3, 1x1 expansion."""
    def __init__(self, channels: int):
        super().__init__()
        hidden = max(32, channels // 4)
        self.block = nn.Sequential(
            ConvNormAct(channels, hidden, kernel_size=1),
            ConvNormAct(hidden, hidden, kernel_size=3),
            ConvNormAct(hidden, channels, kernel_size=1, activation=False),
        )

    def forward(self, x):
        return x + self.block(x)


MODULE_NAMES = ("identity", "aspp", "ppm", "strip", "cbam", "coordatt", "gc", "residual_conv")


def build_context_module(name: str, channels: int) -> nn.Module:
    table = {
        "identity": IdentityContext, "aspp": ASPPContext, "ppm": PPMContext,
        "strip": StripPoolingContext, "cbam": CBAMContext, "coordatt": CoordAttentionContext,
        "gc": GlobalContextBlock, "residual_conv": ResidualConvContext,
    }
    if name not in table:
        raise ValueError(f"Unknown module: {name}")
    return IdentityContext() if name == "identity" else table[name](channels)
