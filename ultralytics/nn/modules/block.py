# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Block modules."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.utils.torch_utils import fuse_conv_and_bn

from .conv import Conv, DWConv, DirectionalConv, GhostConv, LightConv, RepConv, autopad
from .transformer import TransformerBlock

__all__ = (
    "C1",
    "C2",
    "C2PSA",
    "C3",
    "C3TR",
    "CIB",
    "DFL",
    "ELAN1",
    "PSA",
    "SPP",
    "SPPELAN",
    "SPPF",
    "AConv",
    "ADown",
    "Attention",
    "BNContrastiveHead",
    "Bottleneck",
    "BottleneckSobel",
    "BottleneckCSP",
    "C2f",
    "C2fAttn",
    "C2fCIB",
    "C2fCoarseContext",
    "C2fContextGain",
    "C2fDirectionalContrast",
    "C2fDirectionalContext",
    "C2fPooledContext",
    "C2fStateContext",
    "C2fRibbonAttention",
    "C2fCrossScaleContext",
    "C2fLineContinuity",
    "C2fDirectional",
    "C2fDirectionalPre",
    "C2fPartialAxis",
    "C2fAxisResidual",
    "C2fAxisBounded",
    "C2fSobel",
    "C2fSobelBottleneck",
    "C2fDetailFusion",
    "C2fPeriodicResidual",
    "C2fWWTE",
    "C2fWWTEGated",
    "ContentAwareUpsample",
    "ContentAwareUpsampleLite",
    "GatedInterpolationUpsample",
    "BoundaryGuidedUpsample",
    "LateralGuidedUpsample",
    "MorphologyAdaptiveUpsample",
    "CellDetailUpsample",
    "PhaseAwareUpsample",
    "QuadrantDifferenceUpsample",
    "C2fPSA",
    "C3Ghost",
    "C3k2",
    "C3x",
    "CBFuse",
    "CBLinear",
    "ContrastiveHead",
    "GhostBottleneck",
    "HGBlock",
    "HGStem",
    "ImagePoolingAttn",
    "Proto",
    "RepC3",
    "RepNCSPELAN4",
    "RepVGGDW",
    "ResNetLayer",
    "SCAM",
    "SCDown",
    "SobelResidual",
    "TorchVision",
)


class DFL(nn.Module):
    """Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://arxiv.org/abs/2006.04388
    """

    def __init__(self, c1: int = 16):
        """Initialize a convolutional layer with a given number of input channels.

        Args:
            c1 (int): Number of input channels.
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the DFL module to input tensor and return transformed output."""
        b, _, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """Ultralytics YOLO models mask Proto module for segmentation models."""

    def __init__(self, c1: int, c_: int = 256, c2: int = 32):
        """Initialize the Ultralytics YOLO models mask Proto module with specified number of protos and masks.

        Args:
            c1 (int): Input channels.
            c_ (int): Intermediate channels.
            c2 (int): Output channels (number of protos).
        """
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass through layers using an upsampled input image."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1: int, cm: int, c2: int):
        """Initialize the StemBlock of PPHGNetV2.

        Args:
            c1 (int): Input channels.
            cm (int): Middle channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """HG_Block of PPHGNetV2 with 2 convolutions and LightConv.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(
        self,
        c1: int,
        cm: int,
        c2: int,
        k: int = 3,
        n: int = 6,
        lightconv: bool = False,
        shortcut: bool = False,
        act: nn.Module | None = None,
    ):
        """Initialize HGBlock with specified parameters.

        Args:
            c1 (int): Input channels.
            cm (int): Middle channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            n (int): Number of LightConv or Conv blocks.
            lightconv (bool): Whether to use LightConv.
            shortcut (bool): Whether to use shortcut connection.
            act (nn.Module): Activation function.
        """
        super().__init__()
        act = nn.ReLU() if act is None else act
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1: int, c2: int, k: tuple[int, ...] = (5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (tuple): Kernel sizes for max pooling.
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False):
        """Initialize the SPPF layer with given input/output channels and kernel size.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            n (int): Number of pooling iterations.
            shortcut (bool): Whether to use shortcut connection.

        Notes:
            This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply sequential pooling operations to input and return concatenated feature maps."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))
        y = self.cv2(torch.cat(y, 1))
        return y + x if getattr(self, "add", False) else y


class ChannelRMSNorm(nn.Module):
    """RMS normalization over the channel dimension of a BHWC tensor."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize each spatial location across channels."""
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class GlobalResponseNorm(nn.Module):
    """Global response normalization retaining inter-channel response diversity."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply global response normalization with an identity residual path."""
        response = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        normalized = response / (response.mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * (x * normalized) + self.beta + x


class SCAM(nn.Module):
    """Spatial correlation aggregation with large-kernel depth-wise mixing and channel MLP."""

    def __init__(self, c1: int, c2: int, expand: int = 3):
        super().__init__()
        self.project = Conv(c1, c2, 1) if c1 != c2 else nn.Identity()
        hidden = c2 * expand
        self.dw = nn.Conv2d(c2, c2, 7, padding=3, groups=c2, bias=False)
        self.norm = ChannelRMSNorm(c2)
        self.fc1 = nn.Linear(c2, hidden)
        self.fc2 = nn.Linear(hidden, c2)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate spatial correlation and return globally normalized residual features."""
        residual = self.project(x)
        y = self.dw(residual).permute(0, 2, 3, 1)
        y = self.fc2(self.act(self.fc1(self.norm(y)))).permute(0, 3, 1, 2)
        return self.grn(residual + y)


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1: int, c2: int, n: int = 1):
        """Initialize the CSP Bottleneck with 1 convolution.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of convolutions.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution and residual connection to input tensor."""
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize a CSP Bottleneck with 2 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize a CSP bottleneck with 2 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk()."""
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2fCoarseContext(C2f):
    """Propagate spatial context with dilated depthwise convolutions on a pooled feature map."""

    def __init__(
        self, c1: int, c2: int, n: int = 1, shortcut: bool = False, context_channels: int = 8, pool_size: int = 4
    ):
        super().__init__(c1, c2, n, shortcut)
        if context_channels < 1 or pool_size < 1:
            raise ValueError("context_channels and pool_size must be positive.")
        self.reduce = nn.Conv2d(c2, context_channels, 1, bias=False)
        self.pool = nn.MaxPool2d(pool_size, stride=pool_size)
        self.mix = nn.Sequential(*(DWConv(context_channels, context_channels, k=3, d=rate) for rate in (1, 2, 4)))
        self.project = nn.Conv2d(context_channels, c2, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def _add_context(self, x: torch.Tensor) -> torch.Tensor:
        """Add coarse context at the resolution of the original C2f output."""
        context = self.mix(self.pool(self.reduce(x)))
        context = F.interpolate(context, size=x.shape[-2:], mode="nearest")
        return x + self.project(context)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add a convolutional context residual to the standard C2f output."""
        return self._add_context(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Retain context mixing when exporting C2f with explicit splits."""
        return self._add_context(super().forward_split(x))


class C2fContextGain(C2f):
    """Modulate pretrained C2f features using the excess of wide over local context."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, pool_size: int = 4):
        super().__init__(c1, c2, n, shortcut)
        if pool_size < 1:
            raise ValueError("pool_size must be positive.")
        self.pool = nn.MaxPool2d(pool_size, stride=pool_size)
        self.local_support = nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False)
        self.expand_support = nn.MaxPool2d(5, stride=1, padding=2)
        self.gain = nn.Parameter(torch.zeros(1, c2, 1, 1))

    def _modulate(self, x: torch.Tensor) -> torch.Tensor:
        """Use distant support to reweight the original per-position activations."""
        local = self.local_support(self.pool(x))
        wide = local
        for _ in range(3):
            wide = self.expand_support(wide)
        correction = F.interpolate(self.gain * (wide - local), size=x.shape[-2:], mode="nearest")
        return x + x * correction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply context gain after the native C2f computation."""
        return self._modulate(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve context gain when exporting with explicit channel splits."""
        return self._modulate(super().forward_split(x))


class C2fDirectionalContext(C2f):
    """Gather horizontal and vertical context while retaining resolution across each trace."""

    def __init__(
        self, c1: int, c2: int, n: int = 1, shortcut: bool = False, direction_channels: int = 8, step: int = 4
    ):
        super().__init__(c1, c2, n, shortcut)
        if direction_channels < 1 or step < 1:
            raise ValueError("direction_channels and step must be positive.")
        channels = direction_channels
        self.reduce = nn.Conv2d(c2, 2 * channels, 1, bias=False)
        self.horizontal = nn.Sequential(
            nn.AvgPool2d((1, step)),
            *(nn.Conv2d(channels, channels, (1, 5), padding=(0, 2), groups=channels, bias=False) for _ in range(3)),
        )
        self.vertical = nn.Sequential(
            nn.AvgPool2d((step, 1)),
            *(nn.Conv2d(channels, channels, (5, 1), padding=(2, 0), groups=channels, bias=False) for _ in range(3)),
        )
        for branch in (self.horizontal, self.vertical):
            for layer in list(branch)[1:]:
                nn.init.constant_(layer.weight, 0.2)
        self.project = nn.Conv2d(2 * channels, c2, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def _add_context(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse horizontally and vertically aggregated features into the native C2f output."""
        horizontal, vertical = self.reduce(x).chunk(2, dim=1)
        horizontal = F.interpolate(self.horizontal(horizontal), size=x.shape[-2:], mode="nearest")
        vertical = F.interpolate(self.vertical(vertical), size=x.shape[-2:], mode="nearest")
        return x + self.project(torch.cat((horizontal, vertical), dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply directional context after the native C2f computation."""
        return self._add_context(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Retain directional context when exporting with explicit channel splits."""
        return self._add_context(super().forward_split(x))


class C2fDirectionalContrast(C2f):
    """Compare long horizontal and vertical traces with their immediate transverse surroundings."""

    def __init__(
        self, c1: int, c2: int, n: int = 1, shortcut: bool = False, direction_channels: int = 4, step: int = 4
    ):
        super().__init__(c1, c2, n, shortcut)
        if direction_channels < 1 or step < 1:
            raise ValueError("direction_channels and step must be positive.")
        channels = direction_channels
        self.reduce = nn.Conv2d(c2, 2 * channels, 1, bias=False)
        self.horizontal = nn.Sequential(
            nn.AvgPool2d((1, step)),
            nn.Conv2d(channels, channels, (3, 7), padding=(1, 6), dilation=(1, 2), groups=channels, bias=False),
        )
        self.vertical = nn.Sequential(
            nn.AvgPool2d((step, 1)),
            nn.Conv2d(channels, channels, (7, 3), padding=(6, 1), dilation=(2, 1), groups=channels, bias=False),
        )
        # Initialize each filter as the center strip minus the mean of its two flanks.
        with torch.no_grad():
            self.horizontal[1].weight.fill_(-1.0 / 14.0)
            self.horizontal[1].weight[:, :, 1, :].fill_(1.0 / 7.0)
            self.vertical[1].weight.fill_(-1.0 / 14.0)
            self.vertical[1].weight[:, :, :, 1].fill_(1.0 / 7.0)
        self.project = nn.Conv2d(2 * channels, c2, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def _add_contrast(self, x: torch.Tensor) -> torch.Tensor:
        """Add directional center-surround features to the pretrained C2f output."""
        horizontal, vertical = self.reduce(x).chunk(2, dim=1)
        horizontal = F.interpolate(self.horizontal(horizontal), size=x.shape[-2:], mode="nearest")
        vertical = F.interpolate(self.vertical(vertical), size=x.shape[-2:], mode="nearest")
        return x + self.project(torch.cat((horizontal, vertical), dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply directional contrast after the native C2f computation."""
        return self._add_contrast(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Retain directional contrast when exporting with explicit channel splits."""
        return self._add_contrast(super().forward_split(x))


class C2fPooledContext(C2f):
    """Refine the C2f output with attention from each position to pooled 2D regions."""

    def __init__(
        self, c1: int, c2: int, n: int = 1, shortcut: bool = False, context_channels: int = 16, pool_size: int = 5
    ):
        super().__init__(c1, c2, n, shortcut)
        if context_channels < 1 or pool_size < 1:
            raise ValueError("context_channels and pool_size must be positive.")
        self.context_channels = context_channels
        self.scale = context_channels**-0.5
        self.pool = nn.AvgPool2d(pool_size, stride=pool_size, ceil_mode=True, count_include_pad=False)
        self.query = nn.Conv2d(c2, context_channels, 1, bias=False)
        self.key_value = nn.Conv2d(c2, 2 * context_channels, 1, bias=False)
        self.project = nn.Conv2d(context_channels, c2, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def _add_context(self, x: torch.Tensor) -> torch.Tensor:
        query = self.query(x).flatten(2).transpose(1, 2)
        key, value = self.key_value(self.pool(x)).flatten(2).chunk(2, dim=1)
        attention = (torch.bmm(query, key) * self.scale).softmax(dim=-1)
        context = torch.bmm(value, attention.transpose(1, 2))
        context = context.reshape(x.shape[0], self.context_channels, *x.shape[-2:])
        return x + self.project(context)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add global context after the standard C2f aggregation."""
        return self._add_context(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve the residual context path when exporting with explicit splits."""
        return self._add_context(super().forward_split(x))


class C2fStateContext(C2f):
    """Exchange image-wide context through a small set of content-routed states."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, states: int = 8):
        super().__init__(c1, c2, n, shortcut)
        if states < 2:
            raise ValueError("C2fStateContext requires at least two states.")
        routes = 2 * states
        self.route = nn.Conv2d(c2, routes, 1, bias=False)
        self.route_spatial = nn.Conv2d(routes, routes, 3, padding=1, groups=routes, bias=False)
        hidden = max(1, c2 // 4)
        self.state_reduce = nn.Linear(c2, hidden, bias=False)
        self.state_expand = nn.Linear(hidden, c2, bias=False)
        nn.init.zeros_(self.state_expand.weight)

    def _add_context(self, x: torch.Tensor) -> torch.Tensor:
        routing = self.route(x)
        write, read = (routing + self.route_spatial(routing)).flatten(2).chunk(2, dim=1)
        values = x.flatten(2).transpose(1, 2)
        # Each state gathers over the whole image. Each position reads a mixture of states.
        states = torch.bmm(write.softmax(dim=-1), values)
        states = self.state_expand(F.silu(self.state_reduce(states)))
        context = torch.bmm(states.transpose(1, 2), read.softmax(dim=1))
        return x + context.reshape_as(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add global context after the standard C2f aggregation."""
        return self._add_context(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve state routing when exporting with explicit C2f splits."""
        return self._add_context(super().forward_split(x))


class C2fRibbonAttention(C2f):
    """Apply position-preserving attention in interleaved horizontal and vertical ribbons."""

    _rkopt_fixed_shape = False

    def __init__(
        self, c1: int, c2: int, n: int = 1, shortcut: bool = False, head_dim: int = 8, band: int = 2, step: int = 8
    ):
        super().__init__(c1, c2, n, shortcut)
        if min(head_dim, band, step) < 1:
            raise ValueError("head_dim, band, and step must be positive.")
        self.head_dim = head_dim
        self.band = band
        self.step = step
        self.scale = head_dim**-0.5
        channels = 6 * head_dim
        self.qkv = nn.Conv2d(c2, channels, 1, bias=False)
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.project = nn.Conv2d(2 * head_dim, c2, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def _ribbon_context(self, qkv: torch.Tensor) -> torch.Tensor:
        """Group neighboring rows and columns in the same stride phase, without pooling their tokens."""
        batch, channels, height, width = qkv.shape
        band, step, dim = self.band, self.step, self.head_dim
        bands, columns = (height + band - 1) // band, (width + step - 1) // step
        padded_height, padded_width = bands * band, columns * step
        # With no padding, every key is valid. Avoid exporting the redundant boolean mask to RKNN.
        unpadded = self._rkopt_fixed_shape and bool(padded_height == height and padded_width == width)
        if unpadded:
            padded = qkv
        else:
            padded = F.pad(
                torch.cat((qkv, torch.ones_like(qkv[:, :1])), dim=1), (0, padded_width - width, 0, padded_height - height)
            )
            channels = channels + 1  # Last channel marks valid keys.
        # Move horizontal phase before the sampled columns, then group adjacent rows per phase.
        grouped = padded.transpose(1, 2).reshape(batch * padded_height, channels, columns, step)
        grouped = grouped.permute(0, 3, 2, 1).reshape(batch * bands, band, step, columns * channels)
        grouped = grouped.transpose(1, 2).reshape(batch * bands * step, band * columns, channels)
        if unpadded:
            query, key, value = grouped.split(dim, dim=-1)
        else:
            query, key, value, valid = grouped.split((dim, dim, dim, 1), dim=-1)
        scores = torch.bmm(query, key.transpose(1, 2)) * self.scale
        if not unpadded:
            scores = scores.masked_fill(~valid.transpose(1, 2).bool(), torch.finfo(scores.dtype).min)
        context = torch.bmm(scores.softmax(dim=-1), value)
        context = context.reshape(batch * bands, step, band, columns * dim).transpose(1, 2)
        context = context.reshape(batch * padded_height, step, columns, dim).permute(0, 3, 2, 1)
        context = context.reshape(batch, padded_height, dim, padded_width).transpose(1, 2)
        return context if unpadded else context[..., :height, :width]

    def _add_context(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.qkv(x)
        horizontal, vertical = (projected + self.local(projected)).chunk(2, dim=1)
        horizontal = self._ribbon_context(horizontal)
        vertical = self._ribbon_context(vertical.transpose(-2, -1)).transpose(-2, -1)
        return x + self.project(torch.cat((horizontal, vertical), dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ribbon attention to standard C2f features via a residual."""
        return self._add_context(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Retain the attention path with explicit C2f splits."""
        return self._add_context(super().forward_split(x))


class C2fCrossScaleContext(C2f):
    """Gate P3 detail by its deviation from same-image P4 context outside the aligned pooling region."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int,
        c_ref: int,
        context_channels: int = 16,
        pool_size: int = 8,
        deviation: bool = True,
        exclude_aligned: bool = True,
    ):
        super().__init__(c1, c2, n)
        if context_channels < 1 or pool_size < 1:
            raise ValueError("context_channels and pool_size must be positive.")
        self.pool_size = pool_size
        self.deviation = deviation
        self.exclude_aligned = exclude_aligned
        self.pool = nn.AvgPool2d(pool_size, stride=pool_size, ceil_mode=True, count_include_pad=False)
        self.local = nn.Conv2d(c2, context_channels, 1, bias=False)
        self.reference = nn.Conv2d(c_ref, context_channels, 1, bias=False)
        self.project = nn.Conv2d(context_channels, c2, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def _eligible_tiles(self, local: torch.Tensor, reference: torch.Tensor, tiles: torch.Tensor) -> torch.Tensor:
        """Exclude the P4 tile covering each P3 query, including partial tiles on the bottom and right."""
        height, width = local.shape[-2:]
        tile_height, tile_width = tiles.shape[-2:]
        if not self.exclude_aligned:
            return torch.ones((height * width, tile_height * tile_width), device=local.device, dtype=torch.bool)
        ref_height, ref_width = reference.shape[-2:]
        rows = torch.arange(height, device=local.device) * ref_height // (height * self.pool_size)
        cols = torch.arange(width, device=local.device) * ref_width // (width * self.pool_size)
        aligned = (rows[:, None] * tile_width + cols).flatten()
        tile_indices = torch.arange(tile_height * tile_width, device=local.device)
        return aligned[:, None] != tile_indices

    def _add_context(self, x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        local = self.local(x)
        tiles = self.reference(self.pool(reference))
        eligible = self._eligible_tiles(local, reference, tiles)
        query = F.normalize(local.flatten(2), dim=1, eps=1e-6).transpose(1, 2)
        value = tiles.flatten(2)
        key = F.normalize(value, dim=1, eps=1e-6)
        scores = torch.bmm(query, key) * 4.0
        weights = scores.masked_fill(~eligible, torch.finfo(scores.dtype).min).softmax(dim=-1)
        # Mask again to make an empty reference (a one-tile feature map) contribute zero.
        weights = weights.masked_fill(~eligible, 0.0)
        context = torch.bmm(value, weights.transpose(1, 2)).reshape_as(local)
        if self.deviation:
            gate = (local - context).abs().clamp(max=1.0)
            has_reference = eligible.any(dim=-1).reshape(1, 1, *local.shape[-2:])
            context = local * gate * has_reference
        return x + self.project(context)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Aggregate the usual P3 branches before comparing with the P4 reference."""
        x, reference = features
        return self._add_context(super().forward(x), reference)

    def forward_split(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Keep the cross-scale path when exporting with explicit C2f splits."""
        x, reference = features
        return self._add_context(super().forward_split(x), reference)


class C2fLineContinuity(C2f):
    """Refine fused features using collinear evidence with local transverse contrast."""

    def __init__(self, c1: int, c2: int, n: int = 1, channels_per_direction: int = 8):
        super().__init__(c1, c2, n)
        line_channels = 2 * channels_per_direction
        self.evidence = nn.Conv2d(c2, line_channels, 1, bias=False)
        self.project = nn.Conv2d(line_channels, c2, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    @staticmethod
    def _line_support(evidence: torch.Tensor) -> torch.Tensor:
        """Find supported positions along the last dimension of one directional feature map."""
        flanks = F.pad(evidence, (0, 0, 2, 2), mode="replicate")
        center = (evidence - 0.5 * (flanks[..., :-4, :] + flanks[..., 4:, :])).relu()

        reach = 7
        width = center.shape[-1]
        padded = F.pad(center, (reach, reach))
        left_far, left_mid, left_near, right_near, right_mid, right_far = (
            padded[..., reach + offset : reach + offset + width] for offset in (-reach, -3, -1, 1, 3, reach)
        )
        left = torch.maximum(0.5 * torch.minimum(left_near, left_mid), torch.minimum(left_mid, left_far))
        right = torch.maximum(0.5 * torch.minimum(right_near, right_mid), torch.minimum(right_mid, right_far))
        # Two supported arms can bridge a weak center. One arm can retain a supported endpoint.
        bridge = torch.minimum(left, right)
        endpoint = torch.minimum(center, torch.maximum(left, right))
        return torch.maximum(bridge, endpoint)

    def _add_continuity(self, x: torch.Tensor) -> torch.Tensor:
        horizontal, vertical = F.hardsigmoid(self.evidence(x)).chunk(2, dim=1)
        horizontal = self._line_support(horizontal)
        vertical = self._line_support(vertical.transpose(-2, -1)).transpose(-2, -1)
        return x + self.project(torch.cat((horizontal, vertical), dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Refine the output of the standard C2f aggregation."""
        return self._add_continuity(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Keep line support when exporting with explicit C2f splits."""
        return self._add_continuity(super().forward_split(x))


class PartialAxisBottleneck(nn.Module):
    """Mix local and compressed row/column context on a fraction of the input channels."""

    def __init__(self, channels: int, shortcut: bool = True, partial: float = 0.25, context: bool = True):
        """Use dense spatial convolution on partial channels and pointwise mixing on all channels."""
        super().__init__()
        if not 0 < partial <= 1:
            raise ValueError("partial must be in (0, 1].")
        self.active = max(1, int(channels * partial))
        self.bypass = channels - self.active
        self.spatial = Conv(self.active, self.active, 3)
        self.mix = Conv(channels, channels, 1)
        self.shortcut = shortcut
        self.context = context
        if context:
            # Pooling spans each complete axis. Short 1-D filters operate on the compressed descriptors.
            self.row = nn.Conv2d(self.active, self.active, (3, 1), padding=(1, 0), groups=self.active)
            self.column = nn.Conv2d(self.active, self.active, (1, 3), padding=(0, 1), groups=self.active)
            self.gate = nn.Hardsigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Retain local spatial variation while modulating it with global axial descriptors."""
        if self.bypass:
            active, bypass = x.split((self.active, self.bypass), dim=1)
        else:
            active = x
        local = self.spatial(active)
        if self.context:
            row = self.row(active.mean(dim=3, keepdim=True))
            column = self.column(active.mean(dim=2, keepdim=True))
            local = local * (1.0 + self.gate(row + column))
        mixed = self.mix(torch.cat((local, bypass), dim=1) if self.bypass else local)
        return x + mixed if self.shortcut else mixed


class C2fPartialAxis(C2f):
    """C2f with partial-channel local processing and optional full-axis context inside its bottlenecks."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        partial: float = 0.25,
        context: bool = True,
        e: float = 0.5,
    ):
        """Keep C2f projections and aggregation; replace the costly internal bottlenecks."""
        super().__init__(c1, c2, n, shortcut, e=e)
        self.m = nn.ModuleList(PartialAxisBottleneck(self.c, shortcut, partial, context) for _ in range(n))


class C2fAxisResidual(C2f):
    """Add zero-gated axial context inside C2f while retaining every original bottleneck and parameter name."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, partial: float = 0.25):
        """Modulate only part of the final hidden branch, starting from exactly the original C2f mapping."""
        super().__init__(c1, c2, n, shortcut)
        if not 0 < partial <= 1:
            raise ValueError("partial must be in (0, 1].")
        self.active = max(1, int(self.c * partial))
        self.bypass = self.c - self.active
        self.row = nn.Conv2d(self.active, self.active, (3, 1), padding=(1, 0), groups=self.active)
        self.column = nn.Conv2d(self.active, self.active, (1, 3), padding=(0, 1), groups=self.active)
        self.gate = nn.Hardsigmoid()
        self.gamma = nn.Parameter(torch.zeros(1, self.active, 1, 1))

    def _aggregate(self, branches: list[torch.Tensor]) -> torch.Tensor:
        """Keep the original feature path and learn how much compressed axial context to introduce."""
        branches.extend(m(branches[-1]) for m in self.m)
        if self.bypass:
            active, bypass = branches[-1].split((self.active, self.bypass), dim=1)
        else:
            active = branches[-1]
        row = self.row(active.mean(dim=3, keepdim=True))
        column = self.column(active.mean(dim=2, keepdim=True))
        active = active + self.gamma * active * (2.0 * self.gate(row + column) - 1.0)
        branches[-1] = torch.cat((active, bypass), dim=1) if self.bypass else active
        return self.cv2(torch.cat(branches, dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate unchanged bottlenecks and one gated directional residual."""
        return self._aggregate(list(self.cv1(x).chunk(2, dim=1)))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Retain axial context when the exporter uses explicit split sizes."""
        return self._aggregate(list(self.cv1(x).split((self.c, self.c), dim=1)))


class C2fAxisBounded(C2f):
    """Use centered axial descriptors and bounded modulation while retaining the original C2f path."""

    def __init__(
        self, c1: int, c2: int, n: int = 1, shortcut: bool = False, partial: float = 0.25, strength: float = 0.25
    ):
        """Start exactly at C2f with zero filters, without a zero gate blocking their first gradient."""
        super().__init__(c1, c2, n, shortcut)
        if not 0 < partial <= 1 or not 0 < strength < 1:
            raise ValueError("partial must be in (0, 1] and strength in (0, 1).")
        self.active = max(1, int(self.c * partial))
        self.bypass = self.c - self.active
        self.strength = float(strength)
        self.row = nn.Conv2d(self.active, self.active, (3, 1), padding=(1, 0), groups=self.active, bias=False)
        self.column = nn.Conv2d(self.active, self.active, (1, 3), padding=(0, 1), groups=self.active, bias=False)
        self.gate = nn.Hardsigmoid()
        nn.init.zeros_(self.row.weight)
        nn.init.zeros_(self.column.weight)

    def _modulate(self, x: torch.Tensor) -> torch.Tensor:
        """Keep the multiplier in [1-strength, 1+strength] and ignore spatially constant descriptors."""
        row = x.mean(dim=3, keepdim=True)
        column = x.mean(dim=2, keepdim=True)
        center = row.mean(dim=2, keepdim=True)
        response = self.row(row - center) + self.column(column - center)
        return x * (1.0 + self.strength * (2.0 * self.gate(response) - 1.0))

    def _aggregate(self, branches: list[torch.Tensor]) -> torch.Tensor:
        """Apply the bounded correction once on the final hidden branch before the original fusion."""
        branches.extend(m(branches[-1]) for m in self.m)
        if self.bypass:
            active, bypass = branches[-1].split((self.active, self.bypass), dim=1)
            branches[-1] = torch.cat((self._modulate(active), bypass), dim=1)
        else:
            branches[-1] = self._modulate(branches[-1])
        return self.cv2(torch.cat(branches, dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Retain ordinary C2f aggregation with a bounded axial correction."""
        return self._aggregate(list(self.cv1(x).chunk(2, dim=1)))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve the correction when export uses explicit split sizes."""
        return self._aggregate(list(self.cv1(x).split((self.c, self.c), dim=1)))


class C2fSobel(C2f):
    """Refine a fraction of the final C2f hidden branch using selected Sobel responses."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, partial: float = 0.25):
        """Retain all baseline C2f weights and start with an exactly zero edge correction."""
        super().__init__(c1, c2, n, shortcut)
        if not 0 < partial <= 1:
            raise ValueError("partial must be in (0, 1].")
        self.active = max(1, int(self.c * partial))
        self.bypass = self.c - self.active
        kernel = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        self.sobel_x = self._fixed_filter(kernel)
        self.sobel_y = self._fixed_filter(kernel.t())
        self.selector = nn.Conv2d(self.active, self.active, 3, padding=1, groups=self.active)
        self.edge_mix = nn.Conv2d(self.active, self.active, 1, bias=False)
        self.gate = nn.Hardsigmoid()
        nn.init.zeros_(self.selector.weight)
        nn.init.zeros_(self.selector.bias)
        nn.init.zeros_(self.edge_mix.weight)

    def _fixed_filter(self, kernel: torch.Tensor) -> nn.Conv2d:
        """Keep the Sobel kernel in a buffer so trainer parameter unfreezing cannot change it."""
        layer = nn.Conv2d(self.active, self.active, 3, padding=1, groups=self.active, bias=False)
        del layer.weight
        layer.register_buffer("weight", kernel.reshape(1, 1, 3, 3).repeat(self.active, 1, 1, 1).contiguous())
        return layer

    def _aggregate(self, branches: list[torch.Tensor]) -> torch.Tensor:
        """Select edge evidence once, immediately before the original C2f concatenation."""
        branches.extend(m(branches[-1]) for m in self.m)
        active, bypass = branches[-1].split((self.active, self.bypass), dim=1)
        edge = self.sobel_x(active).abs() + self.sobel_y(active).abs()
        corrected = active + self.gate(self.selector(active)) * self.edge_mix(edge)
        branches[-1] = torch.cat((corrected, bypass), dim=1) if self.bypass else corrected
        return self.cv2(torch.cat(branches, dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve the original bottlenecks and refine only their final partial-channel output."""
        return self._aggregate(list(self.cv1(x).chunk(2, dim=1)))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Keep the Sobel correction when export switches C2f to explicit split sizes."""
        return self._aggregate(list(self.cv1(x).split((self.c, self.c), dim=1)))


class SobelResidual(nn.Module):
    """Learn a selected edge correction over the complete feature output of one bottleneck."""

    def __init__(self, channels: int):
        """Keep fixed Sobel filters outside optimizer parameters and start from the identity mapping."""
        super().__init__()
        self.channels = channels
        kernel = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        self.sobel_x = self._fixed_filter(kernel)
        self.sobel_y = self._fixed_filter(kernel.t())
        self.selector = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.edge_mix = nn.Conv2d(channels, channels, 1, bias=False)
        self.gate = nn.Hardsigmoid()
        nn.init.zeros_(self.selector.weight)
        nn.init.zeros_(self.selector.bias)
        nn.init.zeros_(self.edge_mix.weight)

    def _fixed_filter(self, kernel: torch.Tensor) -> nn.Conv2d:
        """Use a standard depthwise Conv2d with a buffered kernel for export and FLOPs accounting."""
        layer = nn.Conv2d(self.channels, self.channels, 3, padding=1, groups=self.channels, bias=False)
        del layer.weight
        layer.register_buffer("weight", kernel.reshape(1, 1, 3, 3).repeat(self.channels, 1, 1, 1).contiguous())
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Retain semantic features while learning how much boundary response to add."""
        edge = self.sobel_x(x).abs() + self.sobel_y(x).abs()
        return x + self.gate(self.selector(x)) * self.edge_mix(edge)


class C2fSobelBottleneck(C2f):
    """Apply full-hidden-channel Sobel refinement after every progressive bottleneck in C2f."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Preserve C2f projection and bottleneck convolution names for pretrained weight transfer."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            BottleneckSobel(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)
        )


class C2fDetailFusion(C2f):
    """Fuse a compressed stride-4 detail path into the stride-8 C2f neck output."""

    def __init__(
        self, c1: int, c2: int, n: int = 1, detail_c: int = 32, detail_channels: int = 8, detail_init: float = 0.1
    ):
        """Preserve the main C2f path and downsample the shallow feature after channel compression."""
        super().__init__(c1, c2, n)
        if detail_channels < 1:
            raise ValueError("detail_channels must be positive.")
        self.detail = nn.Sequential(
            Conv(detail_c, detail_channels, 1),
            Conv(detail_channels, detail_channels, 3, 2, g=detail_channels),
            Conv(detail_channels, c2, 1, act=False),
        )
        self.detail_scale = nn.Parameter(torch.tensor(float(detail_init)))

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Add shallow local detail without creating another full-resolution detection head."""
        return super().forward(x[0]) + self.detail_scale * self.detail(x[1])

    def forward_split(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Preserve the detail path when exporters switch C2f to explicit split sizes."""
        return super().forward_split(x[0]) + self.detail_scale * self.detail(x[1])


class C2fPeriodicResidual(C2f):
    """Fuse deviations from the image's own repeating P2 texture into P3."""

    def __init__(self, c1: int, c2: int, n: int, detail_c: int, detail_channels: int = 8):
        super().__init__(c1, c2, n)
        if detail_channels < 1:
            raise ValueError("detail_channels must be positive.")
        self.compress = nn.Conv2d(detail_c, detail_channels, 1, bias=False)
        residual_channels = 2 * detail_channels
        self.downsample = nn.Conv2d(residual_channels, residual_channels, 3, 2, 1, groups=residual_channels, bias=False)
        self.project = nn.Conv2d(residual_channels, c2, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    @staticmethod
    @torch.no_grad()
    def _period_weights(x: torch.Tensor) -> torch.Tensor:
        """Detect positive autocorrelation peaks at lags 2–6 along the last dimension."""
        centered = x.float() - x.float().mean(dim=(-2, -1), keepdim=True)
        width = centered.shape[-1]
        padded = F.pad(centered, (0, 7))
        valid = F.pad(torch.ones_like(centered[:, :1, :1]), (0, 7))
        correlations, overlaps = [], []
        for lag in range(1, 8):
            shifted = padded[..., lag : lag + width]
            overlap = valid[..., lag : lag + width]
            base = centered * overlap
            numerator = (base * shifted).mean(dim=(1, 2, 3), keepdim=True)
            base_norm = (base.square().mean(dim=(1, 2, 3), keepdim=True) + 1e-6).sqrt()
            shifted_norm = (shifted.square().mean(dim=(1, 2, 3), keepdim=True) + 1e-6).sqrt()
            correlations.append(numerator / (base_norm * shifted_norm))
            overlaps.append(overlap.mean(dim=-1, keepdim=True))

        correlations = torch.cat(correlations, dim=1)
        peaks = correlations[:, 1:-1]
        neighbors = torch.maximum(correlations[:, :-2], correlations[:, 2:])
        enough_overlap = torch.cat(overlaps[2:], dim=1) >= 0.5
        confidence = (peaks - neighbors).relu() * peaks.relu() * enough_overlap
        return (confidence / (0.25 + confidence.sum(dim=1, keepdim=True))).to(x.dtype)

    @staticmethod
    def _repeat_residual(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Subtract aligned repeats, omitting samples that would lie outside the feature map."""
        width = x.shape[-1]
        padded = F.pad(x, (6, 6))
        valid = F.pad(torch.ones_like(x[:, :1, :1]), (6, 6))
        residual = torch.zeros_like(x)
        for index, lag in enumerate(range(2, 7)):
            left_start, right_start = 6 - lag, 6 + lag
            left = padded[..., left_start : left_start + width]
            right = padded[..., right_start : right_start + width]
            count = valid[..., left_start : left_start + width] + valid[..., right_start : right_start + width]
            difference = (count * x - left - right) / count.clamp_min(1)
            residual = residual + weights[:, index : index + 1] * difference
        return residual

    def _period_correction(self, detail: torch.Tensor) -> torch.Tensor:
        compressed = self.compress(detail)
        horizontal = self._repeat_residual(compressed, self._period_weights(compressed))
        transposed = compressed.transpose(-2, -1)
        vertical = self._repeat_residual(transposed, self._period_weights(transposed)).transpose(-2, -1)
        return self.project(self.downsample(torch.cat((horizontal, vertical), dim=1)))

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Keep the standard P3 fusion and add texture deviations from the shallow feature."""
        return super().forward(x[0]) + self._period_correction(x[1])

    def forward_split(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Keep periodic residuals when exporting with explicit C2f splits."""
        return super().forward_split(x[0]) + self._period_correction(x[1])


class C2fDirectional(C2f):
    """C2f block followed by residual directional feature fusion."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize C2f with horizontal, vertical, and local feature fusion."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.direction = DirectionalConv(c2, c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply C2f feature extraction followed by directional fusion."""
        return self.direction(super().forward(x))


class C2fDirectionalPre(C2f):
    """Apply residual directional texture encoding before C2f feature reuse."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize input-direction encoding followed by the unchanged C2f topology."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.direction = DirectionalConv(c1, c1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode horizontal, vertical, and local texture before C2f fusion."""
        return super().forward(self.direction(x))


class C2fWWTEGated(C2f):
    """C2f with one zero-initialized WWTE gate over its aggregated branch features."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Keep C2f intact and insert directional modulation before its final fusion convolution."""
        super().__init__(c1, c2, n, shortcut, g, e)
        merged_channels = (2 + n) * self.c
        self.wwte = DirectionalConv(merged_channels, merged_channels)
        # Exact C2f behavior at initialization; directional residuals are introduced only when learned.
        self.gamma = nn.Parameter(torch.zeros(1, merged_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply gated directional modulation once after C2f feature aggregation."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        aggregated = torch.cat(y, 1)
        directional_residual = self.wwte(aggregated) - aggregated
        return self.cv2(aggregated + self.gamma * directional_residual)


def _reassemble_4d(x: torch.Tensor, weights: torch.Tensor, kernel_size: int, scale_factor: int = 2) -> torch.Tensor:
    """Accumulate weighted neighbor shifts without constructing a channel-by-neighborhood tensor."""
    upsampled = F.interpolate(x, scale_factor=scale_factor, mode="nearest")
    height, width = upsampled.shape[-2:]
    padding = scale_factor * (kernel_size // 2)
    padded = F.pad(upsampled, (padding, padding, padding, padding))
    result = None
    for row in range(kernel_size):
        for column in range(kernel_size):
            top, left = row * scale_factor, column * scale_factor
            index = row * kernel_size + column
            neighbor = padded[:, :, top : top + height, left : left + width]
            weighted = neighbor * weights[:, index : index + 1]
            result = weighted if result is None else result + weighted
    return result


class ContentAwareUpsample(nn.Module):
    """CARAFE-style content-aware feature reassembly for 2x FPN upsampling.

    A compact encoder predicts a spatially varying reassembly kernel.  The
    kernel aggregates a local source neighborhood instead of copying each
    feature point with fixed nearest-neighbor interpolation.
    """

    def __init__(self, c1: int, kernel_size: int = 5, scale_factor: int = 2):
        super().__init__()
        if kernel_size % 2 == 0 or scale_factor != 2:
            raise ValueError("ContentAwareUpsample requires an odd kernel and scale_factor=2.")
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor
        hidden = max(c1 // 4, 16)
        self.compress = Conv(c1, hidden, 1)
        self.kernel_encoder = nn.Conv2d(hidden, scale_factor**2 * kernel_size**2, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict reassembly kernels and aggregate local source features at 2x resolution."""
        batch, channels, height, width = x.shape
        kernel = F.pixel_shuffle(self.kernel_encoder(self.compress(x)), self.scale_factor)
        kernel = kernel.softmax(dim=1)
        patches = F.unfold(x, self.kernel_size, padding=self.kernel_size // 2)
        patches = patches.view(batch, channels * self.kernel_size**2, height, width)
        patches = F.interpolate(patches, scale_factor=self.scale_factor, mode="nearest")
        patches = patches.view(batch, channels, self.kernel_size**2, height * self.scale_factor, width * self.scale_factor)
        return (patches * kernel.unsqueeze(1)).sum(dim=2)


class ContentAwareUpsampleLite(nn.Module):
    """Add low-channel content-aware residual refinement to a full-channel nearest-neighbor path."""

    def __init__(self, c1: int, kernel_size: int = 3, reduction: int = 16, scale_factor: int = 2):
        """Restrict dynamic reassembly to a compact latent representation; start from nearest upsampling."""
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0 or reduction < 1 or scale_factor != 2:
            raise ValueError("CAFR-Lite requires a positive odd kernel, positive reduction and scale_factor=2.")
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor
        self.hidden = max(8, c1 // reduction)
        self.compress = Conv(c1, self.hidden, 1)
        self.kernel_encoder = nn.Conv2d(self.hidden, scale_factor**2 * kernel_size**2, 3, padding=1)
        self.project = Conv(self.hidden, c1, 1, act=False)
        self.gain = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve the main spatial path and learn a gated, compact reassembly residual."""
        latent = self.compress(x)
        weights = F.pixel_shuffle(self.kernel_encoder(latent), self.scale_factor).softmax(dim=1)
        refined = _reassemble_4d(latent, weights, self.kernel_size, self.scale_factor)
        base = F.interpolate(x, scale_factor=self.scale_factor, mode="nearest")
        return base + self.gain * self.project(refined)


class GatedInterpolationUpsample(nn.Module):
    """Blend two fixed interpolation geometries with one bounded, content-dependent spatial gate."""

    def __init__(self, c1: int, initial_mix: float = 0.05, scale_factor: int = 2):
        """Initialize every seed at the same near-nearest mapping without a random residual projection."""
        super().__init__()
        if not 0 < initial_mix < 1 or scale_factor != 2:
            raise ValueError("initial_mix must be in (0, 1) and scale_factor must be 2.")
        self.scale_factor = scale_factor
        self.gate_conv = nn.Conv2d(c1, 1, 3, padding=1)
        self.gate = nn.Hardsigmoid()
        nn.init.zeros_(self.gate_conv.weight)
        nn.init.constant_(self.gate_conv.bias, 6.0 * initial_mix - 3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve channels and constant features; never extrapolate beyond the two interpolation values."""
        nearest = F.interpolate(x, scale_factor=self.scale_factor, mode="nearest")
        linear = F.interpolate(x, scale_factor=self.scale_factor, mode="bilinear", align_corners=False)
        gate = F.interpolate(self.gate(self.gate_conv(x)), scale_factor=self.scale_factor, mode="nearest")
        return nearest + gate * (linear - nearest)


class BoundaryGuidedUpsample(nn.Module):
    """Modulate a 2x nearest-neighbor feature using local contrast from its finer lateral feature."""

    def __init__(self, c1: int, lateral_channels: int):
        super().__init__()
        self.score = nn.Conv2d(lateral_channels, 1, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Share one spatial gain across all coarse channels and preserve constant guidance at the borders."""
        coarse, lateral = features
        score = self.score(lateral)
        local_mean = F.avg_pool2d(score, 3, stride=1, padding=1, count_include_pad=False)
        gain = 1 + (score - local_mean).tanh()
        return F.interpolate(coarse, scale_factor=2, mode="nearest") * gain


class LateralGuidedUpsample(nn.Module):
    """Use aligned backbone features to guide horizontal and vertical interpolation separately."""

    def __init__(self, c1: int, lateral_channels: int, guide_channels: int = 4):
        super().__init__()
        if guide_channels < 1:
            raise ValueError("guide_channels must be positive.")
        self.coarse_guide = nn.Conv2d(c1, guide_channels, 1, bias=False)
        self.lateral_guide = nn.Conv2d(lateral_channels, guide_channels, 1, bias=False)
        self.direction = nn.Conv2d(2 * guide_channels, 2, 3, padding=1)
        nn.init.zeros_(self.direction.weight)
        nn.init.zeros_(self.direction.bias)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Start from nearest upsampling and add bounded directional interpolation corrections."""
        coarse, lateral = features
        height, width = coarse.shape[-2:]
        target_height, target_width = lateral.shape[-2:]
        target_size = (target_height, target_width)
        base = F.interpolate(coarse, size=target_size, mode="nearest")
        guide = F.interpolate(self.coarse_guide(coarse), size=target_size, mode="nearest")
        weights = 0.5 * self.direction(torch.cat((guide, self.lateral_guide(lateral)), dim=1)).tanh()
        weight_x, weight_y = weights.chunk(2, dim=1)

        horizontal = F.interpolate(coarse, size=(height, target_width), mode="bilinear", align_corners=False)
        vertical = F.interpolate(coarse, size=(target_height, width), mode="bilinear", align_corners=False)
        horizontal = F.interpolate(horizontal, size=target_size, mode="nearest")
        vertical = F.interpolate(vertical, size=target_size, mode="nearest")
        return base + weight_x * (horizontal - base) + weight_y * (vertical - base)


class MorphologyAdaptiveUpsample(nn.Module):
    """Select reconstruction support from fine and coarse cues in the backbone feature."""

    def __init__(self, c1: int, lateral_channels: int, guide_channels: int = 4):
        super().__init__()
        if guide_channels < 1:
            raise ValueError("guide_channels must be positive.")
        self.coarse_guide = nn.Conv2d(c1, guide_channels, 1, bias=False)
        self.lateral_guide = nn.Conv2d(lateral_channels, guide_channels, 1, bias=False)
        self.support = nn.Conv2d(4 * guide_channels, 3, 3, padding=1)
        self.project = nn.Conv2d(guide_channels, c1, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Mix point, local bilinear, and wider contextual reconstruction at each target cell."""
        coarse, lateral = features
        size = lateral.shape[-2:]
        base = F.interpolate(coarse, size=size, mode="nearest")
        latent = self.coarse_guide(coarse)
        nearest = F.interpolate(latent, size=size, mode="nearest")

        detail = self.lateral_guide(lateral)
        local_mean = F.avg_pool2d(detail, 3, stride=1, padding=1, count_include_pad=False)
        context_mean = F.avg_pool2d(detail, 7, stride=1, padding=3, count_include_pad=False)
        guide = torch.cat((nearest, detail, (detail - local_mean).abs(), (local_mean - context_mean).abs()), dim=1)
        _, local_weight, context_weight = self.support(guide).softmax(dim=1).chunk(3, dim=1)

        local = F.interpolate(latent, size=size, mode="bilinear", align_corners=False)
        pooled = F.avg_pool2d(latent, 3, stride=1, padding=1, count_include_pad=False)
        context = F.interpolate(pooled, size=size, mode="bilinear", align_corners=False)
        correction = local_weight * (local - nearest) + context_weight * (context - nearest)
        return base + self.project(correction)


class CellDetailUpsample(nn.Module):
    """Restore high-resolution detail while preserving the coarse mean of each 2x2 cell."""

    def __init__(self, c1: int, lateral_channels: int, detail_channels: int = 4):
        super().__init__()
        if detail_channels < 1:
            raise ValueError("detail_channels must be positive.")
        self.coarse_guide = nn.Conv2d(c1, detail_channels, 1, bias=False)
        self.lateral_detail = nn.Conv2d(lateral_channels, detail_channels, 1, bias=False)
        self.gate = nn.Conv2d(3 * detail_channels, detail_channels, 1)
        self.project = nn.Conv2d(detail_channels, c1, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Inject a gated, zero-mean lateral residual into nearest-neighbor upsampling."""
        coarse, lateral = features
        base = F.interpolate(coarse, scale_factor=2, mode="nearest")
        detail = self.lateral_detail(lateral)
        cell_mean = F.avg_pool2d(detail, 2, stride=2)
        detail = detail - F.interpolate(cell_mean, scale_factor=2, mode="nearest")

        coarse_guide = self.coarse_guide(coarse)
        disagreement = (coarse_guide - cell_mean).abs()
        gate = self.gate(torch.cat((coarse_guide, cell_mean, disagreement), dim=1)).sigmoid()
        # Use one gate per cell so scaling preserves the zero-mean residual.
        correction = self.project(detail * F.interpolate(gate, scale_factor=2, mode="nearest"))
        return base + correction


class PhaseAwareUpsample(nn.Module):
    """Reconstruct 2x features with low-resolution filtering and four content-dependent phase weights."""

    def __init__(self, c1: int, scale_factor: int = 2):
        """Start from nearest upsampling without constructing channel-by-neighborhood tensors."""
        super().__init__()
        if scale_factor != 2:
            raise ValueError("PhaseAwareUpsample requires scale_factor=2.")
        self.scale_factor = scale_factor
        self.correction = nn.Conv2d(c1, c1, 3, padding=1, groups=c1, bias=False)
        self.phase = nn.Conv2d(c1, scale_factor**2, 1)
        self.gate = nn.Hardsigmoid()
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.phase.weight)
        nn.init.zeros_(self.phase.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Share each spatial phase weight across channels and add a learned local correction."""
        base = F.interpolate(x, scale_factor=self.scale_factor, mode="nearest")
        correction = F.interpolate(self.correction(x), scale_factor=self.scale_factor, mode="nearest")
        weight = F.pixel_shuffle(self.gate(self.phase(x)), self.scale_factor)
        return base + weight * correction


class QuadrantDifferenceUpsample(nn.Module):
    """Refine each quadrant of a nearest-neighbor 2x upsample with its coarse neighbors."""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.edge_weight = nn.Parameter(torch.zeros(channels))
        self.diagonal_weight = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a depthwise transposed convolution with two learned coefficients per channel."""
        edge, diagonal = self.edge_weight, self.diagonal_weight
        center = 1 - 2 * edge - diagonal
        outer_row = torch.stack((diagonal, edge, edge, diagonal), dim=1)
        inner_row = torch.stack((edge, center, center, edge), dim=1)
        kernel = torch.stack((outer_row, inner_row, inner_row, outer_row), dim=1).unsqueeze(1)

        # Repeat boundary values so each quadrant still uses weights that sum to one.
        padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
        output = F.conv_transpose2d(padded, kernel, stride=2, padding=1, groups=self.channels)
        return output[..., 2:-2, 2:-2]


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize the CSP Bottleneck with 3 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CSP bottleneck with 3 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with cross-convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))


class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 1.0):
        """Initialize RepC3 module with RepConv blocks.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of RepConv blocks.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of RepC3 module."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with TransformerBlock.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Transformer blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with GhostBottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Ghost bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/Efficient-AI-Backbones."""

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1):
        """Initialize Ghost Bottleneck module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            s (int): Stride.
        """
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False),  # pw-linear
        )
        self.shortcut = (
            nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1, act=False)) if s == 2 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply skip connection and addition to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(
        self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5
    ):
        """Initialize a standard bottleneck module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            g (int): Groups for convolutions.
            k (tuple): Kernel sizes for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply bottleneck with optional shortcut connection."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckSobel(Bottleneck):
    """Append a learned Sobel residual to the complete ordinary bottleneck output."""

    def __init__(
        self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5
    ):
        """Keep both spatial convolutions and the original shortcut before edge refinement."""
        super().__init__(c1, c2, shortcut, g, k, e)
        self.sobel = SobelResidual(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Refine the bottleneck result before it is retained and passed to the next C2f bottleneck."""
        return self.sobel(super().forward(x))


class DirectionalBottleneck(Bottleneck):
    """Bottleneck with WWTE between its spatial convolution stages."""

    def __init__(
        self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5
    ):
        """Initialize spatial convolution, directional texture encoding, and output convolution."""
        super().__init__(c1, c2, shortcut, g, k, e)
        hidden_channels = int(c2 * e)
        self.wwte = DirectionalConv(hidden_channels, hidden_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform features with directional texture encoding inside the residual bottleneck path."""
        y = self.cv2(self.wwte(self.cv1(x)))
        return x + y if self.add else y


class C2fWWTE(C2f):
    """C2f with WWTE embedded in each progressive bottleneck branch."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Preserve C2f splitting and aggregation while replacing internal bottlenecks with WWTE variants."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            DirectionalBottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)
        )


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize CSP Bottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply CSP bottleneck with 4 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class ResNetBlock(nn.Module):
    """ResNet block with standard convolution layers."""

    def __init__(self, c1: int, c2: int, s: int = 1, e: int = 4):
        """Initialize ResNet block.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            s (int): Stride.
            e (int): Expansion ratio.
        """
        super().__init__()
        c3 = e * c2
        self.cv1 = Conv(c1, c2, k=1, s=1, act=True)
        self.cv2 = Conv(c2, c2, k=3, s=s, p=1, act=True)
        self.cv3 = Conv(c2, c3, k=1, act=False)
        self.shortcut = nn.Sequential(Conv(c1, c3, k=1, s=s, act=False)) if s != 1 or c1 != c3 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the ResNet block."""
        return F.relu(self.cv3(self.cv2(self.cv1(x))) + self.shortcut(x))


class ResNetLayer(nn.Module):
    """ResNet layer with multiple ResNet blocks."""

    def __init__(self, c1: int, c2: int, s: int = 1, is_first: bool = False, n: int = 1, e: int = 4):
        """Initialize ResNet layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            s (int): Stride.
            is_first (bool): Whether this is the first layer.
            n (int): Number of ResNet blocks.
            e (int): Expansion ratio.
        """
        super().__init__()
        self.is_first = is_first

        if self.is_first:
            self.layer = nn.Sequential(
                Conv(c1, c2, k=7, s=2, p=3, act=True), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        else:
            blocks = [ResNetBlock(c1, c2, s, e=e)]
            blocks.extend([ResNetBlock(e * c2, c2, 1, e=e) for _ in range(n - 1)])
            self.layer = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the ResNet layer."""
        return self.layer(x)


class MaxSigmoidAttnBlock(nn.Module):
    """Max Sigmoid attention block."""

    def __init__(self, c1: int, c2: int, nh: int = 1, ec: int = 128, gc: int = 512, scale: bool = False):
        """Initialize MaxSigmoidAttnBlock.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            nh (int): Number of heads.
            ec (int): Embedding channels.
            gc (int): Guide channels.
            scale (bool): Whether to use learnable scale parameter.
        """
        super().__init__()
        self.nh = nh
        self.hc = c2 // nh
        self.ec = Conv(c1, ec, k=1, act=False) if c1 != ec else None
        self.gl = nn.Linear(gc, ec)
        self.bias = nn.Parameter(torch.zeros(nh))
        self.proj_conv = Conv(c1, c2, k=3, s=1, act=False)
        self.scale = nn.Parameter(torch.ones(1, nh, 1, 1)) if scale else 1.0

    def forward(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass of MaxSigmoidAttnBlock.

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor.

        Returns:
            (torch.Tensor): Output tensor after attention.
        """
        bs, _, h, w = x.shape

        guide = self.gl(guide)
        guide = guide.view(bs, guide.shape[1], self.nh, self.hc)
        embed = self.ec(x) if self.ec is not None else x
        embed = embed.view(bs, self.nh, self.hc, h, w)

        aw = torch.einsum("bmchw,bnmc->bmhwn", embed, guide)
        aw = aw.max(dim=-1)[0]
        aw = aw / (self.hc**0.5)
        aw = aw + self.bias[None, :, None, None]
        aw = aw.sigmoid() * self.scale

        x = self.proj_conv(x)
        x = x.view(bs, self.nh, -1, h, w)
        x = x * aw.unsqueeze(2)
        return x.view(bs, -1, h, w)


class C2fAttn(nn.Module):
    """C2f module with an additional attn module."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        ec: int = 128,
        nh: int = 1,
        gc: int = 512,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
    ):
        """Initialize C2f module with attention mechanism.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            ec (int): Embedding channels for attention.
            nh (int): Number of heads for attention.
            gc (int): Guide channels for attention.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((3 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.attn = MaxSigmoidAttnBlock(self.c, self.c, gc=gc, ec=ec, nh=nh)

    def forward(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass through C2f layer with attention.

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor for attention.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk().

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor for attention.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))


class ImagePoolingAttn(nn.Module):
    """ImagePoolingAttn: Enhance the text embeddings with image-aware information."""

    def __init__(
        self, ec: int = 256, ch: tuple[int, ...] = (), ct: int = 512, nh: int = 8, k: int = 3, scale: bool = False
    ):
        """Initialize ImagePoolingAttn module.

        Args:
            ec (int): Embedding channels.
            ch (tuple): Channel dimensions for feature maps.
            ct (int): Channel dimension for text embeddings.
            nh (int): Number of attention heads.
            k (int): Kernel size for pooling.
            scale (bool): Whether to use learnable scale parameter.
        """
        super().__init__()

        nf = len(ch)
        self.query = nn.Sequential(nn.LayerNorm(ct), nn.Linear(ct, ec))
        self.key = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.value = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.proj = nn.Linear(ec, ct)
        self.scale = nn.Parameter(torch.tensor([0.0]), requires_grad=True) if scale else 1.0
        self.projections = nn.ModuleList([nn.Conv2d(in_channels, ec, kernel_size=1) for in_channels in ch])
        self.im_pools = nn.ModuleList([nn.AdaptiveMaxPool2d((k, k)) for _ in range(nf)])
        self.ec = ec
        self.nh = nh
        self.nf = nf
        self.hc = ec // nh
        self.k = k

    def forward(self, x: list[torch.Tensor], text: torch.Tensor) -> torch.Tensor:
        """Forward pass of ImagePoolingAttn.

        Args:
            x (list[torch.Tensor]): List of input feature maps.
            text (torch.Tensor): Text embeddings.

        Returns:
            (torch.Tensor): Enhanced text embeddings.
        """
        bs = x[0].shape[0]
        assert len(x) == self.nf
        num_patches = self.k**2
        x = [pool(proj(x)).view(bs, -1, num_patches) for (x, proj, pool) in zip(x, self.projections, self.im_pools)]
        x = torch.cat(x, dim=-1).transpose(1, 2)
        q = self.query(text)
        k = self.key(x)
        v = self.value(x)

        # q = q.reshape(1, text.shape[1], self.nh, self.hc).repeat(bs, 1, 1, 1)
        q = q.reshape(bs, -1, self.nh, self.hc)
        k = k.reshape(bs, -1, self.nh, self.hc)
        v = v.reshape(bs, -1, self.nh, self.hc)

        aw = torch.einsum("bnmc,bkmc->bmnk", q, k)
        aw = aw / (self.hc**0.5)
        aw = F.softmax(aw, dim=-1)

        x = torch.einsum("bmnk,bkmc->bnmc", aw, v)
        x = self.proj(x.reshape(bs, -1, self.ec))
        return x * self.scale + text


class ContrastiveHead(nn.Module):
    """Implements contrastive learning head for region-text similarity in vision-language models."""

    def __init__(self):
        """Initialize ContrastiveHead with region-text similarity parameters."""
        super().__init__()
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.tensor(1 / 0.07).log())

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Forward function of contrastive learning.

        Args:
            x (torch.Tensor): Image features.
            w (torch.Tensor): Text features.

        Returns:
            (torch.Tensor): Similarity scores.
        """
        x = F.normalize(x, dim=1, p=2)
        w = F.normalize(w, dim=-1, p=2)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class BNContrastiveHead(nn.Module):
    """Batch Norm Contrastive Head using batch norm instead of l2-normalization.

    Args:
        embed_dims (int): Embed dimensions of text and image features.
    """

    def __init__(self, embed_dims: int):
        """Initialize BNContrastiveHead.

        Args:
            embed_dims (int): Embedding dimensions for features.
        """
        super().__init__()
        self.norm = nn.BatchNorm2d(embed_dims)
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        # use -1.0 is more stable
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))

    def fuse(self):
        """Fuse the batch normalization layer in the BNContrastiveHead module."""
        del self.norm
        del self.bias
        del self.logit_scale
        self.forward = self.forward_fuse

    @staticmethod
    def forward_fuse(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Passes image features through unchanged after fusing."""
        return x

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Forward function of contrastive learning with batch normalization.

        Args:
            x (torch.Tensor): Image features.
            w (torch.Tensor): Text features.

        Returns:
            (torch.Tensor): Similarity scores.
        """
        x = self.norm(x)
        w = F.normalize(w, dim=-1, p=2)

        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class RepBottleneck(Bottleneck):
    """Rep bottleneck."""

    def __init__(
        self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5
    ):
        """Initialize RepBottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            g (int): Groups for convolutions.
            k (tuple): Kernel sizes for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = RepConv(c1, c_, k[0], 1)


class RepCSP(C3):
    """Repeatable Cross Stage Partial Network (RepCSP) module for efficient feature extraction."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize RepCSP layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of RepBottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))


class RepNCSPELAN4(nn.Module):
    """CSP-ELAN."""

    def __init__(self, c1: int, c2: int, c3: int, c4: int, n: int = 1):
        """Initialize CSP-ELAN layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            c4 (int): Intermediate channels for RepCSP.
            n (int): Number of RepCSP blocks.
        """
        super().__init__()
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepCSP(c3 // 2, c4, n), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepCSP(c4, c4, n), Conv(c4, c4, 3, 1))
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through RepNCSPELAN4 layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


class ELAN1(RepNCSPELAN4):
    """ELAN1 module with 4 convolutions."""

    def __init__(self, c1: int, c2: int, c3: int, c4: int):
        """Initialize ELAN1 layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            c4 (int): Intermediate channels for convolutions.
        """
        super().__init__(c1, c2, c3, c4)
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)


class AConv(nn.Module):
    """AConv."""

    def __init__(self, c1: int, c2: int):
        """Initialize AConv module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 3, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through AConv layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        return self.cv1(x)


class ADown(nn.Module):
    """ADown."""

    def __init__(self, c1: int, c2: int):
        """Initialize ADown module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ADown layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = torch.nn.functional.max_pool2d(x2, 3, 2, 1)
        x2 = self.cv2(x2)
        return torch.cat((x1, x2), 1)


class SPPELAN(nn.Module):
    """SPP-ELAN."""

    def __init__(self, c1: int, c2: int, c3: int, k: int = 5):
        """Initialize SPP-ELAN block.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            k (int): Kernel size for max pooling.
        """
        super().__init__()
        self.c = c3
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv3 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv4 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv5 = Conv(4 * c3, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through SPPELAN layer."""
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3, self.cv4])
        return self.cv5(torch.cat(y, 1))


class CBLinear(nn.Module):
    """CBLinear."""

    def __init__(self, c1: int, c2s: list[int], k: int = 1, s: int = 1, p: int | None = None, g: int = 1):
        """Initialize CBLinear module.

        Args:
            c1 (int): Input channels.
            c2s (list[int]): List of output channel sizes.
            k (int): Kernel size.
            s (int): Stride.
            p (int | None): Padding.
            g (int): Groups.
        """
        super().__init__()
        self.c2s = c2s
        self.conv = nn.Conv2d(c1, sum(c2s), k, s, autopad(k, p), groups=g, bias=True)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass through CBLinear layer."""
        return self.conv(x).split(self.c2s, dim=1)


class CBFuse(nn.Module):
    """CBFuse."""

    def __init__(self, idx: list[int]):
        """Initialize CBFuse module.

        Args:
            idx (list[int]): Indices for feature selection.
        """
        super().__init__()
        self.idx = idx

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        """Forward pass through CBFuse layer.

        Args:
            xs (list[torch.Tensor]): List of input tensors.

        Returns:
            (torch.Tensor): Fused output tensor.
        """
        target_size = xs[-1].shape[2:]
        res = [F.interpolate(x[self.idx[i]], size=target_size, mode="nearest") for i, x in enumerate(xs[:-1])]
        return torch.sum(torch.stack(res + xs[-1:]), dim=0)


class C3f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize CSP bottleneck layer with three convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv((2 + n) * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(c_, c_, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through C3f layer."""
        y = [self.cv2(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv3(torch.cat(y, 1))


class C3k2(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        """Initialize C3k2 module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of blocks.
            c3k (bool): Whether to use C3k blocks.
            e (float): Expansion ratio.
            attn (bool): Whether to use attention blocks.
            g (int): Groups for convolutions.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            nn.Sequential(
                Bottleneck(self.c, self.c, shortcut, g),
                PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
            )
            if attn
            else C3k(self.c, self.c, 2, shortcut, g)
            if c3k
            else Bottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )


class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5, k: int = 3):
        """Initialize C3k module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
            k (int): Kernel size.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))


class RepVGGDW(torch.nn.Module):
    """RepVGGDW is a class that represents a depth-wise convolutional block in RepVGG architecture."""

    def __init__(self, ed: int) -> None:
        """Initialize RepVGGDW module.

        Args:
            ed (int): Input and output channels.
        """
        super().__init__()
        self.conv = Conv(ed, ed, 7, 1, 3, g=ed, act=False)
        self.conv1 = Conv(ed, ed, 3, 1, 1, g=ed, act=False)
        self.dim = ed
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass of the RepVGGDW block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth-wise convolution.
        """
        return self.act(self.conv(x) + self.conv1(x))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass of the fused RepVGGDW block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth-wise convolution.
        """
        return self.act(self.conv(x))

    @torch.no_grad()
    def fuse(self):
        """Fuse the convolutional layers in the RepVGGDW block.

        This method fuses the convolutional layers and updates the weights and biases accordingly.
        """
        if not hasattr(self, "conv1"):
            return  # already fused
        conv = fuse_conv_and_bn(self.conv.conv, self.conv.bn)
        conv1 = fuse_conv_and_bn(self.conv1.conv, self.conv1.bn)

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = torch.nn.functional.pad(conv1_w, [2, 2, 2, 2])

        final_conv_w = conv_w + conv1_w
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)

        self.conv = conv
        del self.conv1


class CIB(nn.Module):
    """Compact Inverted Block (CIB) module.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        shortcut (bool, optional): Whether to add a shortcut connection. Defaults to True.
        e (float, optional): Scaling factor for the hidden channels. Defaults to 0.5.
        lk (bool, optional): Whether to use RepVGGDW for the third convolutional layer. Defaults to False.
    """

    def __init__(self, c1: int, c2: int, shortcut: bool = True, e: float = 0.5, lk: bool = False):
        """Initialize the CIB module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            e (float): Expansion ratio.
            lk (bool): Whether to use RepVGGDW.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = nn.Sequential(
            Conv(c1, c1, 3, g=c1),
            Conv(c1, 2 * c_, 1),
            RepVGGDW(2 * c_) if lk else Conv(2 * c_, 2 * c_, 3, g=2 * c_),
            Conv(2 * c_, c2, 1),
            Conv(c2, c2, 3, g=c2),
        )

        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the CIB module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return x + self.cv1(x) if self.add else self.cv1(x)


class C2fCIB(C2f):
    """C2fCIB class represents a convolutional block with C2f and CIB modules.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        n (int, optional): Number of CIB modules to stack. Defaults to 1.
        shortcut (bool, optional): Whether to use shortcut connection. Defaults to False.
        lk (bool, optional): Whether to use large kernel. Defaults to False.
        g (int, optional): Number of groups for grouped convolution. Defaults to 1.
        e (float, optional): Expansion ratio for CIB modules. Defaults to 0.5.
    """

    def __init__(
        self, c1: int, c2: int, n: int = 1, shortcut: bool = False, lk: bool = False, g: int = 1, e: float = 0.5
    ):
        """Initialize C2fCIB module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of CIB modules.
            shortcut (bool): Whether to use shortcut connection.
            lk (bool): Whether to use large kernel.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(CIB(self.c, self.c, shortcut, e=1.0, lk=lk) for _ in range(n))


class Attention(nn.Module):
    """Attention module that performs self-attention on the input tensor.

    Args:
        dim (int): The input tensor dimension.
        num_heads (int): The number of attention heads.
        attn_ratio (float): The ratio of the attention key dimension to the head dimension.

    Attributes:
        num_heads (int): The number of attention heads.
        head_dim (int): The dimension of each attention head.
        key_dim (int): The dimension of the attention key.
        scale (float): The scaling factor for the attention scores.
        qkv (Conv): Convolutional layer for computing the query, key, and value.
        proj (Conv): Convolutional layer for projecting the attended values.
        pe (Conv): Convolutional layer for positional encoding.
    """

    format = None

    def __init__(self, dim: int, num_heads: int = 8, attn_ratio: float = 0.5):
        """Initialize multi-head attention module.

        Args:
            dim (int): Input dimension.
            num_heads (int): Number of attention heads.
            attn_ratio (float): Attention ratio for key dimension.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Attention module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor after self-attention.
        """
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )

        if self.format == "coreml" and hasattr(F, "scaled_dot_product_attention"):
            x = F.scaled_dot_product_attention(q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1))
            x = x.transpose(-2, -1).reshape(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        else:
            attn = ((q * self.scale).transpose(-2, -1) @ k).softmax(dim=-1)
            x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """PSABlock class implementing a Position-Sensitive Attention block for neural networks.

    This class encapsulates the functionality for applying multi-head attention and feed-forward neural network layers
    with optional shortcut connections.

    Attributes:
        attn (Attention): Multi-head attention module.
        ffn (nn.Sequential): Feed-forward neural network module.
        add (bool): Flag indicating whether to add shortcut connections.

    Methods:
        forward: Performs a forward pass through the PSABlock, applying attention and feed-forward layers.

    Examples:
        Create a PSABlock and perform a forward pass
        >>> psablock = PSABlock(c=128, attn_ratio=0.5, num_heads=4, shortcut=True)
        >>> input_tensor = torch.randn(1, 128, 32, 32)
        >>> output_tensor = psablock(input_tensor)
    """

    def __init__(self, c: int, attn_ratio: float = 0.5, num_heads: int = 4, shortcut: bool = True) -> None:
        """Initialize the PSABlock.

        Args:
            c (int): Input and output channels.
            attn_ratio (float): Attention ratio for key dimension.
            num_heads (int): Number of attention heads.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__()

        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute a forward pass through PSABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class PSA(nn.Module):
    """PSA class for implementing Position-Sensitive Attention in neural networks.

    This class encapsulates the functionality for applying position-sensitive attention and feed-forward networks to
    input tensors, enhancing feature extraction and processing capabilities.

    Attributes:
        c (int): Number of hidden channels after applying the initial convolution.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c1.
        attn (Attention): Attention module for position-sensitive attention.
        ffn (nn.Sequential): Feed-forward network for further processing.

    Methods:
        forward: Applies position-sensitive attention and feed-forward network to the input tensor.

    Examples:
        Create a PSA module and apply it to an input tensor
        >>> psa = PSA(c1=128, c2=128, e=0.5)
        >>> input_tensor = torch.randn(1, 128, 64, 64)
        >>> output_tensor = psa.forward(input_tensor)
    """

    def __init__(self, c1: int, c2: int, e: float = 0.5):
        """Initialize PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.attn = Attention(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1))
        self.ffn = nn.Sequential(Conv(self.c, self.c * 2, 1), Conv(self.c * 2, self.c, 1, act=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute forward pass in PSA module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class C2PSA(nn.Module):
    """C2PSA module with attention mechanism for enhanced feature extraction and processing.

    This module implements a convolutional block with attention mechanisms to enhance feature extraction and processing
    capabilities. It includes a series of PSABlock modules for self-attention and feed-forward operations.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c1.
        m (nn.Sequential): Sequential container of PSABlock modules for attention and feed-forward operations.

    Methods:
        forward: Performs a forward pass through the C2PSA module, applying attention and feed-forward operations.

    Examples:
        >>> c2psa = C2PSA(c1=256, c2=256, n=3, e=0.5)
        >>> input_tensor = torch.randn(1, 256, 64, 64)
        >>> output_tensor = c2psa(input_tensor)

    Notes:
        This module essentially is the same as PSA module, but refactored to allow stacking more PSABlock modules.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize C2PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through a series of PSA blocks.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class C2fPSA(C2f):
    """C2fPSA module with enhanced feature extraction using PSA blocks.

    This class extends the C2f module by incorporating PSA blocks for improved attention mechanisms and feature
    extraction.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c2.
        m (nn.ModuleList): List of PSABlock modules for feature extraction.

    Methods:
        forward: Performs a forward pass through the C2fPSA module.
        forward_split: Performs a forward pass using split() instead of chunk().

    Examples:
        >>> import torch
        >>> from ultralytics.nn.modules.block import C2fPSA
        >>> model = C2fPSA(c1=64, c2=64, n=3, e=0.5)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> output = model(x)
        >>> print(output.shape)
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize C2fPSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        assert c1 == c2
        super().__init__(c1, c2, n=n, e=e)
        self.m = nn.ModuleList(PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)) for _ in range(n))


class SCDown(nn.Module):
    """SCDown module for downsampling with separable convolutions.

    This module performs downsampling using a combination of pointwise and depthwise convolutions, which helps in
    efficiently reducing the spatial dimensions of the input tensor while maintaining the channel information.

    Attributes:
        cv1 (Conv): Pointwise convolution layer that reduces the number of channels.
        cv2 (Conv): Depthwise convolution layer that performs spatial downsampling.

    Methods:
        forward: Applies the SCDown module to the input tensor.

    Examples:
        >>> import torch
        >>> from ultralytics.nn.modules.block import SCDown
        >>> model = SCDown(c1=64, c2=128, k=3, s=2)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> y = model(x)
        >>> print(y.shape)
        torch.Size([1, 128, 64, 64])
    """

    def __init__(self, c1: int, c2: int, k: int, s: int):
        """Initialize SCDown module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            s (int): Stride.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution and downsampling to the input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Downsampled output tensor.
        """
        return self.cv2(self.cv1(x))


class TorchVision(nn.Module):
    """TorchVision module to allow loading any torchvision model.

    This class provides a way to load a model from the torchvision library, optionally load pre-trained weights, and
    customize the model by truncating or unwrapping layers.

    Args:
        model (str): Name of the torchvision model to load.
        weights (str, optional): Pre-trained weights to load. Default is "DEFAULT".
        unwrap (bool, optional): Unwraps the model to a sequential containing all but the last `truncate` layers.
        truncate (int, optional): Number of layers to truncate from the end if `unwrap` is True. Default is 2.
        split (bool, optional): Returns output from intermediate child modules as list. Default is False.

    Attributes:
        m (nn.Module): The loaded torchvision model, possibly truncated and unwrapped.
    """

    def __init__(
        self, model: str, weights: str = "DEFAULT", unwrap: bool = True, truncate: int = 2, split: bool = False
    ):
        """Load the model and weights from torchvision.

        Args:
            model (str): Name of the torchvision model to load.
            weights (str): Pre-trained weights to load.
            unwrap (bool): Whether to unwrap the model.
            truncate (int): Number of layers to truncate.
            split (bool): Whether to split the output.
        """
        import torchvision  # scope for faster 'import ultralytics'

        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        if unwrap:
            layers = list(self.m.children())
            if isinstance(layers[0], nn.Sequential):  # Second-level for some models like EfficientNet, Swin
                layers = [*list(layers[0].children()), *layers[1:]]
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
            self.split = split
        else:
            self.split = False
            self.m.head = self.m.heads = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor | list[torch.Tensor]): Output tensor or list of tensors.
        """
        if self.split:
            y = [x]
            y.extend(m(y[-1]) for m in self.m)
        else:
            y = self.m(x)
        return y


class AAttn(nn.Module):
    """Area-attention module for YOLO models, providing efficient attention mechanisms.

    This module implements an area-based attention mechanism that processes input features in a spatially-aware manner,
    making it particularly effective for object detection tasks.

    Attributes:
        area (int): Number of areas the feature map is divided into.
        num_heads (int): Number of heads into which the attention mechanism is divided.
        head_dim (int): Dimension of each attention head.
        qkv (Conv): Convolution layer for computing query, key and value tensors.
        proj (Conv): Projection convolution layer.
        pe (Conv): Position encoding convolution layer.

    Methods:
        forward: Applies area-attention to input tensor.

    Examples:
        >>> attn = AAttn(dim=256, num_heads=8, area=4)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = attn(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim: int, num_heads: int, area: int = 1):
        """Initialize an Area-attention module for YOLO models.

        Args:
            dim (int): Number of hidden channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            area (int): Number of areas the feature map is divided into.
        """
        super().__init__()
        self.area = area

        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.all_head_dim = all_head_dim = head_dim * self.num_heads

        self.qkv = Conv(dim, all_head_dim * 3, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)
        self.pe = Conv(all_head_dim, all_head_dim, 7, 1, 3, g=all_head_dim, act=False)

    def __setstate__(self, state):
        """Add missing all_head_dim attribute to old checkpoints."""
        super().__setstate__(state)
        if not hasattr(self, "all_head_dim"):
            self.all_head_dim = self.head_dim * self.num_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through the area-attention.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention.
        """
        B, _, H, W = x.shape
        N = H * W

        qkv = self.qkv(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qkv = qkv.reshape(B * self.area, N // self.area, self.all_head_dim * 3)
            B, N, _ = qkv.shape
        q, k, v = (
            qkv.view(B, N, self.num_heads, self.head_dim * 3)
            .permute(0, 2, 3, 1)
            .split([self.head_dim, self.head_dim, self.head_dim], dim=2)
        )
        attn = (q * (self.head_dim**-0.5)).transpose(-2, -1) @ k
        attn = attn.softmax(dim=-1)
        x = v @ attn.transpose(-2, -1)
        x = x.permute(0, 3, 1, 2)
        v = v.permute(0, 3, 1, 2)

        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, self.all_head_dim)
            v = v.reshape(B // self.area, N * self.area, self.all_head_dim)
            B, N, _ = x.shape

        x = x.reshape(B, H, W, self.all_head_dim).permute(0, 3, 1, 2).contiguous()
        v = v.reshape(B, H, W, self.all_head_dim).permute(0, 3, 1, 2).contiguous()

        x = x + self.pe(v)
        return self.proj(x)


class ABlock(nn.Module):
    """Area-attention block module for efficient feature extraction in YOLO models.

    This module implements an area-attention mechanism combined with a feed-forward network for processing feature maps.
    It uses a novel area-based attention approach that is more efficient than traditional self-attention while
    maintaining effectiveness.

    Attributes:
        attn (AAttn): Area-attention module for processing spatial features.
        mlp (nn.Sequential): Multi-layer perceptron for feature transformation.

    Methods:
        _init_weights: Initializes module weights using truncated normal distribution.
        forward: Applies area-attention and feed-forward processing to input tensor.

    Examples:
        >>> block = ABlock(dim=256, num_heads=8, mlp_ratio=1.2, area=1)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = block(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 1.2, area: int = 1):
        """Initialize an Area-attention block module.

        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            area (int): Number of areas the feature map is divided into.
        """
        super().__init__()

        self.attn = AAttn(dim, num_heads=num_heads, area=area)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(Conv(dim, mlp_hidden_dim, 1), Conv(mlp_hidden_dim, dim, 1, act=False))

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        """Initialize weights using a truncated normal distribution.

        Args:
            m (nn.Module): Module to initialize.
        """
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention and feed-forward processing.
        """
        x = x + self.attn(x)
        return x + self.mlp(x)


class A2C2f(nn.Module):
    """Area-Attention C2f module for enhanced feature extraction with area-based attention mechanisms.

    This module extends the C2f architecture by incorporating area-attention and ABlock layers for improved feature
    processing. It supports both area-attention and standard convolution modes.

    Attributes:
        cv1 (Conv): Initial 1x1 convolution layer that reduces input channels to hidden channels.
        cv2 (Conv): Final 1x1 convolution layer that processes concatenated features.
        gamma (nn.Parameter | None): Learnable parameter for residual scaling when using area attention.
        m (nn.ModuleList): List of either ABlock or C3k modules for feature processing.

    Methods:
        forward: Processes input through area-attention or standard convolution pathway.

    Examples:
        >>> m = A2C2f(512, 512, n=1, a2=True, area=1)
        >>> x = torch.randn(1, 512, 32, 32)
        >>> output = m(x)
        >>> print(output.shape)
        torch.Size([1, 512, 32, 32])
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        a2: bool = True,
        area: int = 1,
        residual: bool = False,
        mlp_ratio: float = 2.0,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
    ):
        """Initialize Area-Attention C2f module.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            n (int): Number of ABlock or C3k modules to stack.
            a2 (bool): Whether to use area attention blocks. If False, uses C3k blocks instead.
            area (int): Number of areas the feature map is divided into.
            residual (bool): Whether to use residual connections with learnable gamma parameter.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            e (float): Channel expansion ratio for hidden channels.
            g (int): Number of groups for grouped convolutions.
            shortcut (bool): Whether to use shortcut connections in C3k blocks.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock must be a multiple of 32."

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        self.gamma = nn.Parameter(0.01 * torch.ones(c2), requires_grad=True) if a2 and residual else None
        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock(c_, c_ // 32, mlp_ratio, area) for _ in range(2)))
            if a2
            else C3k(c_, c_, 2, shortcut, g)
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through A2C2f layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        y = self.cv2(torch.cat(y, 1))
        if self.gamma is not None:
            return x + self.gamma.view(-1, self.gamma.shape[0], 1, 1) * y
        return y


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network for transformer-based architectures."""

    def __init__(self, gc: int, ec: int, e: int = 4) -> None:
        """Initialize SwiGLU FFN with input dimension, output dimension, and expansion factor.

        Args:
            gc (int): Guide channels.
            ec (int): Embedding channels.
            e (int): Expansion factor.
        """
        super().__init__()
        self.w12 = nn.Linear(gc, e * ec)
        self.w3 = nn.Linear(e * ec // 2, ec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU transformation to input features."""
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(hidden)


class Residual(nn.Module):
    """Residual connection wrapper for neural network modules."""

    def __init__(self, m: nn.Module) -> None:
        """Initialize residual module with the wrapped module.

        Args:
            m (nn.Module): Module to wrap with residual connection.
        """
        super().__init__()
        self.m = m
        nn.init.zeros_(self.m.w3.bias)
        # For models with l scale, please change the initialization to
        # nn.init.constant_(self.m.w3.weight, 1e-6)
        nn.init.zeros_(self.m.w3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual connection to input features."""
        return x + self.m(x)


class SAVPE(nn.Module):
    """Spatial-Aware Visual Prompt Embedding module for feature enhancement."""

    def __init__(self, ch: list[int], c3: int, embed: int):
        """Initialize SAVPE module with channels, intermediate channels, and embedding dimension.

        Args:
            ch (list[int]): List of input channel dimensions.
            c3 (int): Intermediate channels.
            embed (int): Embedding dimension.
        """
        super().__init__()
        self.cv1 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c3, 3), Conv(c3, c3, 3), nn.Upsample(scale_factor=i * 2) if i in {1, 2} else nn.Identity()
            )
            for i, x in enumerate(ch)
        )

        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 1), nn.Upsample(scale_factor=i * 2) if i in {1, 2} else nn.Identity())
            for i, x in enumerate(ch)
        )

        self.c = 16
        self.cv3 = nn.Conv2d(3 * c3, embed, 1)
        self.cv4 = nn.Conv2d(3 * c3, self.c, 3, padding=1)
        self.cv5 = nn.Conv2d(1, self.c, 3, padding=1)
        self.cv6 = nn.Sequential(Conv(2 * self.c, self.c, 3), nn.Conv2d(self.c, self.c, 3, padding=1))

    def forward(self, x: list[torch.Tensor], vp: torch.Tensor) -> torch.Tensor:
        """Process input features and visual prompts to generate enhanced embeddings."""
        y = [self.cv2[i](xi) for i, xi in enumerate(x)]
        y = self.cv4(torch.cat(y, dim=1))

        x = [self.cv1[i](xi) for i, xi in enumerate(x)]
        x = self.cv3(torch.cat(x, dim=1))

        B, C, H, W = x.shape

        Q = vp.shape[1]

        x = x.view(B, C, -1)

        y = y.reshape(B, 1, self.c, H, W).expand(-1, Q, -1, -1, -1).reshape(B * Q, self.c, H, W)
        vp = vp.reshape(B, Q, 1, H, W).reshape(B * Q, 1, H, W)

        y = self.cv6(torch.cat((y, self.cv5(vp)), dim=1))

        y = y.reshape(B, Q, self.c, -1)
        vp = vp.reshape(B, Q, 1, -1)

        score = y * vp + torch.logical_not(vp) * torch.finfo(y.dtype).min
        score = F.softmax(score, dim=-1).to(y.dtype)
        aggregated = score.transpose(-2, -3) @ x.reshape(B, self.c, C // self.c, -1).transpose(-1, -2)

        return F.normalize(aggregated.transpose(-2, -3).reshape(B, Q, -1), dim=-1, p=2)


class Proto26(Proto):
    """Ultralytics YOLO26 models mask Proto module for segmentation models."""

    def __init__(self, ch: tuple = (), c_: int = 256, c2: int = 32, nc: int = 80):
        """Initialize the Ultralytics YOLO models mask Proto module with specified number of protos and masks.

        Args:
            ch (tuple): Tuple of channel sizes from backbone feature maps.
            c_ (int): Intermediate channels.
            c2 (int): Output channels (number of protos).
            nc (int): Number of classes for semantic segmentation.
        """
        super().__init__(c_, c_, c2)
        self.feat_refine = nn.ModuleList(Conv(x, ch[0], k=1) for x in ch[1:])
        self.feat_fuse = Conv(ch[0], c_, k=3)
        self.semseg = nn.Sequential(Conv(ch[0], c_, k=3), Conv(c_, c_, k=3), nn.Conv2d(c_, nc, 1))

    def forward(self, x: torch.Tensor, return_semantic: bool = True) -> torch.Tensor:
        """Perform a forward pass by fusing multi-scale feature maps and generating proto masks."""
        feat = x[0]
        for i, f in enumerate(self.feat_refine):
            up_feat = f(x[i + 1])
            # Constant scale (P4/P5 -> P3) keeps the upsample static for dynamic-shape CoreML export
            up_feat = F.interpolate(up_feat, scale_factor=2 ** (i + 1), mode="nearest")
            feat = feat + up_feat
        p = super().forward(self.feat_fuse(feat))
        if self.training and return_semantic:
            semantic = self.semseg(feat)
            return (p, semantic)
        return p

    def fuse(self):
        """Fuse the model for inference by removing the semantic segmentation head."""
        self.semseg = None


class RealNVP(nn.Module):
    """RealNVP: a flow-based generative model.

    References:
        https://arxiv.org/abs/1605.08803
        https://github.com/open-mmlab/mmpose/blob/main/mmpose/models/utils/realnvp.py
    """

    @staticmethod
    def nets():
        """Get the scale model in a single invertible mapping."""
        return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2), nn.Tanh())

    @staticmethod
    def nett():
        """Get the translation model in a single invertible mapping."""
        return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))

    def __init__(self):
        super().__init__()

        # loc/cov are no longer read (the prior is the closed-form standard normal in log_prob) but stay registered so
        # checkpoints saved before 8.4.126 still resume: the EMA state is loaded strictly.
        self.register_buffer("loc", torch.zeros(2))
        self.register_buffer("cov", torch.eye(2))
        self.register_buffer("mask", torch.tensor([[0, 1], [1, 0]] * 3, dtype=torch.float32))

        self.s = torch.nn.ModuleList([self.nets() for _ in range(len(self.mask))])
        self.t = torch.nn.ModuleList([self.nett() for _ in range(len(self.mask))])
        self.init_weights()

    def init_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)

    def backward_p(self, x):
        """Apply mapping from the data space to the latent space and calculate the log determinant of the Jacobian
        matrix.
        """
        log_det_jacob, z = x.new_zeros(x.shape[0]), x
        for i in reversed(range(len(self.t))):
            z_ = self.mask[i] * z
            s = self.s[i](z_) * (1 - self.mask[i])
            t = self.t[i](z_) * (1 - self.mask[i])
            z = (1 - self.mask[i]) * (z - t) * torch.exp(-s) + z_
            log_det_jacob -= s.sum(dim=1)
        return z, log_det_jacob

    def log_prob(self, x):
        """Calculate the log probability of given sample in data space."""
        if x.dtype == torch.float32 and self.s[0][0].weight.dtype != torch.float32:
            self.float()
        z, log_det = self.backward_p(x)
        # Closed-form log N(z; 0, I) in 2-D; fp32 keeps z**2 from overflowing under AMP.
        return -0.5 * (z.float() ** 2).sum(-1) - math.log(2 * math.pi) + log_det
