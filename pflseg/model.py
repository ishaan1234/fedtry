"""The study's networks and the mapping from parameter names to blocks.

The main network follows Manthe et al. (Medical Image Analysis, 2024): MONAI
DynUNet, five resolution levels (32 to 512 channels), instance normalization,
LeakyReLU. One deliberate change: normalization layers carry learnable affine
parameters, so that "normalization kept local" is a testable split.

Controls (``build_model``):

- ``norm="batch"``: batch normalization, whose running statistics are buffers
  that the trainer keeps local or averages along with the layer's parameters
  (FedBN when the normalization layers are local).
- ``arch="segresnet"``: MONAI SegResNet (residual, pre-activation) with the same
  five resolution levels and channel widths, mapped onto the same ten blocks.
- ``fusion="late"``: one encoder per input sequence (stem to enc3), fused at
  every resolution by a learned "fusion" block over the sequences present;
  the default network fuses all sequences at its first convolution.
"""
from __future__ import annotations

import torch
from monai.networks.blocks.dynunet_block import UnetBasicBlock, UnetOutBlock, UnetUpBlock
from monai.networks.nets import DynUNet, SegResNet
from torch import nn

# Blocks in order from input to output. dec1 is the deepest decoder stage.
BLOCKS = ("stem", "enc1", "enc2", "enc3", "bottleneck",
          "dec1", "dec2", "dec3", "dec4", "head")
# Every block of every network, in forward order; "fusion" exists only with fusion="late".
ALL_BLOCKS = BLOCKS[:4] + ("fusion",) + BLOCKS[4:]
FILTERS = (32, 64, 128, 256, 512)
_ACT = ("leakyrelu", {"inplace": True, "negative_slope": 0.01})

_PREFIX_TO_BLOCK = {
    "input_block": "stem",
    "downsamples.0": "enc1",
    "downsamples.1": "enc2",
    "downsamples.2": "enc3",
    "bottleneck": "bottleneck",
    "upsamples.0": "dec1",
    "upsamples.1": "dec2",
    "upsamples.2": "dec3",
    "upsamples.3": "dec4",
    "output_block": "head",
    "fusion": "fusion",
    # SegResNet (five levels): convInit and the full-resolution residual block form the stem.
    "convInit": "stem",
    "down_layers.0": "stem",
    "down_layers.1": "enc1",
    "down_layers.2": "enc2",
    "down_layers.3": "enc3",
    "down_layers.4": "bottleneck",
    "up_samples.0": "dec1", "up_layers.0": "dec1",
    "up_samples.1": "dec2", "up_layers.1": "dec2",
    "up_samples.2": "dec3", "up_layers.2": "dec3",
    "up_samples.3": "dec4", "up_layers.3": "dec4",
    "conv_final": "head",
}

NORMS = {"instance": ("INSTANCE", {"affine": True}), "batch": ("BATCH", {})}


def build_unet(in_channels: int = 4, out_channels: int = 3, norm_name=NORMS["instance"]) -> DynUNet:
    return DynUNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=[3] * 5,
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2] * 4,
        filters=[32, 64, 128, 256, 512],
        norm_name=norm_name,
        act_name=_ACT,
        deep_supervision=False,
        res_block=False,
    )


class LateFusionUNet(nn.Module):
    """DynUNet with one encoder per input sequence and learned fusion at every level.

    Each sequence passes through its own stem and three encoder stages (DynUNet's
    blocks at half width, one input channel each, so four branches cost about what
    the single early-fusion encoder costs in parameters and compute). At each of the
    four levels the features of the sequences present in a sample are pooled (mean
    and max over sequences), and the fusion block (1x1x1 convolution,
    normalization, LeakyReLU) maps them to the level's full width. The bottleneck, decoder and head are
    DynUNet's, fed by the fused features. A sequence is absent in a sample when its
    input channel is all zero (how the trainer marks missing sequences); absent
    sequences are skipped, so they add nothing to the features or the gradients.
    """

    def __init__(self, in_channels: int, out_channels: int, norm=NORMS["instance"]):
        super().__init__()
        f, n_mod = FILTERS, in_channels
        h = [c // 2 for c in f]                                # per-sequence branch widths

        def basic(cin, cout, stride):
            return UnetBasicBlock(3, cin, cout, kernel_size=3, stride=stride, norm_name=norm, act_name=_ACT)

        self.input_block = nn.ModuleList([basic(1, h[0], 1) for _ in range(n_mod)])
        self.downsamples = nn.ModuleList(
            [nn.ModuleList([basic(h[i], h[i + 1], 2) for _ in range(n_mod)]) for i in range(3)])
        self.fusion = nn.ModuleList()
        for c, hc in zip(f[:4], h[:4]):
            self.fusion.append(nn.ModuleDict(dict(
                conv=nn.Conv3d(2 * hc, c, kernel_size=1),
                norm=(nn.InstanceNorm3d(c, affine=True) if norm[0] == "INSTANCE" else nn.BatchNorm3d(c)),
                act=nn.LeakyReLU(0.01, inplace=True))))
        self.bottleneck = basic(f[3], f[4], 2)
        self.upsamples = nn.ModuleList([
            UnetUpBlock(3, f[i + 1], f[i], kernel_size=3, stride=2, upsample_kernel_size=2,
                        norm_name=norm, act_name=_ACT, trans_bias=False) for i in (3, 2, 1, 0)])
        self.output_block = UnetOutBlock(3, f[0], out_channels)

    def _fuse(self, level, feats, avail):
        x = torch.stack(feats, 1)                              # B, M, C, D, H, W
        w = avail[:, :, None, None, None, None].to(x.dtype)
        mean = (x * w).sum(1) / w.sum(1).clamp(min=1)
        mx = torch.where(w > 0, x, torch.full_like(x, -1e4)).amax(1)
        mx = torch.where(w.sum(1) > 0, mx, torch.zeros_like(mx))
        m = self.fusion[level]
        return m["act"](m["norm"](m["conv"](torch.cat([mean, mx], 1))))

    def forward(self, x):
        avail = x.flatten(2).abs().amax(2) > 0                 # B, M
        avail = avail | ~avail.any(1, keepdim=True)            # all-zero window: run every encoder
        present = [m for m in range(x.shape[1]) if bool(avail[:, m].any())]
        sub = avail[:, present]
        hs = [self.input_block[m](x[:, m:m + 1]) for m in present]
        skips = [self._fuse(0, hs, sub)]
        for i in range(3):
            hs = [self.downsamples[i][m](h) for m, h in zip(present, hs)]
            skips.append(self._fuse(i + 1, hs, sub))
        y = self.bottleneck(skips[3])
        for up, s in zip(self.upsamples, reversed(skips)):
            y = up(y, s)
        return self.output_block(y)


def build_model(in_channels: int = 4, out_channels: int = 3, arch: str = "dynunet",
                norm: str = "instance", fusion: str = "early") -> nn.Module:
    """The study's network (arch dynunet, norm instance, fusion early) or a control."""
    nm = NORMS[norm]
    if fusion == "late":
        if arch != "dynunet":
            raise ValueError("late fusion is implemented for dynunet only")
        return LateFusionUNet(in_channels, out_channels, nm)
    if arch == "segresnet":
        return SegResNet(spatial_dims=3, init_filters=FILTERS[0], in_channels=in_channels,
                         out_channels=out_channels, blocks_down=(1, 2, 2, 2, 1), blocks_up=(1, 1, 1, 1),
                         norm=nm, act=_ACT)
    return build_unet(in_channels, out_channels, norm_name=nm)


def model_label(arch: str = "dynunet", norm: str = "instance", fusion: str = "early") -> str:
    """Short name of a network configuration; '' for the study's default network."""
    parts = ([arch] if arch != "dynunet" or norm != "instance" or fusion != "early" else []) + \
        (["bn"] if norm == "batch" else []) + (["late"] if fusion == "late" else [])
    return "-".join(parts)


def norm_state_names(net: nn.Module) -> frozenset[str]:
    """Parameters and buffers that belong to normalization layers, found by module type."""
    kinds = (nn.modules.batchnorm._NormBase, nn.GroupNorm, nn.LayerNorm)
    out = set()
    for mname, mod in net.named_modules(remove_duplicate=True):
        if isinstance(mod, kinds):
            for n, _ in list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False)):
                out.add(f"{mname}.{n}" if mname else n)
    return frozenset(out)


def state_tensors(net: nn.Module) -> dict[str, torch.Tensor]:
    """Live parameters plus floating-point buffers (batch-norm running statistics).

    Integer buffers (num_batches_tracked) are left out: they are unused with a
    fixed momentum, and averaging them is meaningless.
    """
    out = dict(net.named_parameters())
    out.update({n: b for n, b in net.named_buffers() if b.is_floating_point()})
    return out


def block_of(param_name: str) -> str:
    """Block that a parameter (as named by ``named_parameters``) belongs to."""
    for prefix, block in _PREFIX_TO_BLOCK.items():
        if param_name == prefix or param_name.startswith(prefix + "."):
            return block
    raise KeyError(f"parameter {param_name!r} is not in a known block")


def is_norm_param(param_name: str) -> bool:
    """True for the parameters and buffers of a normalization layer, by name.

    Covers DynUNet and the late-fusion network (layers named norm*) and SegResNet
    (also the norm opening its head, conv_final.0). ``norm_state_names`` finds
    the same set from module types; tests check that the two agree.
    """
    parts = param_name.split(".")
    if len(parts) >= 2 and parts[-2].startswith("norm"):
        return True
    return param_name.startswith("conv_final.0.")


def get_params(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Detached copy of every parameter, keyed by its ``named_parameters`` name.

    ``state_dict`` is avoided on purpose: DynUNet registers each block a second
    time under ``skip_layers``, so its state dict lists every tensor twice.
    """
    return {n: p.detach().clone() for n, p in net.named_parameters()}


@torch.no_grad()
def set_params(net: torch.nn.Module, params: dict[str, torch.Tensor],
               only: set[str] | frozenset[str] | None = None) -> None:
    """Copy ``params`` into the network, optionally restricted to names in ``only``."""
    for n, p in net.named_parameters():
        if n in params and (only is None or n in only):
            p.copy_(params[n])
