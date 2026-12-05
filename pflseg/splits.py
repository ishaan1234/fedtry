"""Split specifications: which parameters each site keeps local.

encoder_local equals in_local_5 and decoder_local equals out_local_5 (kept under
both names for readability). out_local_1..9 together with fedavg and local are
every split that federates a prefix of the network and keeps the rest local,
the search space of prefix-only methods such as PLayer-FL.

A split is a set of blocks kept local, plus an optional flag that keeps every
normalization layer local regardless of block. Everything else is federated.
"Normalization layer" covers its affine parameters and, with batch norm, its
running statistics (so norm_local with batch norm is FedBN).
"""
from __future__ import annotations

from dataclasses import dataclass

from .model import ALL_BLOCKS, BLOCKS, block_of, is_norm_param

_ENC = ("stem", "enc1", "enc2", "enc3", "bottleneck")
_DEC = ("dec1", "dec2", "dec3", "dec4", "head")


@dataclass(frozen=True)
class Split:
    name: str
    local_blocks: frozenset[str] = frozenset()
    local_norm: bool = False
    norm_blocks: frozenset[str] = frozenset()  # blocks whose normalization layers alone are local

    def __post_init__(self):
        unknown = (set(self.local_blocks) | set(self.norm_blocks)) - set(ALL_BLOCKS)
        if unknown:
            raise ValueError(f"unknown blocks: {sorted(unknown)}")

    def is_local(self, param_name: str, norm_names=None) -> bool:
        """norm_names: the network's normalization tensors (default: found by name)."""
        is_norm = param_name in norm_names if norm_names is not None else is_norm_param(param_name)
        if self.local_norm and is_norm:
            return True
        if is_norm and block_of(param_name) in self.norm_blocks:
            return True
        return block_of(param_name) in self.local_blocks

    def shared_names(self, param_names, norm_names=None) -> frozenset[str]:
        return frozenset(n for n in param_names if not self.is_local(n, norm_names))

    def local_names(self, param_names, norm_names=None) -> frozenset[str]:
        return frozenset(n for n in param_names if self.is_local(n, norm_names))


def _mk(name, blocks=(), norm=False):
    return Split(name, frozenset(blocks), norm)


def all_splits() -> dict[str, Split]:
    """Every split in the study grid, keyed by name."""
    s = [
        _mk("fedavg"),                                   # everything shared
        _mk("local", ALL_BLOCKS),                        # nothing shared
        _mk("fusion_local", ("fusion",)),                # late-fusion network only
        _mk("norm_local", norm=True),                    # FedBN-style
        _mk("bottleneck_local", ("bottleneck",)),
        # Non-prefix shapes.
        _mk("stem_head_local", ("stem", "head")),        # shared middle
        _mk("stem_norm_local", ("stem",), norm=True),
        _mk("encoder_local", _ENC),                      # shared decoder
        _mk("decoder_local", _DEC),                      # shared encoder
        # Parameter-matched pair (128 parameters each): the normalization layers of the
        # first block versus those of the last decoder stage, so location is tested
        # with the number of local parameters held fixed.
        Split("norm_only_stem", norm_blocks=frozenset({"stem"})),
        Split("norm_only_dec4", norm_blocks=frozenset({"dec4"})),
    ]
    # Input side local, growing deeper (LG-FedAvg style).
    for k in range(1, len(_ENC) + 1):
        s.append(_mk(f"in_local_{k}", _ENC[:k]))
    # Output side local, growing deeper (FedPer style). out_local_1 is the head only.
    for k in range(1, len(_DEC) + 1):
        s.append(_mk(f"out_local_{k}", _DEC[len(_DEC) - k:]))
    # Deeper suffixes (only a prefix of the encoder shared): with fedavg, local and
    # out_local_1..5 these complete the prefix-federated search space.
    for k in range(len(_DEC) + 1, len(BLOCKS)):
        s.append(_mk(f"out_local_{k}", BLOCKS[len(BLOCKS) - k:]))
    return {x.name: x for x in s}
