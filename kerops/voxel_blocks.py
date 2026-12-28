"""How ops split an activation between programs, and how their per-channel stats are laid out.

A program takes a block of voxels of one sample; the grid is (blocks of a sample, samples).
Stats are [C], of the whole batch, or [N, C], per sample."""

from math import floor, log2

import torch
import triton
import triton.language as tl

from .utils import cdiv


def split_voxels(x, block_bytes):
    """Voxels of a sample, voxels of a block and the grid."""
    num_samples, num_channels = x.shape[:2]
    voxels = x[0, 0].numel()
    block_voxels = 2 ** floor(log2(min(block_bytes // x.element_size() // num_channels, voxels)))
    return voxels, block_voxels, (cdiv(voxels, block_voxels), num_samples)


def zero_stats(x, per_sample):
    """Mean and mean of squares to accumulate into."""
    shape = x.shape[:2] if per_sample else x.shape[1:2]
    mean, sqmean = (torch.zeros(shape, dtype=torch.float32, device=x.device) for _ in range(2))
    return mean, sqmean


def stats_layout(x, first, second):
    """Step from the stats of a sample to those of the next, and how many voxels each of them covers."""
    assert first.shape == second.shape
    assert first.shape in (x.shape[:2], x.shape[1:2])
    assert first.is_contiguous()
    assert second.is_contiguous()
    return x.shape[1] if first.ndim == 2 else 0, x.numel() // first.numel()


@triton.jit
def block_offsets(voxels, stats_stride, num_channels: tl.constexpr, block_voxels: tl.constexpr):
    """Offsets and mask of the program's [block_voxels, C] activations, and offsets of the C stats they belong to."""
    block = tl.program_id(0)
    sample = tl.program_id(1)

    channels_offset = tl.arange(0, num_channels)
    voxels_offset = tl.arange(0, block_voxels)
    offset = (sample * voxels + block * block_voxels) * num_channels
    offset = offset + voxels_offset[:, None] * num_channels + channels_offset[None, :]
    mask = (voxels_offset < voxels - block * block_voxels)[:, None]
    return offset, mask, sample * stats_stride + channels_offset
