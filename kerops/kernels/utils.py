import triton
import triton.language as tl


@triton.jit
def block_offsets(voxels, stats_stride, num_channels: tl.constexpr, block_voxels: tl.constexpr):
    """Offsets and mask of the program's [block_voxels, C] activations, and offsets of the C stats they belong to, on
    a grid of (blocks of a sample, samples)."""
    block = tl.program_id(0)
    sample = tl.program_id(1)

    channels_offset = tl.arange(0, num_channels)
    voxels_offset = tl.arange(0, block_voxels)
    offset = (sample * voxels + block * block_voxels) * num_channels
    offset = offset + voxels_offset[:, None] * num_channels + channels_offset[None, :]
    mask = (voxels_offset < voxels - block * block_voxels)[:, None]
    return offset, mask, sample * stats_stride + channels_offset
