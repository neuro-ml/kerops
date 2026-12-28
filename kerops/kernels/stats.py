import triton
import triton.language as tl

from ..voxel_blocks import block_offsets


@triton.jit
def _Stats_cl3d_impl(
    X_ptr,
    Mean_ptr,
    Sqmean_ptr,
    stats_stride,
    stats_voxels,
    voxels,
    num_channels: tl.constexpr,
    block_voxels: tl.constexpr,
):
    offset, mask, stats_offset = block_offsets(voxels, stats_stride, num_channels, block_voxels)

    x = tl.load(X_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / stats_voxels
    sqmean = tl.sum(x * x, axis=0) / stats_voxels

    tl.atomic_add(Mean_ptr + stats_offset, mean, sem='relaxed')
    tl.atomic_add(Sqmean_ptr + stats_offset, sqmean, sem='relaxed')


@triton.jit
def _Stats_cl3d_backward_impl(
    X_ptr,
    Meangrad_ptr,
    Sqmeangrad_ptr,
    Outputgrad_ptr,
    stats_stride,
    stats_voxels,
    voxels,
    num_channels: tl.constexpr,
    block_voxels: tl.constexpr,
):
    offset, mask, stats_offset = block_offsets(voxels, stats_stride, num_channels, block_voxels)

    x = tl.load(X_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    mean_grad = tl.load(Meangrad_ptr + stats_offset)[None, :]
    sqmean_grad = tl.load(Sqmeangrad_ptr + stats_offset)[None, :]

    grad = (2 * x * sqmean_grad / stats_voxels) + (mean_grad / stats_voxels)
    tl.store(Outputgrad_ptr + offset, grad, mask=mask)
