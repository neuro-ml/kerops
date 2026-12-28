import triton
import triton.language as tl

from ..voxel_blocks import block_offsets


@triton.jit
def _AddStats_cl3d_impl(
    X_ptr,
    Y_ptr,
    Out_ptr,
    Mean_ptr,
    Sqmean_ptr,
    stats_stride,
    stats_voxels,
    voxels,
    num_channels: tl.constexpr,
    block_voxels: tl.constexpr,
):
    offset, mask, stats_offset = block_offsets(voxels, stats_stride, num_channels, block_voxels)

    x = tl.load(X_ptr + offset, mask=mask, other=0)
    y = tl.load(Y_ptr + offset, mask=mask, other=0)
    output = (x + y).to(tl.float32)
    tl.store(Out_ptr + offset, output, mask=mask)

    mean = tl.sum(output, axis=0) / stats_voxels
    sqmean = tl.sum(output * output, axis=0) / stats_voxels

    tl.atomic_add(Mean_ptr + stats_offset, mean, sem='relaxed')
    tl.atomic_add(Sqmean_ptr + stats_offset, sqmean, sem='relaxed')


@triton.jit
def _AddStats_cl3d_backward_impl(
    Addgrad_ptr,
    Meangrad_ptr,
    Sqmeangrad_ptr,
    Sum_ptr,
    Outputgrad_ptr,
    stats_stride,
    stats_voxels,
    voxels,
    num_channels: tl.constexpr,
    block_voxels: tl.constexpr,
):
    offset, mask, stats_offset = block_offsets(voxels, stats_stride, num_channels, block_voxels)

    sum = tl.load(Sum_ptr + offset, mask=mask, other=0.0)
    add_grad = tl.load(Addgrad_ptr + offset, mask=mask, other=0.0)
    mean_grad = tl.load(Meangrad_ptr + stats_offset)[None, :]
    sqmean_grad = tl.load(Sqmeangrad_ptr + stats_offset)[None, :]

    sqmean_grad_part = 2 * sum.to(tl.float32) * sqmean_grad / stats_voxels
    mean_grad_part = mean_grad / stats_voxels

    grad = add_grad + sqmean_grad_part + mean_grad_part
    tl.store(Outputgrad_ptr + offset, grad.to(tl.float16), mask=mask)
