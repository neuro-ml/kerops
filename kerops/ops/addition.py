import torch
from triton import next_power_of_2

from ..kernels.addition import _AddStats_cl3d_backward_impl, _AddStats_cl3d_impl
from ..settings import ConfiguredFunction
from ..voxel_blocks import split_voxels, stats_layout, zero_stats


@ConfiguredFunction.configure()
def AddStats(x, y, inplace=False, per_sample=False, /, *, l1_cache_bytes=65536, num_warps=8):
    """x + y, its mean and mean of squares, the last two [N, C] if per_sample else [C]."""
    num_channels = x.shape[1]
    assert x.shape == y.shape
    assert x.ndim == y.ndim == 5
    assert num_channels == next_power_of_2(num_channels)
    assert x.dtype == y.dtype == torch.float16
    assert x.is_contiguous(memory_format=torch.channels_last_3d)
    assert y.is_contiguous(memory_format=torch.channels_last_3d)

    voxels, block_voxels, grid = split_voxels(x, l1_cache_bytes)
    output = x if inplace else torch.empty_like(x)
    mean, sqmean = zero_stats(x, per_sample)
    stats_stride, stats_voxels = stats_layout(x, mean, sqmean)

    _AddStats_cl3d_impl[grid](
        x,
        y,
        output,
        mean,
        sqmean,
        stats_stride,
        stats_voxels,
        voxels,
        num_channels=num_channels,
        block_voxels=block_voxels,
        num_warps=num_warps,
    )
    return output, mean, sqmean


@ConfiguredFunction.configure()
def AddStatsBackward(add_grad, mean_grad, sqmean_grad, add_result, /, *, l1_cache_bytes=65536, num_warps=8):
    num_channels = add_grad.shape[1]
    assert add_result.shape == add_grad.shape
    assert add_grad.ndim == add_result.ndim == 5
    assert num_channels == next_power_of_2(num_channels)
    assert add_grad.dtype == add_result.dtype == torch.float16
    assert add_grad.is_contiguous(memory_format=torch.channels_last_3d)
    assert add_result.is_contiguous(memory_format=torch.channels_last_3d)

    voxels, block_voxels, grid = split_voxels(add_grad, l1_cache_bytes)
    stats_stride, stats_voxels = stats_layout(add_grad, mean_grad, sqmean_grad)
    output_grad = torch.empty_like(add_grad)

    _AddStats_cl3d_backward_impl[grid](
        add_grad,
        mean_grad,
        sqmean_grad,
        add_result,
        output_grad,
        stats_stride,
        stats_voxels,
        voxels,
        num_channels=num_channels,
        block_voxels=block_voxels,
        num_warps=num_warps,
    )
    return output_grad
