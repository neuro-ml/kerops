import torch
from triton import next_power_of_2

from ..kernels.stats import _Stats_cl3d_backward_impl, _Stats_cl3d_impl
from ..settings import ConfiguredFunction
from ..voxel_blocks import split_voxels, stats_layout, zero_stats


@ConfiguredFunction.configure()
def Stats(x, per_sample=False, /, *, l1_cache_bytes=65536, num_warps=4):
    """Mean and mean of squares, [N, C] if per_sample else [C]."""
    num_channels = x.shape[1]
    assert x.ndim == 5
    assert num_channels == next_power_of_2(num_channels)
    assert x.dtype == torch.float16
    assert x.is_contiguous(memory_format=torch.channels_last_3d)

    voxels, block_voxels, grid = split_voxels(x, l1_cache_bytes)
    mean, sqmean = zero_stats(x, per_sample)
    stats_stride, stats_voxels = stats_layout(x, mean, sqmean)

    _Stats_cl3d_impl[grid](
        x,
        mean,
        sqmean,
        stats_stride,
        stats_voxels,
        voxels,
        num_channels=num_channels,
        block_voxels=block_voxels,
        num_warps=num_warps,
    )
    return mean, sqmean


@ConfiguredFunction.configure()
def StatsBackward(x, mean_grad, sqmean_grad, /, *, l1_cache_bytes=16384, num_warps=8):
    num_channels = x.shape[1]
    assert x.ndim == 5
    assert num_channels == next_power_of_2(num_channels)
    assert x.dtype == torch.float16
    assert x.is_contiguous(memory_format=torch.channels_last_3d)

    voxels, block_voxels, grid = split_voxels(x, l1_cache_bytes)
    stats_stride, stats_voxels = stats_layout(x, mean_grad, sqmean_grad)
    output_grad = torch.empty_like(x)

    _Stats_cl3d_backward_impl[grid](
        x,
        mean_grad,
        sqmean_grad,
        output_grad,
        stats_stride,
        stats_voxels,
        voxels,
        num_channels=num_channels,
        block_voxels=block_voxels,
        num_warps=num_warps,
    )
    return output_grad
