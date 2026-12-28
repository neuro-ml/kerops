import torch
from triton import next_power_of_2

from ..kernels.avgpool import _AvgPoolCeilStats_cl3d_backward_impl, _AvgPoolCeilStats_cl3d_impl
from ..settings import ConfiguredFunction
from ..utils import cdiv, stats_layout, zero_stats


@ConfiguredFunction.configure()
def AvgPoolCeilStats(x, per_sample=False, /, *, l1_cache_bytes=65536, short_row_warps=2, long_row_warps=4):
    """F.avg_pool3d(x, 2, ceil_mode=True), where a side of 1 stays 1, its mean and mean of squares, the last two [N, C]
    if per_sample else [C]."""
    num_channels = x.shape[1]
    input_d = x.shape[-1]
    MAX_SIZE = l1_cache_bytes // x.element_size()  # 32768 for fp16

    assert input_d * num_channels <= MAX_SIZE, f'C * D = {input_d * num_channels} is over {MAX_SIZE}'
    assert num_channels == next_power_of_2(num_channels)
    assert x.ndim == 5
    assert x.dtype == torch.float16
    assert x.is_contiguous(memory_format=torch.channels_last_3d)

    BLOCK_SIZE = next_power_of_2(input_d * num_channels)
    almost_half_d = next_power_of_2(cdiv(input_d, 2))

    out_shape = [x.shape[0], x.shape[1]] + [cdiv(sh, 2) for sh in x.shape[2:]]
    output = torch.empty(out_shape, dtype=torch.float16, device=x.device, memory_format=torch.channels_last_3d)

    grid_batch, _, grid_H, grid_W, _ = output.shape
    # With 2 warps a thread takes 64 registers for a block of 4096 and 180 for 8192: 4 times fewer threads fit an SM.
    num_warps = short_row_warps if BLOCK_SIZE <= 4096 else long_row_warps

    mean, sqmean = zero_stats(output, per_sample)
    stats_stride, stats_voxels = stats_layout(output, mean, sqmean)

    _AvgPoolCeilStats_cl3d_impl[(grid_batch, grid_H, grid_W)](
        X_ptr=x,
        Out_ptr=output,
        Mean_ptr=mean,
        Sqmean_ptr=sqmean,
        h_input=x.shape[2],
        w_input=x.shape[3],
        d_input=x.shape[4],
        d_output=output.shape[-1],
        batch_stride_input=x.stride(0),
        H_stride_input=x.stride(2),
        W_stride_input=x.stride(3),
        batch_stride_output=output.stride(0),
        H_stride_output=output.stride(2),
        W_stride_output=output.stride(3),
        stats_stride=stats_stride,
        stats_voxels=stats_voxels,
        num_channels=num_channels,
        almost_half_d=almost_half_d,
        num_warps=num_warps,
    )
    return output, mean, sqmean


@ConfiguredFunction.configure()
def AvgPoolCeilStatsBackward(
    inpgrad,
    meangrad,
    sqmeangrad,
    output,
    outgrad_shape,
    /,
    *,
    l1_cache_bytes=65536,
    num_warps=4,
):
    MAX_SIZE = l1_cache_bytes // inpgrad.element_size()  # 32768 for fp16
    bsize, num_channels, h_outgrad, w_outgrad, d_outgrad = outgrad_shape
    d_inpgrad = inpgrad.shape[-1]

    assert d_outgrad * num_channels <= MAX_SIZE, f'C * D = {d_outgrad * num_channels} is over {MAX_SIZE}'
    pooled_shape = (bsize, num_channels, cdiv(h_outgrad, 2), cdiv(w_outgrad, 2), cdiv(d_outgrad, 2))
    assert inpgrad.shape == pooled_shape, f'{tuple(inpgrad.shape)} is not {tuple(outgrad_shape)} pooled'
    assert inpgrad.shape == output.shape
    assert inpgrad.ndim == 5
    assert inpgrad.is_contiguous(memory_format=torch.channels_last_3d)
    assert output.is_contiguous(memory_format=torch.channels_last_3d)
    assert num_channels == next_power_of_2(num_channels)
    assert inpgrad.dtype == output.dtype == torch.float16
    assert meangrad.dtype == sqmeangrad.dtype == torch.float32

    almost_half_d = next_power_of_2(cdiv(d_outgrad, 2))

    outgrad_shape = [bsize, num_channels, h_outgrad, w_outgrad, d_outgrad]
    outgrad = torch.empty(
        outgrad_shape, dtype=torch.float16, device=inpgrad.device, memory_format=torch.channels_last_3d
    ).zero_()

    grid_batch, _, grid_H, grid_W, _ = inpgrad.shape
    stats_stride, stats_voxels = stats_layout(inpgrad, meangrad, sqmeangrad)

    _AvgPoolCeilStats_cl3d_backward_impl[(grid_batch, grid_H, grid_W)](
        Inpgrad_ptr=inpgrad,
        Outgrad_ptr=outgrad,
        Output_ptr=output,
        Meangrad_ptr=meangrad,
        Sqmeangrad_ptr=sqmeangrad,
        h_outgrad=h_outgrad,
        w_outgrad=w_outgrad,
        d_outgrad=d_outgrad,
        d_inpgrad=d_inpgrad,
        batch_stride_outgrad=outgrad.stride(0),
        H_stride_outgrad=outgrad.stride(2),
        W_stride_outgrad=outgrad.stride(3),
        batch_stride_inpgrad=inpgrad.stride(0),
        H_stride_inpgrad=inpgrad.stride(2),
        W_stride_inpgrad=inpgrad.stride(3),
        stats_stride=stats_stride,
        stats_voxels=stats_voxels,
        num_channels=num_channels,
        almost_half_d=almost_half_d,
        num_warps=num_warps,
    )
    return outgrad
