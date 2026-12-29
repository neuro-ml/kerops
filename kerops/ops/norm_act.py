import torch
from triton import next_power_of_2

from ..kernels.norm_act import ACTIVATIONS, _ApplyNormAct_cl3d_backward_impl, _ApplyNormAct_cl3d_impl
from ..settings import ConfiguredFunction
from ..utils import split_voxels, stats_layout


def check_inputs(x, weight, bias, activation):
    num_channels = x.shape[1]
    assert x.ndim == 5
    assert num_channels == next_power_of_2(num_channels)
    assert x.dtype == torch.float16
    assert x.is_contiguous(memory_format=torch.channels_last_3d)
    assert activation in ACTIVATIONS, f'{activation} is not one of {ACTIVATIONS}'


@ConfiguredFunction.configure()
def ApplyNormAct(x, weight, bias, activation, slope=0.01, /, *, l1_cache_bytes=4096, num_warps=8):
    """activation(x * weight + bias) with weight and bias of [C] or [N, C]; slope is used by leaky_relu only."""
    check_inputs(x, weight, bias, activation)
    voxels, block_voxels, grid = split_voxels(x, l1_cache_bytes)
    stats_stride, _ = stats_layout(x, weight, bias)
    output = torch.empty_like(x)

    _ApplyNormAct_cl3d_impl[grid](
        x,
        weight,
        bias,
        output,
        float(slope),
        stats_stride,
        voxels,
        num_channels=x.shape[1],
        block_voxels=block_voxels,
        activation=activation,
        num_warps=num_warps,
    )
    return output


@ConfiguredFunction.configure()
def ApplyNormActBackward(x, weight, bias, grad, activation, slope=0.01, /, *, l1_cache_bytes=32768, num_warps=8):
    """Gradients of x, weight and bias, each of the shape of its tensor."""
    check_inputs(x, weight, bias, activation)
    assert grad.shape == x.shape
    assert grad.dtype == torch.float16
    assert weight.dtype == bias.dtype == torch.float32
    assert grad.is_contiguous(memory_format=torch.channels_last_3d)
    voxels, block_voxels, grid = split_voxels(x, l1_cache_bytes)
    stats_stride, _ = stats_layout(x, weight, bias)
    x_grad = torch.empty_like(x)
    weight_grad, bias_grad = torch.zeros_like(weight), torch.zeros_like(bias)

    _ApplyNormAct_cl3d_backward_impl[grid](
        x,
        weight,
        bias,
        grad,
        x_grad,
        weight_grad,
        bias_grad,
        float(slope),
        stats_stride,
        voxels,
        num_channels=x.shape[1],
        block_voxels=block_voxels,
        activation=activation,
        num_warps=num_warps,
    )
    return x_grad, weight_grad, bias_grad
