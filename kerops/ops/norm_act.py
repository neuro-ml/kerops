from math import floor, log2

import torch
from triton import next_power_of_2

from ..kernels.norm_act import ACTIVATIONS, _ApplyNormAct_cl3d_backward_impl, _ApplyNormAct_cl3d_impl
from ..settings import ConfiguredFunction
from ..utils import cdiv


def check_inputs(x, weight, bias, activation):
    num_channels = x.shape[1]
    assert x.ndim == 5
    assert num_channels == next_power_of_2(num_channels)
    assert x.dtype == torch.float16
    assert x.is_contiguous(memory_format=torch.channels_last_3d)
    assert weight.shape == bias.shape == x.shape[:2]
    assert weight.dtype == bias.dtype == torch.float32
    assert weight.is_contiguous()
    assert bias.is_contiguous()
    assert activation in ACTIVATIONS


def split_voxels(x, l1_cache_bytes):
    """Voxels of a sample, voxels of a block and the launch grid (blocks of a sample, samples)."""
    num_samples, num_channels = x.shape[:2]
    voxels = x[0, 0].numel()
    block_voxels = 2 ** floor(log2(min(l1_cache_bytes // x.element_size() // num_channels, voxels)))
    return voxels, block_voxels, (cdiv(voxels, block_voxels), num_samples)


@ConfiguredFunction.configure()
def ApplyNormAct(x, weight, bias, activation, slope=0.01, /, *, l1_cache_bytes=65536, num_warps=8):
    """activation(x * weight + bias) with weight and bias of [N, C]; slope is used by leaky_relu only."""
    check_inputs(x, weight, bias, activation)
    voxels, block_voxels, grid = split_voxels(x, l1_cache_bytes)
    output = torch.empty_like(x)

    _ApplyNormAct_cl3d_impl[grid](
        x,
        weight,
        bias,
        output,
        float(slope),
        voxels,
        num_channels=x.shape[1],
        block_voxels=block_voxels,
        activation=activation,
        num_warps=num_warps,
    )
    return output


@ConfiguredFunction.configure()
def ApplyNormActBackward(x, weight, bias, grad, activation, slope=0.01, /, *, l1_cache_bytes=32768, num_warps=8):
    """Gradients of x, weight and bias, the last two of [N, C]."""
    check_inputs(x, weight, bias, activation)
    assert grad.shape == x.shape
    assert grad.dtype == torch.float16
    assert grad.is_contiguous(memory_format=torch.channels_last_3d)
    voxels, block_voxels, grid = split_voxels(x, l1_cache_bytes)
    x_grad = torch.empty_like(x)
    weight_grad = torch.zeros(x.shape[:2], dtype=torch.float32, device=x.device)
    bias_grad = torch.zeros(x.shape[:2], dtype=torch.float32, device=x.device)

    _ApplyNormAct_cl3d_backward_impl[grid](
        x,
        weight,
        bias,
        grad,
        x_grad,
        weight_grad,
        bias_grad,
        float(slope),
        voxels,
        num_channels=x.shape[1],
        block_voxels=block_voxels,
        activation=activation,
        num_warps=num_warps,
    )
    return x_grad, weight_grad, bias_grad
