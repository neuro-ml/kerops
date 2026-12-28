import pytest
import torch
from torch.nn import functional as F

from kerops.ops.norm_act import ApplyNormAct, ApplyNormActBackward
from kerops.utils import assert_close, assert_exact, assert_wgrad_close, small_integers

ACTIVATIONS = {
    'relu': lambda z, slope: F.relu(z),
    'leaky_relu': F.leaky_relu,
    'silu': lambda z, slope: F.silu(z),
    'gelu_tanh': lambda z, slope: F.gelu(z, approximate='tanh'),
}


# fp64, because fp32 can round z near 0 to exactly 0, where the derivative of relu jumps.
def torch_norm_act(x, weight, bias, activation, slope=0.01):
    x, weight, bias = x.double(), weight.double()[..., None, None, None], bias.double()[..., None, None, None]
    return ACTIVATIONS[activation](x * weight + bias, slope)


def torch_norm_act_grads(x, weight, bias, grad, activation, slope=0.01):
    leaves = [tensor.double().requires_grad_() for tensor in (x, weight, bias)]
    return torch.autograd.grad(torch_norm_act(*leaves, activation, slope), leaves, grad.double())


def assert_grads_close(grads, references):
    assert_close(grads[0], references[0], max_error=5e-6, mean_error=2e-8)
    assert_wgrad_close(grads[1], references[1], cos_error=5e-11, norm_error=1e-5)
    assert_wgrad_close(grads[2], references[2], cos_error=5e-11, norm_error=5e-6)


def random_input(bsize, channels, *sides):
    shape = bsize, channels, *sides
    return torch.randn(shape, dtype=torch.float16, device='cuda').to(memory_format=torch.channels_last_3d)


@pytest.fixture
def cycled_activation(bsize, other_1, other_2, other_3):
    """One activation per shape keeps the grid its size, and each still meets every bsize, channels and side."""
    return list(ACTIVATIONS)[(bsize + other_1 + other_2 + other_3) % len(ACTIVATIONS)]


def test_apply_norm_act(bsize, channels, other_1, other_2, other_3, per_sample, cycled_activation):
    torch.manual_seed(322)
    x = random_input(bsize, channels, other_1, other_2, other_3)
    stats_shape = x.shape[:2] if per_sample else x.shape[1:2]
    weight, bias = torch.randn(stats_shape, device='cuda') + 0.5, torch.randn(stats_shape, device='cuda') * 2

    out = ApplyNormAct(x, weight, bias, cycled_activation, 0.2)

    reference = torch_norm_act(x, weight, bias, cycled_activation, 0.2)
    assert_close(out, reference, max_error=2e-6, mean_error=1e-8)


@pytest.mark.parametrize('activation', ACTIVATIONS)
def test_apply_norm_act_takes_fp16_weight(activation):
    torch.manual_seed(322)
    x = random_input(2, 16, 13, 7, 37)
    weight, bias = torch.randn(2, 16, dtype=torch.float16, device='cuda')

    out = ApplyNormAct(x, weight, bias, activation)

    assert torch.equal(out, ApplyNormAct(x, weight.float(), bias.float(), activation))


def test_apply_norm_act_backward(bsize, channels, other_1, other_2, other_3, per_sample, cycled_activation):
    torch.manual_seed(322)
    # Means of 1, because sums of zero-mean gradients can cancel down to their rounding errors.
    x = random_input(bsize, channels, other_1, other_2, other_3) + 1
    stats_shape = x.shape[:2] if per_sample else x.shape[1:2]
    weight, bias = torch.randn(stats_shape, device='cuda') + 0.5, torch.randn(stats_shape, device='cuda') * 2
    out_grad = torch.randn_like(x) + 1

    grads = ApplyNormActBackward(x, weight, bias, out_grad, cycled_activation, 0.2)

    assert_grads_close(grads, torch_norm_act_grads(x, weight, bias, out_grad, cycled_activation, 0.2))


@pytest.mark.parametrize('activation', ['relu', 'leaky_relu'])
def test_apply_norm_act_exact(exact_channels, exact_shape, per_sample, activation):
    bsize, *sides = exact_shape
    torch.manual_seed(322)
    x = small_integers(bsize, exact_channels, *sides).to(memory_format=torch.channels_last_3d)
    out_grad = small_integers(bsize, exact_channels, *sides).to(memory_format=torch.channels_last_3d)
    stats_shape = x.shape[:2] if per_sample else x.shape[1:2]
    weight, bias = small_integers(2, *stats_shape, dtype=torch.float32)

    out = ApplyNormAct(x, weight, bias, activation, 0.5)
    grads = ApplyNormActBackward(x, weight, bias, out_grad, activation, 0.5)

    assert_exact(out, torch_norm_act(x, weight, bias, activation, 0.5))
    for grad, reference in zip(grads, torch_norm_act_grads(x, weight, bias, out_grad, activation, 0.5)):
        assert_exact(grad, reference)


@pytest.mark.parametrize('activation', ACTIVATIONS)
def test_apply_norm_act_far_from_zero(activation):
    torch.manual_seed(322)
    x = torch.logspace(1, 4, 1024, dtype=torch.float16, device='cuda').view(1, 2, 8, 8, 8)
    x = torch.cat([x, -x]).to(memory_format=torch.channels_last_3d)
    weight, bias = torch.ones(2, 2, 2, device='cuda')
    out_grad = torch.randn_like(x)

    out = ApplyNormAct(x, weight, bias, activation)
    grads = ApplyNormActBackward(x, weight, bias, out_grad, activation)

    assert_close(out, torch_norm_act(x, weight, bias, activation), max_error=1e-10, mean_error=1e-10)
    assert_grads_close(grads, torch_norm_act_grads(x, weight, bias, out_grad, activation))


@pytest.mark.parametrize('activation', ACTIVATIONS)
def test_apply_norm_act_propagates_nan(activation):
    torch.manual_seed(322)
    x = random_input(2, 4, 8, 8, 8)
    x[0, 1, 2, 3, 4] = float('nan')
    weight, bias = torch.randn(2, 2, 4, device='cuda')
    out_grad = torch.randn_like(x)

    results = ApplyNormAct(x, weight, bias, activation), *ApplyNormActBackward(x, weight, bias, out_grad, activation)

    references = torch_norm_act(x, weight, bias, activation), *torch_norm_act_grads(
        x, weight, bias, out_grad, activation
    )
    for result, reference in zip(results, references):
        assert torch.equal(result.isnan(), reference.isnan())


@pytest.mark.parametrize('stats_shape', [(1, 4), (4, 2), (2, 1), (2, 4, 1)], ids=str)
def test_apply_norm_act_rejects_stats_shape(stats_shape):
    x, stats = random_input(2, 4, 8, 8, 8), torch.ones(stats_shape, device='cuda')
    with pytest.raises(AssertionError):
        ApplyNormAct(x, stats, stats, 'relu')
