import pytest
import torch
from torch.nn import functional as F

from kerops.ops.avgpool import AvgPoolCeilStats, AvgPoolCeilStatsBackward
from kerops.utils import assert_close, assert_exact, reference_stats, small_integers

# (bsize, H, W, D) with odd sides, whose last windows are partial, pooled to a power-of-2 voxel count, which keeps the
# means of small integers exact. D = 127 of 256 channels is the longest row the kernel takes.
EXACT_SHAPES = [(2, 7, 15, 31), (1, 3, 3, 127), (4, 15, 7, 3), (2, 1, 16, 8), (2, 16, 1, 8), (2, 8, 7, 1), (2, 1, 1, 1)]


def torch_pool(x):
    """avg_pool3d refuses a side of 1, which the op leaves as it is."""
    kernel = [min(side, 2) for side in x.shape[2:]]
    return F.avg_pool3d(x, kernel, ceil_mode=True)


def test_avgpool_ceil_stats(bsize, channels, other_1, other_2, other_3, per_sample):
    torch.manual_seed(322)
    x = torch.randn(bsize, channels, other_1, other_2, other_3, dtype=torch.float16, device='cuda').to(
        memory_format=torch.channels_last_3d
    )

    out, mean, sqmean = AvgPoolCeilStats(x, per_sample)
    # A view returned from an autograd.Function forbids in-place ops on it.
    assert not out._is_view()

    reference = F.avg_pool3d(x.float(), 2, ceil_mode=True)
    assert_close(out, reference, max_error=1e-5, mean_error=1e-7)
    reference_mean, reference_sqmean = reference_stats(reference, per_sample)
    assert_close(mean, reference_mean, max_error=1e-4, mean_error=5e-5)
    assert_close(sqmean, reference_sqmean, max_error=1e-4, mean_error=5e-5)


def test_avgpool_ceil_stats_backward(bsize, channels, other_1, other_2, other_3, per_sample):
    torch.manual_seed(322)
    x = torch.randn(bsize, channels, other_1, other_2, other_3, dtype=torch.float16, device='cuda').to(
        memory_format=torch.channels_last_3d
    )
    out = F.avg_pool3d(x, 2, ceil_mode=True).contiguous(memory_format=torch.channels_last_3d)
    out_grad = torch.randn_like(out)
    # Scaled by the voxel count of the output, so that the stats add to the gradient as much as out_grad does.
    stats_shape = out.shape[:2] if per_sample else out.shape[1:2]
    voxels = out.numel() // stats_shape.numel()
    mean_grad = torch.randn(stats_shape, device='cuda') * voxels
    sqmean_grad = torch.randn(stats_shape, device='cuda') * voxels

    grad = AvgPoolCeilStatsBackward(out_grad, mean_grad, sqmean_grad, out, x.shape)
    assert not grad._is_view()

    x_fp32 = x.float().requires_grad_()
    out_fp32 = F.avg_pool3d(x_fp32, 2, ceil_mode=True)
    # The op gets the forward output in fp16: the reference takes those values and keeps the fp32 gradients.
    out_fp32 = out_fp32 + (out.float() - out_fp32).detach()
    mean, sqmean = reference_stats(out_fp32, per_sample)
    ((out_fp32 * out_grad).sum() + (mean * mean_grad).sum() + (sqmean * sqmean_grad).sum()).backward()
    assert_close(grad, x_fp32.grad, max_error=1e-5, mean_error=1e-7)


@pytest.mark.parametrize('shape', EXACT_SHAPES, ids=str)
def test_avgpool_ceil_stats_exact(exact_channels, shape, per_sample):
    bsize, *sides = shape
    torch.manual_seed(322)
    x = small_integers(bsize, exact_channels, *sides).to(memory_format=torch.channels_last_3d)

    out, mean, sqmean = AvgPoolCeilStats(x, per_sample)

    reference = torch_pool(x.double())
    assert_exact(out, reference)
    reference_mean, reference_sqmean = reference_stats(reference, per_sample)
    assert_exact(mean, reference_mean)
    assert_exact(sqmean, reference_sqmean)


@pytest.mark.parametrize('shape', EXACT_SHAPES, ids=str)
def test_avgpool_ceil_stats_backward_exact(exact_channels, shape, per_sample):
    bsize, *sides = shape
    torch.manual_seed(322)
    x = small_integers(bsize, exact_channels, *sides).to(memory_format=torch.channels_last_3d)
    out = torch_pool(x).contiguous(memory_format=torch.channels_last_3d)
    out_grad = small_integers(*out.shape).to(memory_format=torch.channels_last_3d)
    # Multiples of the voxel count of the output, so that the stats add fractions of few bits to the gradient.
    stats_shape = out.shape[:2] if per_sample else out.shape[1:2]
    voxels = out.numel() // stats_shape.numel()
    mean_grad = small_integers(*stats_shape, dtype=torch.float32) * voxels
    sqmean_grad = small_integers(*stats_shape, dtype=torch.float32) * voxels / 2

    grad = AvgPoolCeilStatsBackward(out_grad, mean_grad, sqmean_grad, out, x.shape)

    x_fp64 = x.double().requires_grad_()
    out_fp64 = torch_pool(x_fp64)
    mean, sqmean = reference_stats(out_fp64, per_sample)
    ((out_fp64 * out_grad).sum() + (mean * mean_grad).sum() + (sqmean * sqmean_grad).sum()).backward()
    assert_exact(grad, x_fp64.grad)
