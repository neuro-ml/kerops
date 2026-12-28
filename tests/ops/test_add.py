import pytest
import torch

from kerops.ops.addition import AddStats, AddStatsBackward
from kerops.utils import assert_close, assert_exact, reference_stats, small_integers


def test_addstats(bsize, channels, other_1, other_2, other_3, per_sample):
    torch.manual_seed(322)
    x = torch.randn(bsize, channels, other_1, other_2, other_3, dtype=torch.float16, device='cuda').to(
        memory_format=torch.channels_last_3d
    )
    y = torch.randn(bsize, channels, other_1, other_2, other_3, dtype=torch.float16, device='cuda').to(
        memory_format=torch.channels_last_3d
    )

    out, mean, sqmean = AddStats(x, y, False, per_sample)

    assert_close(out, x.float() + y.float(), max_error=1e-5, mean_error=1e-7)
    # The stats are of the fp16 sum the op returns.
    reference_mean, reference_sqmean = reference_stats(out.float(), per_sample)
    assert_close(mean, reference_mean, max_error=5e-6, mean_error=2e-6)
    assert_close(sqmean, reference_sqmean, max_error=5e-6, mean_error=2e-6)


def test_addstats_backward(bsize, channels, other_1, other_2, other_3, per_sample):
    torch.manual_seed(322)
    out = torch.randn(bsize, channels, other_1, other_2, other_3, dtype=torch.float16, device='cuda').to(
        memory_format=torch.channels_last_3d
    )
    out_grad = torch.randn_like(out) / 3
    # Scaled by the voxel count, so that the stats add to the gradient as much as out_grad does.
    stats_shape = out.shape[:2] if per_sample else out.shape[1:2]
    voxels = out.numel() // stats_shape.numel()
    mean_grad = torch.randn(stats_shape, device='cuda') * voxels / 3
    sqmean_grad = torch.randn(stats_shape, device='cuda') * voxels / 3

    grad = AddStatsBackward(out_grad, mean_grad, sqmean_grad, out)

    out_fp32 = out.float().requires_grad_()
    mean, sqmean = reference_stats(out_fp32, per_sample)
    ((out_fp32 * out_grad).sum() + (mean * mean_grad).sum() + (sqmean * sqmean_grad).sum()).backward()
    assert_close(grad, out_fp32.grad, max_error=1e-5, mean_error=1e-7)


@pytest.mark.parametrize('inplace', [False, True])
def test_addstats_exact(exact_channels, power_of_2_shape, per_sample, inplace):
    bsize, *sides = power_of_2_shape
    torch.manual_seed(322)
    x = small_integers(bsize, exact_channels, *sides).to(memory_format=torch.channels_last_3d)
    y = small_integers(bsize, exact_channels, *sides).to(memory_format=torch.channels_last_3d)

    reference = x.double() + y.double()

    out, mean, sqmean = AddStats(x, y, inplace, per_sample)

    assert (out is x) == inplace
    assert_exact(out, reference)
    reference_mean, reference_sqmean = reference_stats(reference, per_sample)
    assert_exact(mean, reference_mean)
    assert_exact(sqmean, reference_sqmean)


def test_addstats_backward_exact(exact_channels, power_of_2_shape, per_sample):
    bsize, *sides = power_of_2_shape
    torch.manual_seed(322)
    out = small_integers(bsize, exact_channels, *sides).to(memory_format=torch.channels_last_3d)
    out_grad = small_integers(bsize, exact_channels, *sides).to(memory_format=torch.channels_last_3d)
    # Multiples of the voxel count, so that the stats add integers to the gradient.
    stats_shape = out.shape[:2] if per_sample else out.shape[1:2]
    voxels = out.numel() // stats_shape.numel()
    mean_grad = small_integers(*stats_shape, dtype=torch.float32) * voxels
    sqmean_grad = small_integers(*stats_shape, dtype=torch.float32) * voxels / 2

    grad = AddStatsBackward(out_grad, mean_grad, sqmean_grad, out)

    out_fp64 = out.double().requires_grad_()
    mean, sqmean = reference_stats(out_fp64, per_sample)
    ((out_fp64 * out_grad).sum() + (mean * mean_grad).sum() + (sqmean * sqmean_grad).sum()).backward()
    assert_exact(grad, out_fp64.grad)
