import torch

from kerops.ops.stats import Stats, StatsBackward
from kerops.utils import assert_close, assert_exact, reference_stats, small_integers


def test_stats(bsize, channels, other_1, other_2, other_3, per_sample):
    torch.manual_seed(322)
    x = torch.randn(bsize, channels, other_1, other_2, other_3, dtype=torch.float16, device='cuda').to(
        memory_format=torch.channels_last_3d
    )

    mean, sqmean = Stats(x, per_sample)

    reference_mean, reference_sqmean = reference_stats(x.float(), per_sample)
    assert_close(mean, reference_mean, max_error=1e-5, mean_error=3e-6)
    assert_close(sqmean, reference_sqmean, max_error=1e-5, mean_error=3e-6)


def test_stats_backward(bsize, channels, other_1, other_2, other_3, per_sample):
    torch.manual_seed(322)
    x = torch.randn(bsize, channels, other_1, other_2, other_3, dtype=torch.float16, device='cuda').to(
        memory_format=torch.channels_last_3d
    )
    # Scaled by the voxel count, as a loss scale keeps fp16 gradients of the order of 1 out of the subnormal range.
    stats_shape = x.shape[:2] if per_sample else x.shape[1:2]
    voxels = x.numel() // stats_shape.numel()
    mean_grad = torch.randn(stats_shape, device='cuda') * voxels / 3
    sqmean_grad = torch.randn(stats_shape, device='cuda') * voxels / 3

    grad = StatsBackward(x, mean_grad, sqmean_grad)

    x_fp32 = x.float().requires_grad_()
    mean, sqmean = reference_stats(x_fp32, per_sample)
    ((mean * mean_grad).sum() + (sqmean * sqmean_grad).sum()).backward()
    assert_close(grad, x_fp32.grad, max_error=1e-5, mean_error=1e-7)


def test_stats_exact(exact_channels, power_of_2_shape, per_sample):
    bsize, *sides = power_of_2_shape
    torch.manual_seed(322)
    x = small_integers(bsize, exact_channels, *sides).to(memory_format=torch.channels_last_3d)

    mean, sqmean = Stats(x, per_sample)

    reference_mean, reference_sqmean = reference_stats(x.double(), per_sample)
    assert_exact(mean, reference_mean)
    assert_exact(sqmean, reference_sqmean)


def test_stats_backward_exact(exact_channels, power_of_2_shape, per_sample):
    bsize, *sides = power_of_2_shape
    torch.manual_seed(322)
    x = small_integers(bsize, exact_channels, *sides).to(memory_format=torch.channels_last_3d)
    # Multiples of the voxel count, so that the gradient is of integers.
    stats_shape = x.shape[:2] if per_sample else x.shape[1:2]
    voxels = x.numel() // stats_shape.numel()
    mean_grad = small_integers(*stats_shape, dtype=torch.float32) * voxels
    sqmean_grad = small_integers(*stats_shape, dtype=torch.float32) * voxels / 2

    grad = StatsBackward(x, mean_grad, sqmean_grad)

    x_fp64 = x.double().requires_grad_()
    mean, sqmean = reference_stats(x_fp64, per_sample)
    ((mean * mean_grad).sum() + (sqmean * sqmean_grad).sum()).backward()
    assert_exact(grad, x_fp64.grad)
