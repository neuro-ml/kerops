from math import floor, log2

import torch
from torch.nn import functional as F


def assert_same_shape(result, reference):
    assert result.shape == reference.shape, f'shape {list(result.shape)} != reference {list(reference.shape)}'


def small_integers(*shape, magnitude=2, dtype=torch.float16):
    """Uniform integers from -magnitude to magnitude on CUDA: sums of their products are exact while they stay small."""
    return torch.randint(-magnitude, magnitude + 1, shape, device='cuda', dtype=dtype)


def shifted_normal(bsize, channels, *sides):
    """fp16 normal around a mean from 1 to 2, random for each sample and channel: a mean near 0 is mostly rounding."""
    shift = 1 + torch.rand(bsize, channels, 1, 1, 1, device='cuda')
    x = (torch.randn(bsize, channels, *sides, device='cuda') + shift).half()
    return x.to(memory_format=torch.channels_last_3d)


def sparse_signs(*shape, sum_length):
    """fp16 ±1 at so few positions that a sum of products of two such over `sum_length` positions spreads by about 250,
    within the integers fp16 holds, 0 elsewhere."""
    signs = torch.randint(0, 2, shape, device='cuda', dtype=torch.float16) * 2 - 1
    return signs * (torch.rand(shape, device='cuda') < 250 / sum_length**0.5)


def reference_stats(x, per_sample):
    """float64 mean and mean of squares, [N, C] if per_sample else [C]."""
    x = x.double()
    dims = (2, 3, 4) if per_sample else (0, 2, 3, 4)
    return x.mean(dims), x.square().mean(dims)


@torch.no_grad()
def assert_exact(result, reference):
    """Raises unless `result` equals the float64 `reference`, which inputs of small integers keep exact in the dtype of
    `result`; a reference that dtype cannot hold means the test's inputs are too large."""
    assert_same_shape(result, reference)
    held = reference.to(result.dtype).double()
    assert torch.equal(held, reference), f'the reference is not exact in {result.dtype}: the test inputs are too large'
    torch.testing.assert_close(result.double(), reference, rtol=0, atol=0)


@torch.no_grad()
def assert_close(result, reference, max_error, mean_error):
    """Raises unless the error of `result` past one step of its dtype, in units of the reference's RMS, is at most
    max_error everywhere and mean_error on average."""
    assert_same_shape(result, reference)
    step = torch.finfo(result.dtype).eps
    result, reference = result.float(), reference.float()
    # A zero reference has no scale: against it any error is infinitely large.
    scale = reference.square().mean().sqrt().clamp_min(torch.finfo(torch.float32).tiny)
    error = ((result - reference).abs() - step * reference.abs()).clamp_min(0) / scale
    worst = tuple(index.item() for index in torch.unravel_index(error.argmax(), error.shape))
    assert error.max() <= max_error, (
        f'max error past one {step:.0e} step {error.max():.1e} of the reference RMS > {max_error:.1e}, '
        f'at {worst}: {result[worst]:.6g} vs reference {reference[worst]:.6g}'
    )
    assert (
        error.mean() <= mean_error
    ), f'mean error past one {step:.0e} step {error.mean():.1e} of the reference RMS > {mean_error:.1e}'


@torch.no_grad()
def assert_wgrad_close(result, reference, cos_error, norm_error):
    """Raises unless 1 - cos(result, reference) <= cos_error and their norms differ by at most norm_error of the
    reference's; a zero reference, which has no direction, needs a zero result."""
    assert_same_shape(result, reference)
    if not reference.any():
        assert not result.any(), f'the reference is zero, the result has {result.count_nonzero()} nonzero values'
    else:
        result, reference = result.double().flatten(), reference.double().flatten()
        cos = 1 - F.cosine_similarity(result, reference, dim=0).item()
        norm = (result.norm() / reference.norm() - 1).abs().item()
        assert cos <= cos_error, f'1 - cos {cos:.1e} > {cos_error:.1e}'
        assert norm <= norm_error, f'norm differs by {norm:.1e} of the reference norm > {norm_error:.1e}'


def cdiv(a, b):
    assert type(a) is int
    assert type(b) is int

    return (a + b - 1) // b


def split_voxels(x, block_bytes):
    """Voxels of a sample, voxels of a block and the grid: (blocks of a sample, samples)."""
    num_samples, num_channels = x.shape[:2]
    voxels = x[0, 0].numel()
    block_voxels = 2 ** floor(log2(min(block_bytes // x.element_size() // num_channels, voxels)))
    return voxels, block_voxels, (cdiv(voxels, block_voxels), num_samples)


def zero_stats(x, per_sample):
    """Mean and mean of squares to accumulate into."""
    shape = x.shape[:2] if per_sample else x.shape[1:2]
    mean, sqmean = (torch.zeros(shape, dtype=torch.float32, device=x.device) for _ in range(2))
    return mean, sqmean


def stats_layout(x, first, second):
    """Step from the stats of a sample to those of the next, 0 for [C] of the whole batch and C for [N, C], and how many
    voxels each of them covers."""
    assert first.shape == second.shape
    assert first.shape in (x.shape[:2], x.shape[1:2]), f'{tuple(first.shape)} is neither [C] nor [N, C] of x'
    assert first.is_contiguous()
    assert second.is_contiguous()
    return x.shape[1] if first.ndim == 2 else 0, x.numel() // first.numel()
