import pytest
import torch

from kerops.ops.addition import AddStats, AddStatsBackward
from kerops.ops.avgpool import AvgPoolCeilStats, AvgPoolCeilStatsBackward
from kerops.ops.norm_act import ApplyNormAct, ApplyNormActBackward
from kerops.ops.stats import Stats, StatsBackward

# Each op of x, of a valid `other` where it takes two activations, and of stats.
OPS = {
    'ApplyNormAct': lambda x, other, stats: ApplyNormAct(x, stats, stats, 'relu'),
    'ApplyNormActBackward': lambda x, other, stats: ApplyNormActBackward(x, stats, stats, other, 'relu')[0],
    'ApplyNormActBackward-grad': lambda x, other, stats: ApplyNormActBackward(other, stats, stats, x, 'relu')[0],
    'StatsBackward': lambda x, other, stats: StatsBackward(x, stats, stats),
    'AddStats': lambda x, other, stats: AddStats(x, other)[0],
    'AddStats-y': lambda x, other, stats: AddStats(other, x)[0],
    'AddStatsBackward': lambda x, other, stats: AddStatsBackward(x, stats, stats, other),
    'AddStatsBackward-result': lambda x, other, stats: AddStatsBackward(other, stats, stats, x),
    'AvgPoolCeilStats': lambda x, other, stats: AvgPoolCeilStats(x)[0],
    'AvgPoolCeilStatsBackward': lambda x, other, stats: AvgPoolCeilStatsBackward(
        x, stats, stats, other, (2, stats.shape[-1], 16, 16, 16)
    ),
    'AvgPoolCeilStatsBackward-output': lambda x, other, stats: AvgPoolCeilStatsBackward(
        other, stats, stats, x, (2, stats.shape[-1], 16, 16, 16)
    ),
}
per_op = pytest.mark.parametrize('op', [*OPS, 'Stats'])


def ones(*shape, dtype=torch.float16, memory_format=torch.channels_last_3d):
    return torch.ones(shape, dtype=dtype, device='cuda').to(memory_format=memory_format)


def run(op, x, channels=4):
    if op == 'Stats':
        return Stats(x)
    return OPS[op](x, ones(2, channels, 8, 8, 8), torch.ones(channels, device='cuda'))


@pytest.mark.parametrize('op', OPS)
def test_returns_fp16_channels_last(op):
    out = run(op, ones(2, 4, 8, 8, 8))
    assert out.dtype == torch.float16
    assert out.is_contiguous(memory_format=torch.channels_last_3d)


@pytest.mark.parametrize('shape', [(4,), (2, 4)], ids=['batch', 'per_sample'])
def test_returns_fp32_stats(shape):
    x, stats, per_sample = ones(2, 4, 8, 8, 8), torch.ones(shape, device='cuda'), len(shape) == 2
    results = {
        'Stats': Stats(x, per_sample),
        'AddStats': AddStats(x, x, False, per_sample)[1:],
        'AvgPoolCeilStats': AvgPoolCeilStats(x, per_sample)[1:],
        'ApplyNormActBackward': ApplyNormActBackward(x, stats, stats, x, 'relu')[1:],
    }
    for op, pair in results.items():
        assert [(tensor.dtype, tensor.shape) for tensor in pair] == [(torch.float32, shape)] * 2, op


@per_op
@pytest.mark.parametrize(
    'options', [{'dtype': torch.float32}, {'memory_format': torch.contiguous_format}], ids=['fp32', 'channels_first']
)
def test_rejects_other_dtype_and_layout(op, options):
    with pytest.raises(AssertionError):
        run(op, ones(2, 4, 8, 8, 8, **options))


@per_op
def test_rejects_channels_not_power_of_2(op):
    with pytest.raises(AssertionError):
        run(op, ones(2, 6, 8, 8, 8), channels=6)


@pytest.mark.parametrize('op', [op for op in OPS if '-' in op])
def test_rejects_activations_of_different_shapes(op):
    with pytest.raises(AssertionError):
        run(op, ones(2, 4, 8, 8, 4))


def test_rejects_unknown_activation():
    stats = torch.ones(4, device='cuda')
    with pytest.raises(AssertionError, match='gelu is not one of'):
        ApplyNormAct(ones(2, 4, 8, 8, 8), stats, stats, 'gelu')


def test_avgpool_rejects_rows_over_limit():
    out, stats = ones(1, 256, 1, 1, 65), torch.ones(256, device='cuda')
    with pytest.raises(AssertionError, match='is over 32768'):
        AvgPoolCeilStats(ones(1, 256, 2, 2, 129))
    with pytest.raises(AssertionError, match='is over 32768'):
        AvgPoolCeilStatsBackward(out, stats, stats, out, (1, 256, 2, 2, 129))


@pytest.mark.parametrize('outgrad_shape', [(1, 4, 16, 16, 16), (2, 4, 12, 16, 16), (2, 4, 16, 16, 20)], ids=str)
def test_avgpool_backward_rejects_wrong_outgrad_shape(outgrad_shape):
    out, stats = ones(2, 4, 8, 8, 8), torch.ones(4, device='cuda')
    with pytest.raises(AssertionError, match='pooled'):
        AvgPoolCeilStatsBackward(out, stats, stats, out, outgrad_shape)
