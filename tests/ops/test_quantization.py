import pytest
import torch

from kerops.ops.quantization import DequantUint8Window, QuantUint8Window
from kerops.utils import assert_close


# 16384 fp16 values a block: one voxel, a block, blocks with a partial last one.
@pytest.mark.parametrize('shape', [(1, 1, 1, 1, 1), (1, 16, 8, 8, 16), (2, 16, 13, 7, 37)], ids=str)
@pytest.mark.parametrize('dtype', [torch.float16, torch.float32], ids=str)
@pytest.mark.parametrize('window', [1, 2.5])
def test_quantization(shape, dtype, window):
    torch.manual_seed(322)
    x = torch.randn(shape, dtype=dtype, device='cuda').to(memory_format=torch.channels_last_3d) * 2

    quantized = QuantUint8Window(x, window)
    restored = DequantUint8Window(quantized, dtype, window)

    reference = ((x.double().clamp(-window, window) + window) / (2 * window) * 255).to(torch.uint8)
    # The product of 255 may round to the integer above in fp32.
    assert quantized.dtype == torch.uint8
    assert (quantized.int() - reference.int()).abs().max() <= 1
    assert (quantized != reference).float().mean() <= 1e-3
    assert restored.dtype == dtype
    assert_close(restored, quantized.double() * (2 * window / 255) - window, max_error=1e-5, mean_error=1e-5)
