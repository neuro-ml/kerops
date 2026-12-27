import triton
import triton.language as tl


@triton.jit
def _activation(z, slope, activation: tl.constexpr):
    """Value and derivative at z; slope is that of leaky_relu below zero."""
    if activation == 'relu':
        return tl.maximum(z, 0.0), (z > 0).to(tl.float32)
    elif activation == 'leaky_relu':
        derivative = tl.where(z > 0, 1.0, slope)
        return z * derivative, derivative
    elif activation == 'silu':
        gate = tl.sigmoid(z)
        return z * gate, gate + z * gate * (1 - gate)
    elif activation == 'gelu_tanh':
        # (1 + tanh(u)) / 2 = sigmoid(2u) with u = sqrt(2 / pi) * (z + 0.044715 * z^3)
        gate = tl.sigmoid(1.5957691216057308 * (z + 0.044715 * z * z * z))
        return z * gate, gate + z * gate * (1 - gate) * 1.5957691216057308 * (1 + 0.134145 * z * z)


@triton.jit
def _ApplyNormAct_cl3d_impl(
    X_ptr,
    Weight_ptr,
    Bias_ptr,
    Out_ptr,
    slope,
    voxels,
    num_channels: tl.constexpr,
    block_voxels: tl.constexpr,
    activation: tl.constexpr,
):
    block = tl.program_id(0)
    sample = tl.program_id(1)

    channels_offset = tl.arange(0, num_channels)
    voxels_offset = tl.arange(0, block_voxels)
    offset = (sample * voxels + block * block_voxels) * num_channels
    offset = offset + voxels_offset[:, None] * num_channels + channels_offset[None, :]
    mask = (voxels_offset < voxels - block * block_voxels)[:, None]

    x = tl.load(X_ptr + offset, mask=mask, other=0).to(tl.float32)
    weight = tl.load(Weight_ptr + sample * num_channels + channels_offset)[None, :]
    bias = tl.load(Bias_ptr + sample * num_channels + channels_offset)[None, :]

    output, _ = _activation(x * weight + bias, slope, activation)
    tl.store(Out_ptr + offset, output, mask=mask)


@triton.jit
def _ApplyNormAct_cl3d_backward_impl(
    X_ptr,
    Weight_ptr,
    Bias_ptr,
    Grad_ptr,
    X_grad_ptr,
    Weight_grad_ptr,
    Bias_grad_ptr,
    slope,
    voxels,
    num_channels: tl.constexpr,
    block_voxels: tl.constexpr,
    activation: tl.constexpr,
):
    block = tl.program_id(0)
    sample = tl.program_id(1)

    channels_offset = tl.arange(0, num_channels)
    voxels_offset = tl.arange(0, block_voxels)
    offset = (sample * voxels + block * block_voxels) * num_channels
    offset = offset + voxels_offset[:, None] * num_channels + channels_offset[None, :]
    mask = (voxels_offset < voxels - block * block_voxels)[:, None]

    x = tl.load(X_ptr + offset, mask=mask, other=0).to(tl.float32)
    grad = tl.load(Grad_ptr + offset, mask=mask, other=0).to(tl.float32)
    weight = tl.load(Weight_ptr + sample * num_channels + channels_offset)[None, :]
    bias = tl.load(Bias_ptr + sample * num_channels + channels_offset)[None, :]

    _, derivative = _activation(x * weight + bias, slope, activation)
    grad = grad * derivative

    tl.store(X_grad_ptr + offset, grad * weight, mask=mask)
    tl.atomic_add(Weight_grad_ptr + sample * num_channels + channels_offset, tl.sum(grad * x, axis=0))
    tl.atomic_add(Bias_grad_ptr + sample * num_channels + channels_offset, tl.sum(grad, axis=0))
