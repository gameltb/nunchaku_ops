# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch

def gemm_w4a4_reference(act, wgt, ascales, wscales, bias, act_unsigned):
    """
    Reference implementation for a W4A4 GEMM in pure PyTorch.

    This function simulates a 4-bit matrix multiplication commonly used in quantized
    neural networks. It unpacks 4-bit weights and activations, dequantizes them
    using provided scales, performs the multiplication in bfloat16, and adds an
    optional bias. This serves as a functional equivalent to a custom CUDA kernel.

    Args:
        act (torch.Tensor): The 4-bit quantized and packed activation tensor.
            - Shape: [M, K / 2]
            - DType: torch.int8 (each byte contains two 4-bit integers)
            - Layout: Row-major
        wgt (torch.Tensor): The 4-bit quantized and packed weight tensor.
            - Shape: [N, K / 2]
            - DType: torch.int8 (each byte contains two 4-bit integers)
            - Layout: Row-major
        ascales (torch.Tensor): The dequantization scales for the activations.
            - Shape: [K / 64, M]
            - DType: torch.bfloat16
            - Layout: Column-major (transposed) for potentially better memory access.
        wscales (torch.Tensor): The dequantization scales for the weights.
            - Shape: [K / 64, N]
            - DType: torch.bfloat16
            - Layout: Column-major (transposed).
        bias (torch.Tensor, optional): An optional bias tensor to be added to the result.
            - Shape: [N]
            - DType: torch.bfloat16
        act_unsigned (bool): If True, activations are treated as unsigned 4-bit integers
                             (0 to 15). If False, they are signed (-8 to 7).

    Returns:
        torch.Tensor: The result of the matrix multiplication.
            - Shape: [M, N]
            - DType: torch.bfloat16
    """
    M = act.shape[0]
    N = wgt.shape[0]
    K = act.shape[1] * 2

    # --- Unpack Activations ---
    # Each byte in the input tensor holds two 4-bit values (nibbles).
    # We unpack them into a full int8 tensor.
    act_unpacked = torch.zeros(M, K, dtype=torch.int8, device=act.device)
    # The first value is in the lower 4 bits, the second in the upper 4 bits.
    low_nibble = act & 0x0F
    high_nibble = (act >> 4) & 0x0F

    if act_unsigned:
        # Unsigned range: 0 to 15
        act_unpacked[:, 0::2] = low_nibble
        act_unpacked[:, 1::2] = high_nibble
    else:
        # Signed range: -8 to 7. Values > 7 are wrapped around.
        act_unpacked[:, 0::2] = low_nibble
        act_unpacked[:, 1::2] = high_nibble
        # Two's complement conversion for negative numbers
        act_unpacked[act_unpacked > 7] -= 16

    # --- Unpack Weights ---
    # Weights are always signed in this implementation.
    wgt_unpacked = torch.zeros(N, K, dtype=torch.int8, device=wgt.device)
    low_nibble_w = wgt & 0x0F
    high_nibble_w = (wgt >> 4) & 0x0F

    wgt_unpacked[:, 0::2] = low_nibble_w
    wgt_unpacked[:, 1::2] = high_nibble_w
    wgt_unpacked[wgt_unpacked > 7] -= 16


    # --- Dequantize Activations ---
    # Apply scales to convert the int8 values back to bfloat16.
    # A separate scale is used for each group of 64 values.
    act_dequant = torch.zeros(M, K, dtype=torch.bfloat16, device=act.device)
    for m in range(M):
        for k_group in range(K // 64):
            # Note the transposed layout of ascales: [k_group, m]
            scale = ascales[k_group, m]
            start_k = k_group * 64
            end_k = start_k + 64
            act_dequant[m, start_k:end_k] = act_unpacked[m, start_k:end_k].to(torch.bfloat16) * scale

    # --- Dequantize Weights ---
    wgt_dequant = torch.zeros(N, K, dtype=torch.bfloat16, device=wgt.device)
    for n in range(N):
        for k_group in range(K // 64):
            scale = wscales[k_group, n]
            start_k = k_group * 64
            end_k = start_k + 64
            wgt_dequant[n, start_k:end_k] = wgt_unpacked[n, start_k:end_k].to(torch.bfloat16) * scale

    # --- Matrix Multiplication ---
    # Perform the GEMM in higher precision (bfloat16).
    output = torch.matmul(act_dequant, wgt_dequant.t())

    # --- Add Bias ---
    if bias is not None:
        output += bias.to(torch.bfloat16)

    return output


def gemv_awq_reference(in_feats, kernel, scaling_factors, zeros, m, n, k, group_size):
    """
    Reference implementation for a GEMV (General Matrix-Vector multiplication)
    using the AWQ (Activation-aware Weight Quantization) method.

    This function unpacks 4-bit quantized weights, dequantizes them using both
    scaling factors and zero-points (asymmetric quantization), and then performs
    a matrix-vector multiplication.

    Args:
        in_feats (torch.Tensor): The input activation tensor.
            - Shape: [B, K] (where B is batch size)
            - DType: torch.bfloat16
        kernel (torch.Tensor): The 4-bit quantized and packed weight tensor.
            - Shape: [N, K / 8]
            - DType: torch.int32 (each int32 contains eight 4-bit integers)
        scaling_factors (torch.Tensor): The dequantization scales for the weights.
            - Shape: [N, K / G] (where G is group_size)
            - DType: torch.bfloat16
        zeros (torch.Tensor): The dequantization zero-points for the weights.
            - Shape: [N, K / G]
            - DType: torch.bfloat16
        m (int): Batch size (B).
        n (int): Number of output features (N).
        k (int): Number of input features (K).
        group_size (int): The size of the quantization group (G).

    Returns:
        torch.Tensor: The result of the matrix-vector multiplication.
            - Shape: [B, N]
            - DType: torch.bfloat16
    """
    B = m
    N = n
    K = k
    G = group_size

    # --- Unpack Weights ---
    # Each int32 in the kernel holds eight 4-bit values. We unpack them.
    wgt_unpacked = torch.zeros(N, K, dtype=torch.int8, device=kernel.device)
    for i in range(8):
        shift = i * 4
        # Extract the i-th nibble, convert to int8, and handle negative values.
        nibble = ((kernel >> shift) & 0xF).to(torch.int8)
        nibble[nibble > 7] -= 16
        wgt_unpacked[:, i::8] = nibble

    # --- Dequantize Weights ---
    # Apply scales and zeros to restore the weights to bfloat16.
    # This is asymmetric quantization: value = (quantized_value - zero_point) * scale
    wgt_dequant = torch.zeros(N, K, dtype=torch.bfloat16, device=kernel.device)
    for n_idx in range(N):
        for k_group in range(K // G):
            scale = scaling_factors[n_idx, k_group]
            zero = zeros[n_idx, k_group]
            start_k = k_group * G
            end_k = start_k + G
            # Apply the dequantization formula to the group.
            wgt_dequant[n_idx, start_k:end_k] = (wgt_unpacked[n_idx, start_k:end_k].to(torch.bfloat16) - zero) * scale

    # --- Matrix-Vector Multiplication ---
    output = torch.matmul(in_feats.to(torch.bfloat16), wgt_dequant.t())

    return output


def quantize_w4a4_act_fuse_lora_reference(input_tensor, lora_down, smooth=None):
    """
    Reference implementation for a fused kernel from the SVDQuant paper.

    This function simulates three operations fused into a single CUDA kernel:
    1. Optional activation smoothing (part of the SVDQuant algorithm).
    2. LoRA down-projection (a common fine-tuning technique).
    3. Per-group 4-bit quantization of the (smoothed) activation.

    The fusion is critical for performance, as it avoids redundant memory access
    by sharing the input tensor between the LoRA and quantization paths.

    Args:
        input_tensor (torch.Tensor): The input activation tensor.
            - Shape: [M, N]
            - DType: torch.bfloat16
            - Layout: Row-major
        lora_down (torch.Tensor): The LoRA down-projection weight matrix.
            - Shape: [N, rank]
            - DType: torch.bfloat16
            - Layout: Row-major
        smooth (torch.Tensor, optional): An optional smoothing factor (lambda from SVDQuant paper).
                                         This is used to migrate outliers from activations to weights.
            - Shape: [N]
            - DType: torch.bfloat16
            - Layout: 1D Tensor

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
        - output (torch.Tensor): The 4-bit quantized and packed activation tensor.
            - Shape: [M, N / 2]
            - DType: torch.int8
            - Layout: Row-major, with two 4-bit values packed into each byte.
        - oscales (torch.Tensor): The quantization scales for the activation.
            - Shape: [M, N / 64]
            - DType: torch.bfloat16
            - Layout: Row-major. One scale per 1x64 block of the input.
        - lora_act_out (torch.Tensor): The result of the LoRA down-projection.
            - Shape: [M, rank]
            - DType: torch.float32
            - Layout: Row-major.
    """
    M, N = input_tensor.shape
    rank = lora_down.shape[1]

    # --- 1. Optional Smoothing (SVDQuant) ---
    # As per the SVDQuant paper, we migrate outliers from the activation (X) to the
    # weight (W) using a smoothing factor (lambda). The activation is transformed as:
    # X_hat = X * diag(lambda)^-1  (i.e., element-wise division)
    # This makes the activation distribution more uniform and easier to quantize.
    smoothed_input = input_tensor
    if smooth is not None:
        assert smooth.shape == (N,), "Smooth factor must have shape [N]"
        # The operation is a column-wise division.
        smoothed_input = input_tensor / smooth.to(input_tensor.dtype)

    # --- 2. LoRA Down-Projection ---
    # This path computes the LoRA projection in parallel with quantization.
    # The result is cast to float32 for higher precision accumulation, which is
    # a common practice for intermediate results in mixed-precision training/inference.
    lora_act_out = torch.matmul(smoothed_input.to(torch.float32), lora_down.to(torch.float32))
    assert lora_act_out.shape == (M, rank)

    # --- 3. Per-Group 4-bit Symmetric Quantization ---
    # The smoothed input is now quantized to 4-bit signed integers.

    # Reshape for grouped processing. Each group consists of 64 elements.
    # Shape becomes [M, N/64, 64]
    grouped_input = smoothed_input.view(M, N // 64, 64)

    # Find the absolute maximum value in each group to determine the scale.
    # This is the core of symmetric quantization: the range is centered at zero.
    abs_max = torch.abs(grouped_input).max(dim=-1, keepdim=True).values

    # Calculate the quantization scale. q_max is 7 for signed 4-bit integers [-8, 7].
    # We scale so that the largest value maps to 7.
    q_max = 7.0
    oscales = abs_max / q_max
    # Avoid division by zero if a group is all zeros.
    oscales[oscales == 0] = 1e-6

    # Apply the scale, round to the nearest integer, and clamp to the valid 4-bit range.
    scaled_input = grouped_input / oscales
    quantized_input = torch.clamp(torch.round(scaled_input), -8, 7).to(torch.int8)

    # --- Pack the 4-bit Integers ---
    # Two 4-bit values are packed into a single int8 byte to save memory and bandwidth.
    # The first value (from even indices) goes into the lower 4 bits (low nibble).
    # The second value (from odd indices) goes into the upper 4 bits (high nibble).
    low_nibble = quantized_input[..., 0::2] & 0x0F
    high_nibble = (quantized_input[..., 1::2] & 0x0F) << 4

    # Combine the nibbles using a bitwise OR.
    output = (low_nibble | high_nibble).view(M, N // 2)

    # Squeeze the scale tensor to its final shape [M, N / 64].
    oscales = oscales.squeeze(-1)
    assert oscales.shape == (M, N // 64)

    return output, oscales, lora_act_out
