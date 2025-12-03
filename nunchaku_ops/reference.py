import torch

def gemm_w4a4_reference(act, wgt, ascales, wscales, bias, act_unsigned):
    """
    Reference implementation for gemm_w4a4 in pure PyTorch.

    Args:
        act (torch.Tensor): Packed activation tensor of shape [M, K / 2].
        wgt (torch.Tensor): Packed weight tensor of shape [N, K / 2].
        ascales (torch.Tensor): Activation scales of shape [K / 64, M].
        wscales (torch.Tensor): Weight scales of shape [K / 64, N].
        bias (torch.Tensor): Bias tensor of shape [N].
        act_unsigned (bool): Whether the activation is unsigned.

    Returns:
        torch.Tensor: The result of the matrix multiplication.
    """
    M = act.shape[0]
    N = wgt.shape[0]
    K = act.shape[1] * 2

    # Unpack activations
    act_unpacked = torch.zeros(M, K, dtype=torch.int8, device=act.device)
    for i in range(2):
        shift = i * 4
        if act_unsigned:
            act_unpacked[:, i::2] = (act >> shift) & 0xF
        else:
            act_unpacked[:, i::2] = ((act >> shift) & 0xF).to(torch.int8)
            act_unpacked[:, i::2][act_unpacked[:, i::2] > 7] -= 16

    # Unpack weights
    wgt_unpacked = torch.zeros(N, K, dtype=torch.int8, device=wgt.device)
    for i in range(2):
        shift = i * 4
        wgt_unpacked[:, i::2] = ((wgt >> shift) & 0xF).to(torch.int8)
        wgt_unpacked[:, i::2][wgt_unpacked[:, i::2] > 7] -= 16

    # Dequantize activations
    act_dequant = torch.zeros(M, K, dtype=torch.bfloat16, device=act.device)
    for m in range(M):
        for k_group in range(K // 64):
            scale = ascales[k_group, m]
            start_k = k_group * 64
            end_k = start_k + 64
            act_dequant[m, start_k:end_k] = act_unpacked[m, start_k:end_k].to(torch.bfloat16) * scale

    # Dequantize weights
    wgt_dequant = torch.zeros(N, K, dtype=torch.bfloat16, device=wgt.device)
    for n in range(N):
        for k_group in range(K // 64):
            scale = wscales[k_group, n]
            start_k = k_group * 64
            end_k = start_k + 64
            wgt_dequant[n, start_k:end_k] = wgt_unpacked[n, start_k:end_k].to(torch.bfloat16) * scale

    # Matrix multiplication
    output = torch.matmul(act_dequant, wgt_dequant.t())

    # Add bias
    if bias is not None:
        output += bias.to(torch.bfloat16)

    return output

def gemv_awq_reference(in_feats, kernel, scaling_factors, zeros, m, n, k, group_size):
    """
    Reference implementation for gemv_awq in pure PyTorch.

    Args:
        in_feats (torch.Tensor): Input features of shape [B, K].
        kernel (torch.Tensor): Quantized weights of shape [N, K // 8].
        scaling_factors (torch.Tensor): Scaling factors of shape [N, K // G].
        zeros (torch.Tensor): Zeros of shape [N, K // G].
        m (int): Batch size.
        n (int): Output features.
        k (int): Input features.
        group_size (int): Group size for quantization.

    Returns:
        torch.Tensor: The result of the matrix-vector multiplication.
    """
    B = m
    N = n
    K = k
    G = group_size

    # Unpack weights
    wgt_unpacked = torch.zeros(N, K, dtype=torch.int8, device=kernel.device)
    for i in range(8):
        shift = i * 4
        wgt_unpacked[:, i::8] = ((kernel >> shift) & 0xF).to(torch.int8)
        wgt_unpacked[:, i::8][wgt_unpacked[:, i::8] > 7] -= 16

    # Dequantize weights
    wgt_dequant = torch.zeros(N, K, dtype=torch.bfloat16, device=kernel.device)
    for n_idx in range(N):
        for k_group in range(K // G):
            scale = scaling_factors[n_idx, k_group]
            zero = zeros[n_idx, k_group]
            start_k = k_group * G
            end_k = start_k + G
            wgt_dequant[n_idx, start_k:end_k] = (wgt_unpacked[n_idx, start_k:end_k].to(torch.bfloat16) - zero) * scale

    # Matrix-vector multiplication
    output = torch.matmul(in_feats.to(torch.bfloat16), wgt_dequant.t())

    return output

def quantize_w4a4_act_fuse_lora_reference(input_tensor, lora_down, smooth=None):
    """
    Reference implementation for quantize_w4a4_act_fuse_lora in pure PyTorch.

    This function simulates three fused operations:
    1. Optional smoothing of the input activation.
    2. LoRA down-projection.
    3. Per-group 4-bit quantization of the (smoothed) activation.

    Args:
        input_tensor (torch.Tensor): The input activation tensor.
            - Shape: [M, N]
            - DType: torch.bfloat16
            - Layout: Row-major
        lora_down (torch.Tensor): The LoRA down-projection weight matrix.
            - Shape: [N, rank]
            - DType: torch.bfloat16
            - Layout: Row-major
        smooth (torch.Tensor, optional): An optional smoothing factor to apply to the input.
            - Shape: [N]
            - DType: torch.bfloat16
            - Layout: 1D Tensor

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
        - output (torch.Tensor): The 4-bit quantized and packed activation tensor.
            - Shape: [M, N / 2]
            - DType: torch.int8
            - Layout: Row-major, with two 4-bit values packed into each int8 byte.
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

    # --- 1. Optional Smoothing ---
    # Apply a smoothing factor to the input activation if provided. This is typically done
    # to make the activation distribution more uniform before quantization.
    # The operation is a column-wise multiplication.
    smoothed_input = input_tensor
    if smooth is not None:
        # Ensure smooth factor is broadcastable to [M, N]
        assert smooth.shape == (N,), "Smooth factor must have shape [N]"
        smoothed_input = input_tensor * smooth.to(input_tensor.dtype)

    # --- 2. LoRA Down-Projection ---
    # Perform the matrix multiplication for the LoRA down-projection.
    # The result is cast to float32, as is common for intermediate accumulators
    # to maintain precision.
    lora_act_out = torch.matmul(smoothed_input.to(torch.float32), lora_down.to(torch.float32))
    assert lora_act_out.shape == (M, rank)

    # --- 3. Per-Group 4-bit Quantization ---
    # Now, quantize the smoothed input tensor.

    # Reshape for grouped processing. Each group has 64 elements.
    # Shape becomes [M, N/64, 64]
    grouped_input = smoothed_input.view(M, N // 64, 64)

    # Find the maximum absolute value in each group to determine the scale.
    # The maximum value is used to scale the group to the 4-bit integer range [-8, 7].
    # Using abs().max() is a common way to find the dynamic range for symmetric quantization.
    abs_max = torch.abs(grouped_input).max(dim=-1, keepdim=True).values

    # Calculate the quantization scale. Avoid division by zero.
    # q_max is 7 for signed 4-bit integers.
    q_max = 7.0
    oscales = abs_max / q_max
    # Replace zeros with a small epsilon to prevent division by zero.
    oscales[oscales == 0] = 1e-6

    # Quantize the input by scaling it and rounding to the nearest integer.
    # The values are clamped to the [-8, 7] range.
    scaled_input = grouped_input / oscales
    quantized_input = torch.clamp(torch.round(scaled_input), -8, 7).to(torch.int8)

    # Pack the 4-bit integers into an int8 tensor.
    # Two 4-bit values are packed into a single byte (int8).
    # The lower 4 bits store the first value, and the upper 4 bits store the second.
    # We take slices of the quantized tensor and pack them.
    # The bitwise operations achieve this packing.
    low_nibble = quantized_input[..., 0::2] & 0x0F  # Values from even indices
    high_nibble = (quantized_input[..., 1::2] & 0x0F) << 4  # Values from odd indices

    # Combine the nibbles into a single byte.
    output = (low_nibble | high_nibble).view(M, N // 2)

    # Squeeze the scale tensor to its final shape.
    oscales = oscales.squeeze(-1)
    assert oscales.shape == (M, N // 64)

    return output, oscales, lora_act_out
