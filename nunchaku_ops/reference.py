import torch


def gemv_awq_ref_original(in_feats, kernel, scales, zeros, group_size):
    """
    A direct, loop-based reference implementation of the AWQ GEMV kernel logic.
    This serves as the ground truth for verifying vectorized/optimized versions.
    It is intentionally slow but easy to follow.
    """
    # Step 1: Initialization and constants
    device = kernel.device
    B, IC = in_feats.shape
    OC = scales.shape[1]

    # Constants derived from the kernel's structure
    NPerBlock = 2
    kInterleave = 4
    BlockSize = 256
    num_blocks = OC // (NPerBlock * kInterleave)
    act_forward_step = BlockSize * 32 // 4
    weight_step_k = BlockSize * 32
    num_iters = (IC + act_forward_step - 1) // act_forward_step

    # Pre-process scales, zeros, and weights
    scales = scales.t().contiguous()
    zeros = zeros.t().contiguous()

    # Unpack 8 4-bit nibbles from each int32 element in the kernel
    flat_kernel = kernel.view(-1)
    shifts = torch.arange(0, 32, 4, device=device)
    unpacked_all = ((flat_kernel.unsqueeze(-1) >> shifts) & 0xF).view(-1).to(torch.int32)

    # Output tensor
    final_output = torch.zeros(OC, dtype=torch.float32, device=device)

    # Define permutations, same as in the vectorized version
    simd_perm = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=device)
    shuffle_perm = torch.zeros(32, dtype=torch.long, device=device)
    for k in range(16):
        i_p = k // 4
        j_p = k % 4
        src_idx = i_p + j_p * 4
        shuffle_perm[k * 2] = src_idx * 2
        shuffle_perm[k * 2 + 1] = src_idx * 2 + 1

    # Step 2: Main loops mirroring the kernel's grid structure
    # These loops iterate through blocks, threads, and iterations
    for b in range(num_blocks):
        for t in range(BlockSize):
            for i in range(num_iters):
                # --- Calculate input chunk ---
                # This part depends only on thread (t) and iteration (i)
                act_k_offset = (t // 8) * 64 + (t % 2) * 32
                curr_input_start = act_k_offset + i * act_forward_step

                input_chunk = torch.zeros(32, device=device, dtype=torch.bfloat16)
                for k in range(32):
                    idx = curr_input_start + k
                    if idx < IC:
                        input_chunk[k] = in_feats[0, idx].to(torch.bfloat16)

                # --- Inner loop for dequantization and dot product ---
                for d in range(NPerBlock):
                    # --- Calculate output channel (OC) index ---
                    thd_row_offset = (t // 2) % 4
                    base_oc = b * 8 + thd_row_offset
                    curr_oc = base_oc + d * 4

                    # --- Gather and dequantize weights ---
                    weight_block_offset = b * 8 * IC
                    curr_k = t * 32 + i * weight_step_k
                    base_w_start = (d * 4 * IC) + curr_k + weight_block_offset

                    # Gather 32 weight elements for this operation
                    raw_w_linear = torch.zeros(32, dtype=torch.int32, device=device)
                    for k in range(32):
                        w_idx = (base_w_start + k) % unpacked_all.numel()
                        raw_w_linear[k] = unpacked_all[w_idx]

                    # Apply hardware-like permutations to the weights
                    raw_w_grouped = raw_w_linear.view(4, 8)
                    raw_w_reordered = raw_w_grouped[:, simd_perm].reshape(32)
                    w_final = raw_w_reordered[shuffle_perm]

                    # Get the correct scale and zero-point for this group
                    group_idx = min(curr_input_start // group_size, scales.shape[1] - 1)
                    s = scales[curr_oc, group_idx].to(torch.bfloat16)
                    z = zeros[curr_oc, group_idx].to(torch.bfloat16)

                    # Dequantize weights
                    w_deq = w_final.to(torch.bfloat16) * s + z

                    # --- Perform dot product and accumulate ---
                    dot_prod = (input_chunk * w_deq).float().sum()
                    final_output[curr_oc] += dot_prod

    return final_output.view(B, OC)


def gemv_awq_ref_vectorized(in_feats, kernel, scales, zeros, group_size):
    """
    This function replaces the original loops with broadcasted tensor operations
    to achieve a much higher performance while maintaining numerical equivalence.
    """

    # Step 1: Initialization and constants
    device = kernel.device
    B, IC = in_feats.shape
    OC = scales.shape[1] # Correctly get OC from the second dimension

    # Constants from the original kernel simulation
    NPerBlock = 2
    kInterleave = 4
    BlockSize = 256
    num_blocks = OC // (NPerBlock * kInterleave)
    act_forward_step = BlockSize * 32 // 4
    weight_step_k = BlockSize * 32
    num_iters = (IC + act_forward_step - 1) // act_forward_step

    # Transpose scales/zeros once at the beginning
    scales = scales.t().contiguous()
    zeros = zeros.t().contiguous()

    # Step 2: Unpack weights
    # Unpack 8 4-bit nibbles from each int32 element in the kernel
    flat_kernel = kernel.view(-1)
    shifts = torch.arange(0, 32, 4, device=device)
    unpacked_all = ((flat_kernel.unsqueeze(-1) >> shifts) & 0xF).view(-1).to(torch.int32)

    # Step 3: Create vectorized indices
    # Create a grid of indices corresponding to the loops in the original code
    # Dimensions: [num_blocks, BlockSize, num_iters, NPerBlock]
    b_idx = torch.arange(num_blocks, device=device)
    t_idx = torch.arange(BlockSize, device=device)
    i_idx = torch.arange(num_iters, device=device)
    d_idx = torch.arange(NPerBlock, device=device)

    # Use meshgrid to create a broadcastable grid of indices
    grid_b, grid_t, grid_i, grid_d = torch.meshgrid(b_idx, t_idx, i_idx, d_idx, indexing='ij')

    # Step 4: Calculate all intermediate values in a vectorized way
    # These calculations directly correspond to the variables inside the loops

    # OC-related calculations (depend on block and thread)
    thd_row_offsets = (grid_t // 2) % 4
    base_oc_map = grid_b * 8 + thd_row_offsets
    curr_oc_indices = base_oc_map + grid_d * 4

    # Weight-related calculations (depend on all 4 indices)
    weight_block_offsets = grid_b * 8 * IC
    curr_kk = grid_t * 32 + grid_i * weight_step_k
    base_w_starts = (grid_d * 4 * IC) + curr_kk + weight_block_offsets

    # Step 5: Gather and Dequantize in Chunks
    # This section vectorizes the innermost part of the loops

    # Define permutations
    simd_perm = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=device)
    shuffle_perm = torch.zeros(32, dtype=torch.long, device=device)
    for k in range(16):
        i = k // 4
        j = k % 4
        src_idx = i + j * 4
        shuffle_perm[k * 2] = src_idx * 2
        shuffle_perm[k * 2 + 1] = src_idx * 2 + 1

    # Prepare indices for gathering 32 elements for each "thread"
    arange_32 = torch.arange(32, device=device)

    # ---FIX---
    # Separate input chunk calculation, as it only depends on thread and iteration.
    grid_t_2d, grid_i_2d = torch.meshgrid(t_idx, i_idx, indexing='ij')
    act_k_offsets_2d = (grid_t_2d // 8) * 64 + (grid_t_2d % 2) * 32
    curr_input_starts_2d = act_k_offsets_2d + grid_i_2d * act_forward_step

    elem_indices = curr_input_starts_2d.unsqueeze(-1) + arange_32
    valid_mask = elem_indices < IC
    safe_indices = elem_indices.clamp(max=IC-1)
    inputs_chunk = in_feats[0, safe_indices].to(torch.bfloat16) * valid_mask # Shape: [BlockSize, num_iters, 32]
    # ---END FIX---

    # Gather and permute weights
    w_idx_map = (base_w_starts.unsqueeze(-1) + arange_32) % unpacked_all.numel()
    raw_w_linear = unpacked_all[w_idx_map]
    raw_w_grouped = raw_w_linear.view(num_blocks, BlockSize, num_iters, NPerBlock, 4, 8)
    raw_w_reordered = raw_w_grouped[..., simd_perm].reshape(num_blocks, BlockSize, num_iters, NPerBlock, 32)
    w_final = raw_w_reordered[..., shuffle_perm]

    # Gather scales and zeros
    group_indices = (curr_input_starts_2d // group_size).clamp(max=scales.shape[1]-1)
    # Reshape group_indices to be broadcastable with the 4D curr_oc_indices tensor
    s_val = scales[curr_oc_indices, group_indices.view(1, BlockSize, num_iters, 1)].to(torch.bfloat16)
    z_val = zeros[curr_oc_indices, group_indices.view(1, BlockSize, num_iters, 1)].to(torch.bfloat16)

    # Dequantize weights chunk
    w_deq_bf16 = w_final.to(torch.bfloat16) * s_val.unsqueeze(-1) + z_val.unsqueeze(-1)

    # Step 6: Perform dot product and accumulate
    # This is the vectorized equivalent of the matmul and accumulation

    # Reshape inputs_chunk to be broadcastable with the 4D w_deq_bf16 tensor
    prod_bf16 = inputs_chunk.view(1, BlockSize, num_iters, 1, 32) * w_deq_bf16
    dot = prod_bf16.float().sum(dim=-1)

    # Use index_add_ to accumulate results, which is safe for parallel additions
    final_output = torch.zeros(OC, dtype=torch.float32, device=device)
    final_output.index_add_(0, curr_oc_indices.flatten(), dot.flatten())

    return final_output.view(B, OC)


def _unpack_and_permute_awq_weights(kernel, IC, OC, device):
    """
    Unpacks and permutes the AWQ quantized weights.

    Args:
        kernel (torch.Tensor): The packed int32 quantized weights.
        IC (int): Number of input channels.
        OC (int): Number of output channels.
        device (torch.device): The device to perform the operations on.

    Returns:
        torch.Tensor: The unpacked and permuted weights.
    """
    # Constants from the kernel simulation
    NPerBlock = 2
    kInterleave = 4
    BlockSize = 256
    num_blocks = OC // (NPerBlock * kInterleave)
    weight_step_k = BlockSize * 32
    num_iters = (IC + (BlockSize * 32 // 4) - 1) // (BlockSize * 32 // 4)

    # Unpack 8 4-bit nibbles from each int32 element
    flat_kernel = kernel.view(-1)
    shifts = torch.arange(0, 32, 4, device=device)
    unpacked_all = ((flat_kernel.unsqueeze(-1) >> shifts) & 0xF).view(-1).to(torch.int32)

    # Define hardware-like permutations
    simd_perm = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=device)
    shuffle_perm = torch.zeros(32, dtype=torch.long, device=device)
    for k in range(16):
        i = k // 4
        j = k % 4
        src_idx = i + j * 4
        shuffle_perm[k * 2] = src_idx * 2
        shuffle_perm[k * 2 + 1] = src_idx * 2 + 1

    # Create vectorized indices for gathering
    b_idx = torch.arange(num_blocks, device=device)
    t_idx = torch.arange(BlockSize, device=device)
    i_idx = torch.arange(num_iters, device=device)
    d_idx = torch.arange(NPerBlock, device=device)
    arange_32 = torch.arange(32, device=device)

    grid_b, grid_t, grid_i, grid_d = torch.meshgrid(b_idx, t_idx, i_idx, d_idx, indexing='ij')

    # Calculate weight gather indices
    weight_block_offsets = grid_b * 8 * IC
    curr_kk = grid_t * 32 + grid_i * weight_step_k
    base_w_starts = (grid_d * 4 * IC) + curr_kk + weight_block_offsets

    w_idx_map = (base_w_starts.unsqueeze(-1) + arange_32) % unpacked_all.numel()
    raw_w_linear = unpacked_all[w_idx_map]

    # Apply permutations
    raw_w_grouped = raw_w_linear.view(num_blocks, BlockSize, num_iters, NPerBlock, 4, 8)
    raw_w_reordered = raw_w_grouped[..., simd_perm].reshape(num_blocks, BlockSize, num_iters, NPerBlock, 32)
    w_final = raw_w_reordered[..., shuffle_perm]

    return w_final


def gemv_awq_ref_reconstructed(in_feats, kernel, scales, zeros, group_size):
    """
    A refactored and simplified version of the vectorized AWQ GEMV reference.
    This version aims for clarity by abstracting complex operations.
    """
    # Step 1: Initialization and Setup
    device = kernel.device
    B, IC = in_feats.shape
    OC = scales.shape[1]

    # Constants from the kernel simulation
    NPerBlock = 2
    kInterleave = 4
    BlockSize = 256
    num_blocks = OC // (NPerBlock * kInterleave)
    act_forward_step = BlockSize * 32 // 4
    num_iters = (IC + act_forward_step - 1) // act_forward_step

    # Pre-transpose scales and zeros for easier gathering
    scales = scales.t().contiguous()
    zeros = zeros.t().contiguous()

    # Step 2: Unpack and Permute Weights
    # This complex operation is abstracted into a helper function.
    # The result `w_final` has a shape that aligns with the logical grid of
    # [num_blocks, BlockSize, num_iters, NPerBlock, 32]
    w_final = _unpack_and_permute_awq_weights(kernel, IC, OC, device)

    # Step 3: Vectorized Index Calculation for Inputs and Quant Params
    t_idx = torch.arange(BlockSize, device=device)
    i_idx = torch.arange(num_iters, device=device)
    grid_t, grid_i = torch.meshgrid(t_idx, i_idx, indexing='ij')

    # Calculate starting positions for input features for each "thread" and iteration
    act_k_offsets = (grid_t // 8) * 64 + (grid_t % 2) * 32
    curr_input_starts = act_k_offsets + grid_i * act_forward_step

    # Step 4: Gather Input Chunks
    arange_32 = torch.arange(32, device=device)
    elem_indices = curr_input_starts.unsqueeze(-1) + arange_32
    valid_mask = elem_indices < IC
    safe_indices = elem_indices.clamp(max=IC - 1)

    # Gather inputs, mask out-of-bounds values, and cast to bfloat16
    inputs_chunk = in_feats[0, safe_indices] * valid_mask
    inputs_chunk = inputs_chunk.to(torch.bfloat16)

    # Step 5: Gather Scales and Zeros
    # Determine the group index for each input chunk
    group_indices = (curr_input_starts // group_size).clamp(max=scales.shape[1] - 1)

    # Create indices for the output channels
    b_idx = torch.arange(num_blocks, device=device)
    d_idx = torch.arange(NPerBlock, device=device)
    grid_b, grid_t_oc, grid_d = torch.meshgrid(b_idx, t_idx, d_idx, indexing='ij')

    thd_row_offsets = (grid_t_oc // 2) % 4
    base_oc_map = grid_b * 8 + thd_row_offsets
    curr_oc_indices = base_oc_map + grid_d * 4

    # Expand dims of group_indices to match the 4D structure for broadcasting
    s_val = scales[curr_oc_indices.view(num_blocks, BlockSize, 1, NPerBlock), group_indices.view(1, BlockSize, num_iters, 1)].to(torch.bfloat16)
    z_val = zeros[curr_oc_indices.view(num_blocks, BlockSize, 1, NPerBlock), group_indices.view(1, BlockSize, num_iters, 1)].to(torch.bfloat16)

    # Step 6: Dequantize, Multiply, and Accumulate
    # Dequantize weights by applying scales and zeros
    w_deq_bf16 = w_final.to(torch.bfloat16) * s_val.unsqueeze(-1) + z_val.unsqueeze(-1)

    # Perform element-wise product (dot product)
    # Expand inputs_chunk for broadcasting over the OC dimensions
    prod_bf16 = inputs_chunk.view(1, BlockSize, num_iters, 1, 32) * w_deq_bf16

    # Sum the products and cast to float32 for accumulation
    dot = prod_bf16.float().sum(dim=-1)

    # Accumulate results into the final output tensor using index_add_
    # Expand curr_oc_indices to match the shape of the `dot` tensor before flattening.
    # This is crucial for correctness when num_iters > 1.
    expanded_oc_indices = curr_oc_indices.unsqueeze(2).expand(-1, -1, num_iters, -1)
    final_output = torch.zeros(OC, dtype=torch.float32, device=device)
    final_output.index_add_(0, expanded_oc_indices.flatten(), dot.flatten())

    return final_output.view(B, OC)
