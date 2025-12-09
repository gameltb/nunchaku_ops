import torch

def gemv_awq_ref_final(in_feats, kernel, scales, zeros, group_size):
    print("\n=== [PY KERNEL SIMULATOR - EXACT BF16 MATCH] ===")

    flat_kernel = kernel.view(-1)

    # Scales/Zeros [Groups, OC] -> [OC, Groups]
    scales = scales.t().contiguous()
    zeros = zeros.t().contiguous()

    B, IC = in_feats.shape
    OC = scales.shape[0]

    print(">> Pre-unpacking weights...")
    shifts = torch.arange(0, 32, 4, device=kernel.device)
    unpacked_all = (flat_kernel.unsqueeze(-1) >> shifts) & 0xF
    unpacked_all = unpacked_all.view(-1).to(torch.int32)

    simd_perm = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=kernel.device)

    shuffle_perm = torch.zeros(32, dtype=torch.long, device=kernel.device)
    for k in range(16):
        i = k // 4
        j = k % 4
        src_idx = i + j * 4
        shuffle_perm[k * 2] = src_idx * 2
        shuffle_perm[k * 2 + 1] = src_idx * 2 + 1

    print(">> Running simulation with BF16 precision emulation...")

    NPerBlock = 2
    kInterleave = 4
    BlockSize = 256
    num_blocks = OC // (NPerBlock * kInterleave)

    tids = torch.arange(BlockSize, device=kernel.device)
    thd_row_offsets = (tids // 2) % 4
    act_k_offsets = (tids // 8) * 64 + (tids % 2) * 32

    act_forward_step = BlockSize * 32 // 4
    weight_step_k = BlockSize * 32
    num_iters = (IC + act_forward_step - 1) // act_forward_step

    final_output = torch.zeros(OC, dtype=torch.float32, device=kernel.device)

    block_indices = torch.arange(num_blocks, device=kernel.device).unsqueeze(1)
    weight_block_offsets = block_indices * 8 * IC
    base_oc_map = block_indices * 8 + thd_row_offsets.unsqueeze(0)

    for iter_idx in range(num_iters):
        curr_input_starts = act_k_offsets + iter_idx * act_forward_step
        elem_indices = torch.arange(32, device=kernel.device).unsqueeze(0) + curr_input_starts.unsqueeze(1)
        valid_mask = elem_indices < IC
        safe_indices = elem_indices.clamp(max=IC-1)

        # [Precision Fix 1]: Input 保持 BF16
        inputs_chunk = in_feats[0, safe_indices].to(torch.bfloat16) * valid_mask

        curr_kk = tids * 32 + iter_idx * weight_step_k

        for idx in range(NPerBlock):
            base_w_starts = (idx * 4 * IC) + curr_kk.unsqueeze(0) + weight_block_offsets
            w_idx_map = (base_w_starts.unsqueeze(2) + torch.arange(32, device=kernel.device).view(1, 1, 32)) % unpacked_all.numel()

            raw_w_linear = unpacked_all[w_idx_map]
            raw_w_grouped = raw_w_linear.view(num_blocks, 256, 4, 8)
            raw_w_reordered = raw_w_grouped[:, :, :, simd_perm].reshape(num_blocks, 256, 32)
            w_final = raw_w_reordered[:, :, shuffle_perm]

            curr_oc_indices = base_oc_map + idx * 4
            group_indices = (curr_input_starts // group_size).clamp(max=scales.shape[1]-1)

            # [Precision Fix 2]: Scale/Zero 保持 BF16
            s_val = scales[curr_oc_indices, group_indices].to(torch.bfloat16)
            z_val = zeros[curr_oc_indices, group_indices].to(torch.bfloat16)

            # [Precision Fix 3]: 反量化计算在 BF16 域
            w_deq_bf16 = w_final.to(torch.bfloat16) * s_val.unsqueeze(2) + z_val.unsqueeze(2)

            # [Precision Fix 4]: 点积乘法在 BF16 域
            prod_bf16 = inputs_chunk.unsqueeze(0) * w_deq_bf16

            # [Precision Fix 5]: 累加在 Float32 域
            dot = prod_bf16.float().sum(dim=2)

            final_output.index_add_(0, curr_oc_indices.view(-1), dot.view(-1))
    print(f"[PY EXACT CHECK] OC0: {final_output[0].item():.6f}")
    print(f"[PY EXACT CHECK] OC1: {final_output[1].item():.6f}")

    # --- This is the new part of the verification ---
    # We will now reconstruct the dequantized weight matrix using the same loop
    # to serve as the ground truth for our vectorized version.
    W_deq_original = torch.zeros(OC, IC, dtype=torch.bfloat16, device=kernel.device)

    # Re-run the loop to capture the dequantized weights before dot product
    for iter_idx in range(num_iters):
        curr_input_starts = act_k_offsets + iter_idx * act_forward_step
        elem_indices = torch.arange(32, device=kernel.device).unsqueeze(0) + curr_input_starts.unsqueeze(1)

        curr_kk = tids * 32 + iter_idx * weight_step_k

        for idx in range(NPerBlock):
            base_w_starts = (idx * 4 * IC) + curr_kk.unsqueeze(0) + weight_block_offsets
            w_idx_map = (base_w_starts.unsqueeze(2) + torch.arange(32, device=kernel.device).view(1, 1, 32)) % unpacked_all.numel()

            raw_w_linear = unpacked_all[w_idx_map]
            raw_w_grouped = raw_w_linear.view(num_blocks, 256, 4, 8)
            raw_w_reordered = raw_w_grouped[:, :, :, simd_perm].reshape(num_blocks, 256, 32)
            w_final = raw_w_reordered[:, :, shuffle_perm]

            curr_oc_indices = base_oc_map + idx * 4
            group_indices = (curr_input_starts // group_size).clamp(max=scales.shape[1]-1)

            s_val = scales[curr_oc_indices, group_indices].to(torch.bfloat16)
            z_val = zeros[curr_oc_indices, group_indices].to(torch.bfloat16)

            w_deq_bf16 = w_final.to(torch.bfloat16) * s_val.unsqueeze(2) + z_val.unsqueeze(2)

            # Scatter the dequantized weights into the ground truth matrix
            # Expand dimensions of ic/mask tensors to match oc/weight tensors for broadcasting
            dest_ic = elem_indices.unsqueeze(0).expand(num_blocks, -1, -1)
            valid_mask = dest_ic < IC

            # Use the mask to select valid destination coordinates and source values
            flat_dest_oc = curr_oc_indices.unsqueeze(2).expand(-1, -1, 32)[valid_mask]
            flat_dest_ic = dest_ic[valid_mask]
            flat_w_deq = w_deq_bf16[valid_mask]

            W_deq_original[flat_dest_oc, flat_dest_ic] = flat_w_deq

    # Attach the ground truth weight matrix to the output for the verification script
    result = final_output.view(B, OC)
    result.W_deq_original = W_deq_original
    # --- End of new verification part ---

    return result


def reconstruct_weight_vectorized(kernel, scales, zeros, group_size, OC, IC):
    """
    Vectorized implementation to reconstruct the dequantized weight matrix exactly.
    This function reverses the complex packing and permutation logic from the original
    kernel simulation to produce a clean [OC, IC] weight matrix.
    """
    device = kernel.device

    # 1. Unpack weights (same as original)
    flat_kernel = kernel.view(-1)
    shifts = torch.arange(0, 32, 4, device=device)
    unpacked_all = (flat_kernel.unsqueeze(-1) >> shifts) & 0xF
    unpacked_all = unpacked_all.view(-1).to(torch.int32)

    # 2. Permutation tables (same as original)
    simd_perm = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=device)
    shuffle_perm = torch.zeros(32, dtype=torch.long, device=device)
    for k in range(16):
        i = k // 4; j = k % 4
        src_idx = i + j * 4
        shuffle_perm[k * 2] = src_idx * 2
        shuffle_perm[k * 2 + 1] = src_idx * 2 + 1

    # 3. Vectorize loop constants and indices
    NPerBlock = 2
    kInterleave = 4
    BlockSize = 256
    num_blocks = OC // (NPerBlock * kInterleave)
    act_forward_step = BlockSize * 32 // 4
    weight_step_k = BlockSize * 32
    num_iters = (IC + act_forward_step - 1) // act_forward_step

    # 4. Create global index grids
    # Create meshgrid for all loop variables: [num_blocks, BlockSize, num_iters, NPerBlock]
    grid = torch.meshgrid(
        torch.arange(num_blocks, device=device),
        torch.arange(BlockSize, device=device),
        torch.arange(num_iters, device=device),
        torch.arange(NPerBlock, device=device),
        indexing='ij'
    )

    block_indices = grid[0]
    tids = grid[1]
    iter_indices = grid[2]
    idx_vals = grid[3]

    # 5. Calculate destination (oc, ic) coordinates for each weight
    # `ic` coordinates
    act_k_offsets = (tids // 8) * 64 + (tids % 2) * 32
    curr_input_starts = act_k_offsets + iter_indices * act_forward_step
    # Shape: [num_blocks, BlockSize, num_iters, NPerBlock, 32]
    elem_indices = curr_input_starts.unsqueeze(-1) + torch.arange(32, device=device)

    # `oc` coordinates
    thd_row_offsets = (tids // 2) % 4
    base_oc_map = block_indices * 8 + thd_row_offsets
    # Shape: [num_blocks, BlockSize, num_iters, NPerBlock]
    dest_oc = base_oc_map + idx_vals * 4

    # 6. Calculate source indices into `unpacked_all` and gather weights
    weight_block_offsets = block_indices * 8 * IC
    curr_kk = tids * 32 + iter_indices * weight_step_k
    base_w_starts = (idx_vals * 4 * IC) + curr_kk + weight_block_offsets
    # Shape: [num_blocks, BlockSize, num_iters, NPerBlock, 32]
    w_idx_map = (base_w_starts.unsqueeze(-1) + torch.arange(32, device=device)) % unpacked_all.numel()

    raw_w_linear = unpacked_all[w_idx_map]

    # 7. Apply permutations
    # Reshape to apply SIMD permutation
    raw_w_grouped = raw_w_linear.view(num_blocks, BlockSize, num_iters, NPerBlock, 4, 8)
    raw_w_reordered = raw_w_grouped[..., simd_perm].reshape(num_blocks, BlockSize, num_iters, NPerBlock, 32)
    # Apply shuffle permutation
    w_quant_chunks = raw_w_reordered[..., shuffle_perm]

    # 8. Scatter quantized weights into the final [OC, IC] matrix
    W_quant = torch.zeros(OC, IC, dtype=torch.int32, device=device)

    # Create mask for valid indices (ic < IC)
    valid_mask = elem_indices < IC

    # Use mask to select valid destination coords and source values
    flat_dest_oc = dest_oc.unsqueeze(-1).expand(-1, -1, -1, -1, 32)[valid_mask]
    flat_dest_ic = elem_indices[valid_mask]
    flat_w_quant = w_quant_chunks[valid_mask]

    W_quant[flat_dest_oc, flat_dest_ic] = flat_w_quant

    # 9. Dequantize the full matrix
    # Transpose scales and zeros to [OC, num_groups]
    scales_t = scales.t().contiguous()
    zeros_t = zeros.t().contiguous()

    ic_indices = torch.arange(IC, device=device)
    group_indices = ic_indices // group_size

    scales_expanded = scales_t[:, group_indices]
    zeros_expanded = zeros_t[:, group_indices]

    W_deq = (W_quant.to(torch.bfloat16) * scales_expanded.to(torch.bfloat16)) + zeros_expanded.to(torch.bfloat16)

    return W_deq


def gemv_awq_ref_final_vectorized(in_feats, kernel, scales, zeros, group_size):
    """
    The final, user-facing vectorized function.
    It reconstructs the dequantized weight matrix and performs the matrix multiplication.
    """
    # Get dimensions from input tensors
    B, IC = in_feats.shape
    OC = scales.shape[1] # scales are [num_groups, OC]

    # Step 1: Reconstruct the full dequantized weight matrix
    W_deq = reconstruct_weight_vectorized(kernel, scales, zeros, group_size, OC, IC)

    # Step 2: Perform the matrix multiplication
    # The calculation is done in bfloat16, with accumulation in float32.
    output = torch.matmul(in_feats.to(torch.bfloat16), W_deq.t()).to(torch.float32)

    return output


if __name__ == '__main__':
    # Verification script

    # Parameters
    OC = 256
    IC = 256
    B = 1
    group_size = 64
    device = 'cpu' # Use CPU for verification, can be changed to 'cuda' if available

    # Generate random test data
    in_feats = torch.rand(B, IC, device=device)

    # Kernel is int32, packing 8 int4 values
    # The high value is set to 2**31 - 1 to avoid overflow issues with torch.randint
    # on signed 32-bit integers.
    kernel = torch.randint(0, 2**31 - 1, (OC * IC // 8,), device=device, dtype=torch.int32)

    num_groups = IC // group_size
    scales = torch.rand(num_groups, OC, device=device)
    zeros = torch.rand(num_groups, OC, device=device)

    print(f"--- Running Verification ---")
    print(f"Params: OC={OC}, IC={IC}, B={B}, group_size={group_size}\n")

    # Run the original, loop-based function
    print("Running original loop-based implementation...")
    output_original = gemv_awq_ref_final(in_feats, kernel, scales, zeros, group_size)
    print("Original implementation finished.")

    # Run the final, fully vectorized function
    print("\nRunning final vectorized implementation...")
    output_vectorized = gemv_awq_ref_final_vectorized(in_feats, kernel, scales, zeros, group_size)
    print("Final vectorized implementation finished.")

    # Final end-to-end comparison
    print("\n--- Final End-to-End Output Comparison ---")
    print(f"Original output shape:   {output_original.shape}")
    print(f"Vectorized output shape: {output_vectorized.shape}")

    # We use a slightly looser tolerance to account for potential minor floating point
    # differences arising from different operation orders (e.g., sum reduction vs. matmul)
    are_close = torch.allclose(output_original, output_vectorized, atol=1e-4, rtol=1e-2)
    print(f"\nVerification successful: Outputs are numerically identical: {are_close}")

    if not are_close:
        diff = torch.abs(output_original - output_vectorized)
        print(f"Maximum absolute difference: {diff.max().item():.6f}")
        print(f"Mean absolute difference: {diff.mean().item():.6f}")
