import torch
import pytest

from nunchaku_ops.reference import (
    gemv_awq_ref_original,
    gemv_awq_ref_vectorized,
    gemv_awq_ref_reconstructed,
)

@pytest.mark.parametrize("IC, OC", [(256, 512), (4096, 1024)])
@pytest.mark.parametrize("group_size", [64, 128])
def test_gemv_awq_ref_implementations(IC, OC, group_size):
    """
    Verify that all three AWQ GEMV reference implementations produce
    numerically equivalent results.
    """
    # Use a fixed seed for reproducibility
    torch.manual_seed(0)

    # Determine the device to run on (CUDA if available)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Create random inputs ---
    B = 1
    in_feats = torch.randn(B, IC, dtype=torch.float16, device=device).to(torch.float32)

    # Kernel is stored as int32, where each int packs 8 4-bit values
    kernel = torch.randint(
        -2147483648, 2147483647, (OC * IC // 8,), dtype=torch.int32, device=device
    )

    # Scales and zeros are per-group
    num_groups = IC // group_size
    scales = torch.randn(num_groups, OC, dtype=torch.float16, device=device).to(torch.float32)
    zeros = torch.randn(num_groups, OC, dtype=torch.float16, device=device).to(torch.float32)

    # --- Run all three implementations ---
    output_original = gemv_awq_ref_original(
        in_feats, kernel.clone(), scales.clone(), zeros.clone(), group_size
    )
    output_vectorized = gemv_awq_ref_vectorized(
        in_feats, kernel.clone(), scales.clone(), zeros.clone(), group_size
    )
    output_reconstructed = gemv_awq_ref_reconstructed(
        in_feats, kernel.clone(), scales.clone(), zeros.clone(), group_size
    )

    # --- Verify numerical equivalence ---
    # The original loop-based version is the ground truth.
    # We expect the vectorized and reconstructed versions to be very close.
    # A small tolerance is allowed for potential floating point discrepancies.
    assert torch.allclose(
        output_original, output_vectorized, atol=1e-3, rtol=1e-3
    ), "Original and Vectorized outputs do not match!"

    assert torch.allclose(
        output_original, output_reconstructed, atol=1e-3, rtol=1e-3
    ), "Original and Reconstructed outputs do not match!"
