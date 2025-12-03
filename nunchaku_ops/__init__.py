from importlib import metadata

try:
    __version__ = metadata.version("nunchaku_ops")
except metadata.PackageNotFoundError:
    __version__ = "0.0.0"

from .reference import gemm_w4a4_reference, gemv_awq_reference, quantize_w4a4_act_fuse_lora_reference
