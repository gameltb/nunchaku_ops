import os
import setuptools
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from distutils.dist import Distribution

class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):

        class CustomBuildExtension(BuildExtension):
            def build_extensions(self):
                for ext in self.extensions:
                    if not "cxx" in ext.extra_compile_args:
                        ext.extra_compile_args["cxx"] = []
                    if not "nvcc" in ext.extra_compile_args:
                        ext.extra_compile_args["nvcc"] = []
                    if self.compiler.compiler_type == "msvc":
                        ext.extra_compile_args["cxx"] += ext.extra_compile_args["msvc"]
                        ext.extra_compile_args["nvcc"] += ext.extra_compile_args["nvcc_msvc"]
                    else:
                        ext.extra_compile_args["cxx"] += ext.extra_compile_args["gcc"]
                super().build_extensions()

        INCLUDE_DIRS = []
        DEBUG = False

        def ncond(s) -> list:
            if DEBUG:
                return []
            else:
                return [s]

        def cond(s) -> list:
            if DEBUG:
                return [s]
            else:
                return []

        COMMON_FLAGS = []
        GCC_FLAGS = COMMON_FLAGS + [
            "-DENABLE_BF16=1",
            "-DBUILD_NUNCHAKU=1",
            "-fvisibility=hidden",
            "-g",
            "-std=c++20",
            "-UNDEBUG",
            "-Og",
        ]
        MSVC_FLAGS = [
            "/DENABLE_BF16=1",
            "/DBUILD_NUNCHAKU=1",
            "/std:c++20",
            "/UNDEBUG",
            "/Zc:__cplusplus",
        ]
        NVCC_FLAGS = (
            COMMON_FLAGS
            + [
                "-DENABLE_BF16=1",
                "-DBUILD_NUNCHAKU=1",
                "-gencode",
                "arch=compute_86,code=sm_86",
                "-gencode",
                "arch=compute_89,code=sm_89",
                "-g",
                "-std=c++20",
                "-UNDEBUG",
                "-Xcudafe",
                "--diag_suppress=20208",
                *cond("-G"),
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
                "-U__CUDA_NO_HALF2_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT162_OPERATORS__",
                "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
                "--threads=2",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--generate-line-info",
                "--ptxas-options=--allow-expensive-optimizations=true",
                "-DGLOG_USE_GLOG_EXPORT",
                "-DSPDLOG_USE_STD_FORMAT",
            ]
        )
        NVCC_MSVC_FLAGS = ["-Xcompiler", "/Zc:__cplusplus"]

        nunchaku_operators_extension = CUDAExtension(
            name="nunchaku_ops._C",
            sources=[
                "nunchaku_ops/csrc/operators.cpp",
                "nunchaku_ops/csrc/kernels/gemm_w4a4.cu",
                "nunchaku_ops/csrc/kernels/awq/gemv_awq.cu",
            ],
            extra_compile_args={
                "gcc": GCC_FLAGS,
                "msvc": MSVC_FLAGS,
                "nvcc": NVCC_FLAGS,
                "nvcc_msvc": NVCC_MSVC_FLAGS,
            },
            include_dirs=INCLUDE_DIRS,
        )

        dist = Distribution(
            dict(
                name="nunchaku_ops",
                version=version,
                packages=setuptools.find_packages(),
                ext_modules=[nunchaku_operators_extension],
                cmdclass=dict(build_ext=CustomBuildExtension),
            )
        )

        dist.run_command("build_ext")

        build_ext_cmd = dist.get_command_obj("build_ext")
        built_ext_path = build_ext_cmd.get_outputs()[0]

        ext_filename = os.path.basename(built_ext_path)

        build_data["force_include"] = {
            built_ext_path: f"nunchaku_ops/{ext_filename}"
        }
