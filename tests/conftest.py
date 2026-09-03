"""Shared fixtures. Building the CUDA extension is expensive, so it happens once per session.

ops.py calls torch.utils.cpp_extension.load() with paths relative to the CWD, so every test
that touches the kernel must run from the repo root. chdir here rather than in each test.
"""
import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="also build and gate all bench variants (adds several minutes)")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: builds the full variant matrix")
    config.addinivalue_line("markers", "gpu: requires a CUDA device")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip = pytest.mark.skip(reason="needs --run-slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def _cwd_repo_root():
    prev = os.getcwd()
    os.chdir(REPO_ROOT)
    yield
    os.chdir(prev)


@pytest.fixture(scope="session")
def torch_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    return torch


@pytest.fixture(scope="session")
def matmul(torch_cuda):
    """The shipped entry point, built exactly as a user would get it."""
    from gemm_l40s.ops import matmul as _matmul
    return _matmul


@pytest.fixture(scope="session")
def tile(matmul):
    """Tile shape the shipped kernel is compiled with -- the current shape contract."""
    return {"M": 128, "N": 192, "K": 32}


@pytest.fixture(scope="session")
def variants(torch_cuda):
    """bench/variants3.cu -- the parameterised config carrying every bf16 configuration.

    This is the primary tested surface: the shipped matmul() is fp16-only, so bf16 (the
    training precision, and what docs/ROADMAP.md P1-2 targets) lives here. The warp grid and
    both copy thread layouts are template parameters, which is exactly the change P0-2 asks
    for and exactly the change that fails silently when done wrong.

    Session-scoped and built into a fixed directory, so the ~4 min of nvcc is paid once and
    ninja no-ops on every later run.
    """
    import time

    import torch.utils.cpp_extension as cpp_ext

    cutlass = os.environ.get("CUTLASS_DIR",
                             os.path.join(REPO_ROOT, "gemm_l40s", "csrc", "cutlass-3.5.0"))
    if not os.path.isdir(os.path.join(cutlass, "include", "cute")):
        pytest.skip(f"CUTLASS headers not found under {cutlass}; "
                    f"run `git submodule update --init --depth 1`")
    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("GEMM_ARCH", "8.9")
    for flag in ("-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
                 "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"):
        try:
            cpp_ext.COMMON_NVCC_FLAGS.remove(flag)
        except ValueError:
            pass
    build = os.path.join(REPO_ROOT, "bench", "build_tests")
    os.makedirs(build, exist_ok=True)
    t0 = time.time()
    ext = cpp_ext.load(name="gemm_variants_tests",
                       sources=[os.path.join(REPO_ROOT, "bench", "variants3.cu")],
                       extra_cuda_cflags=["-O2", "-std=c++17"],
                       extra_include_paths=[os.path.join(cutlass, "include"),
                                            os.path.join(cutlass, "tools/util/include")],
                       build_directory=build, verbose=False)
    elapsed = time.time() - t0
    if elapsed > 10:
        print(f"\n[built bf16/fp16 variant module in {elapsed:.0f}s; cached for later runs]")
    return ext


@pytest.fixture(scope="session")
def matmul_fp8(torch_cuda):
    """The shipped FP8 entry point (e4m3 in, fp32 accumulate, scaled, bf16 out)."""
    if torch_cuda.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 tensor cores need sm_89+")
    from gemm_l40s.ops import matmul_fp8 as _mm
    return _mm


@pytest.fixture(scope="session")
def fp8_variants(torch_cuda):
    """bench/variants_fp8.cu -- every FP8 config, for cross-config agreement gates."""
    import time

    import torch.utils.cpp_extension as cpp_ext

    if torch_cuda.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 tensor cores need sm_89+")
    cutlass = os.environ.get("CUTLASS_DIR",
                             os.path.join(REPO_ROOT, "gemm_l40s", "csrc", "cutlass-3.5.0"))
    if not os.path.isdir(os.path.join(cutlass, "include", "cute")):
        pytest.skip("CUTLASS headers not found; run `git submodule update --init --depth 1`")
    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("GEMM_ARCH", "8.9")
    for flag in ("-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
                 "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"):
        try:
            cpp_ext.COMMON_NVCC_FLAGS.remove(flag)
        except ValueError:
            pass
    build = os.path.join(REPO_ROOT, "bench", "build_fp8_tests")
    os.makedirs(build, exist_ok=True)
    t0 = time.time()
    ext = cpp_ext.load(name="gemm_fp8_variants_tests",
                       sources=[os.path.join(REPO_ROOT, "bench", "variants_fp8.cu")],
                       extra_cuda_cflags=["-O2", "-std=c++17"],
                       extra_include_paths=[os.path.join(cutlass, "include"),
                                            os.path.join(cutlass, "tools/util/include")],
                       build_directory=build, verbose=False)
    if time.time() - t0 > 10:
        print(f"\n[built fp8 variant module in {time.time() - t0:.0f}s; cached for later runs]")
    return ext
