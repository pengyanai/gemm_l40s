"""Gates that run anywhere -- no CUDA, no compiler. Cheap enough for every commit."""
import os
import subprocess

import pytest

import tolerance

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_tolerance_model_bounds_measured_data():
    """The error budget is derived, so the derivation itself is under test.

    If someone retunes the constants in tolerance.py, this says whether the model still
    bounds every maxerr actually measured on L40S -- and whether it is still tight enough
    to be a gate rather than a rubber stamp.
    """
    worst = tolerance.self_check()
    assert 0.05 < worst < 1.0, f"worst measured case uses {worst:.1%} of budget"


def test_tolerance_scales_with_k_and_accumulator():
    """Guards the two properties that make a single hard-coded atol wrong."""
    f = tolerance.budget
    # fp16 accumulate grows linearly in K; fp32 accumulate grows as sqrt(K)
    assert f(1024, 1024, 8192, "float16", "f16", .1, .1) / \
           f(1024, 1024, 2048, "float16", "f16", .1, .1) == pytest.approx(4.0, rel=1e-6)
    assert f(1024, 1024, 8192, "float16", "f32", .1, .1) / \
           f(1024, 1024, 2048, "float16", "f32", .1, .1) == pytest.approx(2.0, rel=1e-6)
    # bf16 has 3 fewer mantissa bits than fp16 -> 8x the budget at equal shape
    assert f(1024, 1024, 4096, "bfloat16", "f32", .1, .1) / \
           f(1024, 1024, 4096, "float16", "f32", .1, .1) == pytest.approx(8.0, rel=1e-6)
    # budget must track operand magnitude, not assume unit scale
    assert f(1024, 1024, 4096, "float16", "f16", 1.0, 1.0) / \
           f(1024, 1024, 4096, "float16", "f16", 0.1, 0.1) == pytest.approx(100.0, rel=1e-6)


def test_bench_headers_match_kernel_source():
    """bench/ must measure the shipped kernel, not a copy that drifted away from it.

    bench/gemm_kernel*.cuh are generated from gemm_l40s/csrc/gemm_tn.cu. Regenerating them
    must be a no-op; if it is not, either the kernel changed without the benchmark being
    refreshed, or someone hand-edited a generated file.
    """
    script = os.path.join(REPO, "bench", "gen_kernel_headers.sh")
    assert os.access(script, os.X_OK), "bench/gen_kernel_headers.sh is not executable"
    before = {}
    for name in ("gemm_kernel.cuh", "gemm_kernel_swz.cuh"):
        p = os.path.join(REPO, "bench", name)
        assert os.path.exists(p), f"missing generated header {name}"
        before[name] = open(p, "rb").read()

    r = subprocess.run([script], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, f"generator failed:\n{r.stderr}"

    for name, old in before.items():
        new = open(os.path.join(REPO, "bench", name), "rb").read()
        assert new == old, (
            f"bench/{name} is stale: regenerating it changes the file. Either gemm_tn.cu "
            f"changed and the benchmark was not refreshed, or the header was hand-edited. "
            f"Run bench/gen_kernel_headers.sh and re-review the benchmark numbers.")


def test_kernel_source_still_has_the_shape_the_generator_expects():
    """The generator slices gemm_tn.cu by line number; fail loudly if that assumption breaks."""
    src = open(os.path.join(REPO, "gemm_l40s", "csrc", "gemm_tn.cu")).read().splitlines()
    assert len(src) > 210, "gemm_tn.cu is shorter than the generator's kernel slice"
    assert src[209].strip() == "}", (
        f"line 210 of gemm_tn.cu is {src[209]!r}, not the kernel's closing brace -- "
        f"update KERNEL_END in bench/gen_kernel_headers.sh")


def test_readme_states_the_shape_contract():
    """The contract is a correctness property; it must not disappear from the README."""
    readme = open(os.path.join(REPO, "README.md")).read()
    assert "128" in readme and "192" in readme and "32" in readme
    assert "predication" in readme.lower(), \
        "README no longer warns that the kernel has no predication"
