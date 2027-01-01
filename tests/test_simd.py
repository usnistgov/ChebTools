import math
import pathlib
import platform

import numpy as np
import pytest

import ChebTools as CT


@pytest.fixture(params=["baseline", "avx2", "avx512"])
def level(request):
    """Run the test with each instruction set that this CPU supports"""
    original = CT.simd_get_level()
    try:
        CT.simd_set_level(request.param)
    except ValueError:
        pytest.skip("not supported by this CPU")
    yield request.param
    CT.simd_set_level(original)


def test_levels():
    assert CT.simd_get_level() == CT.simd_best_level()
    assert CT.simd_best_level() in ("baseline", "avx2", "avx512")
    with pytest.raises(ValueError):
        CT.simd_set_level("unknown")


@pytest.mark.skipif(platform.system() != "Linux" or platform.machine() != "x86_64", reason="only for Linux on x86_64")
def test_best_level_is_what_the_cpu_supports():
    lines = pathlib.Path("/proc/cpuinfo").read_text().splitlines()
    flags = next(line for line in lines if line.startswith("flags")).split()
    expected = "baseline"
    if {"avx2", "fma"} <= set(flags):
        expected = "avx512" if "avx512f" in flags else "avx2"
    assert CT.simd_best_level() == expected


def test_expansion(level):
    assert CT.simd_get_level() == level
    ce = CT.generate_Chebyshev_expansion(16, lambda x: math.exp(x) + x, 0, 1)
    x = np.linspace(0, 1, 101)
    y = ce.y(x)
    np.testing.assert_allclose(y, np.exp(x) + x, rtol=1e-14)
    np.testing.assert_allclose(ce.monotonic_solvex(y), x, atol=1e-14)
    assert isinstance(ce.monotonic_solvex(2.0), float)
    with pytest.raises(ValueError):
        ce.monotonic_solvex(np.array([2.0, 5.0]))


def test_collection(level):
    coll = CT.ChebyshevCollection(CT.dyadic_splitting(12, math.sin, -5, 5, 3, 1e-13, 8))
    x = np.random.default_rng(0).uniform(-5, 5, 1000)
    np.testing.assert_allclose(coll(x), np.sin(x), atol=1e-12)
    np.testing.assert_array_equal(coll.y_unsafe(x), coll(x))
    assert isinstance(coll(1.0), float)
    assert coll(-5.0) == pytest.approx(math.sin(-5), abs=1e-12)
    with pytest.raises(ValueError):
        coll(np.array([0.0, 6.0]))


@pytest.mark.parametrize("assume_monotonic", [True, False])
def test_inverse(level, assume_monotonic):
    coll = CT.ChebyshevCollection(CT.dyadic_splitting(12, math.exp, -2, 3, 3, 1e-13, 8))
    inv = coll.make_inverse(12, -2, 3, 3, 1e-13, 10, assume_monotonic=assume_monotonic)
    y = np.linspace(math.exp(-2), math.exp(3), 500)
    np.testing.assert_allclose(inv.y_unsafe(y), np.log(y), atol=1e-11)
