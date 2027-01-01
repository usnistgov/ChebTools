import math

import numpy as np
import pytest

import ChebTools as CT


def wiggly(x):
    return math.sin(5*x) + 0.5*math.cos(13*x) + 0.1*x


def wiggly_pieces():
    edges = np.linspace(-3, 3, 27)
    return [CT.generate_Chebyshev_expansion(16, wiggly, a, b) for a, b in zip(edges[:-1], edges[1:])]


def test_real_roots_bernstein():
    ce = CT.generate_Chebyshev_expansion(12, lambda x: x**2 - 2, 1, 5)
    roots = ce.real_roots_bernstein()
    assert len(roots) == 1
    root = roots[0]
    assert root.x == pytest.approx(math.sqrt(2), abs=1e-14)
    assert root.certified is True
    assert 1 <= root.xlo <= root.x <= root.xhi <= 5
    assert "certified=True" in repr(root)


def test_tolerance():
    ce = CT.ChebyshevExpansion([2, 1], -1, 1)
    assert not ce.may_have_roots_bernstein()
    assert ce.may_have_roots_bernstein(tol=1.5)
    assert ce.real_roots_bernstein(tol=0.0) == []


def test_bernstein_coeffs():
    ce = CT.ChebyshevExpansion([0.5, -2, 0.25], -1, 1)
    data = ce.bernstein_coeffs()
    M = CT.bernstein_conversion_matrix(2)
    np.testing.assert_allclose(M, [[1, -1, 1], [1, 0, -3], [1, 1, 1]])
    np.testing.assert_allclose(data.b, M @ ce.coef(), rtol=1e-14)
    assert data.bmin == min(data.b)
    assert data.bmax == max(data.b)
    assert (data.tol > 0).all()


def test_isolate_roots_with_options():
    ce = CT.generate_Chebyshev_expansion(12, lambda x: (x - 0.3)**2, -1, 1)
    data = ce.bernstein_coeffs()
    opts = CT.BernsteinIsolateOptions(depth_max=3)
    assert (opts.depth_unknown, opts.depth_max, opts.node_budget) == (12, 3, 2000)
    coarse = CT.bernstein_isolate_roots(ce, data, opts=opts)
    fine = CT.bernstein_isolate_roots(ce, data)
    assert not any(r.certified for r in coarse + fine)
    assert coarse[0].xhi - coarse[0].xlo > 10*(fine[0].xhi - fine[0].xlo)
    # With a shift there are two simple roots
    shifted = CT.bernstein_isolate_roots(ce, data, y=0.01)
    assert [r.x for r in shifted] == pytest.approx([0.2, 0.4], abs=1e-13)
    assert all(r.certified for r in shifted)


def test_degree_limit():
    ce = CT.generate_Chebyshev_expansion(CT.bernstein_max_degree + 1, math.cos, 0, 10)
    with pytest.raises(ValueError):
        ce.real_roots_bernstein()
    with pytest.raises(ValueError):
        CT.bernstein_conversion_matrix(CT.bernstein_max_degree + 1)
    roots = CT.bernstein_real_roots_with_fallback(ce)
    assert roots == pytest.approx([math.pi*(i + 0.5) for i in range(3)], abs=1e-10)


def test_solve_for_x():
    pieces = wiggly_pieces()
    coll = CT.ChebyshevCollection(pieces)
    for y in np.linspace(-1.713, 1.707, 101):
        expected = [x for ce in pieces for x in sorted((ce - y).real_roots(True))]
        assert coll.solve_for_x(y) == pytest.approx(expected, abs=1e-10)
        assert all(abs(wiggly(x) - y) < 1e-9 for x in coll.solve_for_x(y))


def test_speed_test_runs():
    coll = CT.ChebyshevCollection(wiggly_pieces())
    times = CT.bernstein_root_speed_test(coll, np.linspace(-1, 1, 5), 1)
    assert set(times) == {"eigenvalues", "real_roots2", "Bernstein", "Bernstein[precomputed]"}
    assert all(t > 0 for t in times.values())
