# Bernstein-basis real-root isolation (issue #35) — design

Status: approved in discussion 2026-10-03, pending written-spec review.
Issue: https://github.com/usnistgov/ChebTools/issues/35

## Goal

Add a certified real-root finder for Chebyshev expansions based on Chebyshev→Bernstein
conversion, convex-hull/Descartes exclusion and de Casteljau subdivision, and switch the
existing piecewise root-finding callers to it. Expose all of it in Python.

## Evidence (throwaway spike, Apple M1, -O2)

- 26 intervals × degree 17, 20 000 random y: eigen `real_roots` 828 µs/call,
  `real_roots2` 49 µs (14 missed / 12 spurious roots vs eigen), Bernstein converting
  per call 16 µs, Bernstein with precomputed per-interval coefficients 6.8 µs.
  Bernstein: 0 missed, 0 spurious, all certified.
- Conversion matrix growth: max|M| ≈ 9e4 at n=17, 3e9 at n=32. Accurate to ~1e-12 at
  n ≤ 17 even for worst-case coefficients. Users keep degree ≲ 16 and split intervals,
  so a cap with eigen fallback is sufficient.
- Edge cases needing explicit handling: roots on a split point (use off-centre split),
  roots at domain ends (report the endpoint when its value is within tol).

## Scope

In: new `bernstein` module; three new `ChebyshevExpansion` members; switching
`ChebyshevCollection::solve_for_x`, `make_inverse` (non-monotonic path),
`ChebyshevCollection::get_extrema`, and `ChebyshevExpansion::real_roots_intervals`;
nanobind + pybind11 bindings; C++ and Python tests; Python tests in wheel CI; benchmark.

Out: changing `has_real_roots_Descartes` (kept as is); extremum min/max classification;
deduplicating roots on shared interval boundaries; changes to `real_roots`/`real_roots2`.

## 1. Module and API

New `include/ChebTools/bernstein.h`, `src/bernstein.cpp` (added to `SOURCES` in
`CMakeLists.txt`), namespace `ChebTools::bernstein`.

```cpp
constexpr int max_degree = 32;

// b = M c on [-1,1]. All degrees 0..max_degree built once in long double from the
// T_{k+1} = 2x T_k - T_{k-1} recurrence (Bernstein multiply-by-x + degree elevation),
// stored in a function-local static (thread-safe init, lock-free reads).
// Throws std::invalid_argument if degree < 0 or > max_degree.
const Eigen::MatrixXd& conversion_matrix(int degree);

struct BernsteinData {
    Eigen::VectorXd b;    // Bernstein coefficients of f on [-1,1]
    Eigen::VectorXd tol;  // per-coefficient error bound; |b_j| <= tol_j => sign unknown
    double bmin, bmax;    // min/max of b
};
// tol_j = 2.3e-16*(n+2)*sum_k |M_jk c_k| + usertol
BernsteinData to_bernstein(const Eigen::VectorXd& cheb_coeffs, double usertol = 0);

struct Root { double x; bool certified; double xlo, xhi; };  // [-1,1] coordinates

struct IsolateOptions { int depth_unknown = 12; int depth_max = 50; int node_budget = 2000; };

// All real roots of (f - y) on [-1,1]. The shift by y is applied as b - y (exact in the
// Bernstein basis); tol gets + eps*|y|.
std::vector<Root> isolate_roots(const ChebyshevExpansion& f, const BernsteinData& data,
                                double y = 0, const IsolateOptions& opts = {});

// Convex hull + Descartes only. false => f - y certainly has no root on [-1,1].
bool may_have_roots(const BernsteinData& data, double y = 0);

// Real roots of (f - y) in [f.xmin(), f.xmax()], x units. Bernstein isolation; falls back
// to (f - y).real_roots(true) if degree > max_degree or any root is uncertified.
// data == nullptr => convert on the fly.
std::vector<double> real_roots_with_fallback(const ChebyshevExpansion& f, double y = 0,
                                             const BernsteinData* data = nullptr);
```

### isolate_roots algorithm

Degree 0 (constant) → no roots, matching `real_roots`.

Explicit stack of (coefficients, tol, interval in [-1,1], depth). For each node, classify each
coefficient's sign as +, −, or unknown (|b_j − y| ≤ tol_j).

1. No unknowns and sign-change count V = 0 → discard (covers the convex-hull case).
2. No unknowns and V = 1 → exactly one root; refine with Illinois on the Chebyshev form
   (`y_Clenshaw_xscaled(x) − y`) in the bracket to |b−a| ≤ 4 eps·max(1,|x|); emit certified.
3. Guard hit (unknowns present and depth ≥ depth_unknown, or depth ≥ depth_max, or node
   count ≥ node_budget) → emit uncertified:
   - left end value within tol → root at left end; else right end value within tol → right end;
   - else end values of opposite sign → Illinois root;
   - else bracket midpoint (possible even multiplicity).
4. Otherwise de Casteljau split at t = 0.4921875 (off-centre so symmetric roots such as
   x = 0 never land on a split point); tol propagated through the same convex combinations
   plus eps·|w_j| rounding per level. Push right then left (left processed first, so output
   is ascending).

### ChebyshevExpansion members (thin wrappers)

- `bernstein::BernsteinData bernstein_coeffs() const`
- `std::vector<bernstein::Root> real_roots_bernstein(double tol = 0) const` — roots and
  brackets mapped to [xmin, xmax]; throws `std::invalid_argument` if degree > max_degree.
- `bool may_have_roots_bernstein(double tol = 0) const`

In all of these, `tol` is an absolute threshold in the units of f (added to the computed
rounding bound), unlike the relative `reltol` of `has_real_roots_Descartes`, which is unchanged.

## 2. Caller integration

- `ChebyshevCollection` gains private `std::vector<bernstein::BernsteinData> m_bern`, built
  in the constructor (one matvec per interval); intervals with degree > max_degree get an
  empty entry (b.size() == 0), which `real_roots_with_fallback` treats as "use eigen".
- `solve_for_x(y)`: for each i, `real_roots_with_fallback(m_exps[i], y, &m_bern[i])`
  (was `real_roots2`).
- `make_inverse` non-monotonic path: same replacement of `(ex - y).real_roots2(true)`;
  node-equality and range-overlap logic unchanged.
- `get_extrema()`: `real_roots_with_fallback(ex.deriv(1))` (was `real_roots(true)`); not cached.
- `real_roots_intervals(segments, only_in_domain)`: `true` → `real_roots_with_fallback(seg)`;
  `false` → unchanged eigen path.

Unchanged behaviour: output is a flat `std::vector<double>`, interval by interval, ascending
within each interval; a root on a shared boundary may still appear twice.

## 3. Python interface

Both `src/nanobind_wrapper.cpp` (shipped) and `src/pybind11_wrapper.cpp` (kept in step).

```python
CT.BernsteinRoot            # read-only .x .certified .xlo .xhi, __repr__
CT.BernsteinData            # read-only .b .tol (numpy) .bmin .bmax
CT.BernsteinIsolateOptions(depth_unknown=12, depth_max=50, node_budget=2000)  # read/write
CT.bernstein_max_degree     # 32

ce.bernstein_coeffs()                 -> BernsteinData
ce.real_roots_bernstein(tol=0.0)      -> list[BernsteinRoot]   # ValueError if degree > 32
ce.may_have_roots_bernstein(tol=0.0)  -> bool

CT.bernstein_conversion_matrix(degree)                                   -> ndarray
CT.bernstein_isolate_roots(ce, data, y=0.0, opts=BernsteinIsolateOptions()) -> list[BernsteinRoot]
CT.bernstein_real_roots_with_fallback(ce, y=0.0)                         -> list[float]
```

Flat `bernstein_`-prefixed names (no submodule; `__init__.py` star-imports the extension).
`src/ChebTools/ChebTools.pyi` regenerated by the existing `nanobind_add_stub` target.
`std::invalid_argument` maps to `ValueError` in both binding libraries.

## 4. Testing

C++ (`tests/tests.cpp`, tag `[bernstein]`, runs in `runcatch.yml`):

1. Conversion matrix, n = 0..32: Bernstein de Casteljau evaluation vs Clenshaw at several t
   within a degree-scaled tolerance; T₀ row sums = 1; b_0 = f(−1), b_n = f(+1).
2. Agreement: 26 × degree-16 piecewise wiggly function, many y; every in-domain eigen root
   matched within 1e-10, no extras, all certified.
3. Hard cases: close pairs 1e-3 / 1e-6 → two certified; 1e-9 pair and double root →
   uncertified in bracket; tangent miss by 1e-12 → none; roots at x = ±1 → exactly ±1;
   root at domain midpoint → single certified root.
4. Fallback: double root through `real_roots_with_fallback` equals
   `(f − y).real_roots(true)`; degree 40 uses eigen path; `real_roots_bernstein` throws
   for degree > 32.
5. Callers: `solve_for_x` agrees with brute-force eigen; existing `make_inverse` /
   `get_extrema` tests pass; `real_roots_intervals(..., false)` output unchanged.
6. `may_have_roots_bernstein` agrees with `has_real_roots_Descartes` on its two existing
   test fixtures and never returns false when a root exists.

Python (`tests/test_bernstein.py`, pytest): imports of all new names; `real_roots_bernstein`
values and `certified`; `bernstein_coeffs().b` is a length-(n+1) ndarray; `ValueError` above
degree 32; `solve_for_x` agrees with `real_roots`.

CI: `pyproject.toml` gains
```toml
[tool.cibuildwheel]
test-requires = ["pytest", "numpy"]
test-command = "pytest {project}/tests"
```
so `build_wheels.yml` tests every built wheel (macOS universal2 is tested on the runner's
native arch only).

Benchmark: `bernstein_root_speed_test` in `src/speed_tests.cpp` timing the 26 × degree-16
`solve_for_x` case against eigen and `real_roots2`; not pass/fail; numbers reported in the PR.
