// The kernels, written for a vector type Vec and its Mask. This file is included once for each instruction set by
// simd.cpp, in a different namespace each time, so there is no include guard. CHEBTOOLS_TARGET is the attribute that
// enables the instruction set. A lambda would not inherit it, so there are none here.
//
// Several vectors are treated together, to keep the floating-point units busy in spite of the latency. Their states
// are in nested structs rather than in arrays, because GCC does not keep the arrays in registers.

/// Clenshaw's method for one vector of points
struct Evaluator {
    Vec z, z2, u1, u2;
    CHEBTOOLS_INLINE void init(const double* x, Vec sum, Vec width, Vec clast) {
        const Vec xi = Vec::load(x);
        z = div(sub(add(xi, xi), sum), width);
        z2 = add(z, z);
        u1 = clast;
        u2 = Vec::set(0.0);
    }
    CHEBTOOLS_INLINE void step(Vec ck) {
        const Vec u = muladd(z2, u1, sub(ck, u2));
        u2 = u1;
        u1 = u;
    }
    CHEBTOOLS_INLINE void finish(Vec c0, double* y) const { muladd(z, u1, sub(c0, u2)).store(y); }
};

/// U vectors of points
template <int U>
struct Evaluators {
    Evaluator first;
    Evaluators<U - 1> rest;
    CHEBTOOLS_INLINE void init(const double* x, Vec sum, Vec width, Vec clast) { first.init(x, sum, width, clast); rest.init(x + Vec::size, sum, width, clast); }
    CHEBTOOLS_INLINE void step(Vec ck) { first.step(ck); rest.step(ck); }
    CHEBTOOLS_INLINE void finish(Vec c0, double* y) const { first.finish(c0, y); rest.finish(c0, y + Vec::size); }
};
template <>
struct Evaluators<0> {
    CHEBTOOLS_INLINE void init(const double*, Vec, Vec, Vec) {}
    CHEBTOOLS_INLINE void step(Vec) {}
    CHEBTOOLS_INLINE void finish(Vec, double*) const {}
};

template <int U>
CHEBTOOLS_TARGET static void evaluate_block(const double* c, int degree, double xmin, double xmax, const double* x, double* y) {
    Evaluators<U> e;
    e.init(x, Vec::set(xmax + xmin), Vec::set(xmax - xmin), Vec::set(c[degree]));
    for (int k = degree - 1; k >= 1; --k) { e.step(Vec::set(c[k])); }
    e.finish(Vec::set(c[0]), y);
}

CHEBTOOLS_TARGET static void evaluate(const double* c, int degree, double xmin, double xmax, const double* x, double* y, std::size_t n) {
    constexpr std::size_t W = Vec::size, B = W*Vec::eval_unroll;
    std::size_t i = 0;
    for (; i + B <= n; i += B) { evaluate_block<Vec::eval_unroll>(c, degree, xmin, xmax, x + i, y + i); }
    for (; i + W <= n; i += W) { evaluate_block<1>(c, degree, xmin, xmax, x + i, y + i); }
    if (i < n) {
        // Fill up the last vector, so that the arithmetic is the same for all points
        double xpad[W], ypad[W];
        for (std::size_t j = 0; j < W; ++j) { xpad[j] = x[(i + j < n) ? i + j : n - 1]; }
        evaluate_block<1>(c, degree, xmin, xmax, xpad, ypad);
        for (std::size_t j = 0; i + j < n; ++j) { y[i + j] = ypad[j]; }
    }
}

/// Newton's method, safeguarded by bisection, for one vector of values of y
struct Solver {
    Vec y, zneg, zpos, z;
    Vec step, newton_step;   // the sizes of the previous step; newton_step is zero if it was a bisection
    Mask done;
    Vec z2, f1, f2, g1, g2;  // for Clenshaw's method, for the function and its derivative

    CHEBTOOLS_INLINE void init(const double* yy, const double* zzneg, const double* zzpos, const double* zz) {
        y = Vec::load(yy);
        zneg = Vec::load(zzneg);
        zpos = Vec::load(zzpos);
        z = Vec::load(zz);
        step = abs(sub(zpos, zneg));
        newton_step = Vec::set(0.0);
        done = less(newton_step, newton_step);
    }
    CHEBTOOLS_INLINE void start(Vec clast) {
        z2 = add(z, z);
        f1 = clast;
        // The derivative is of one degree less, so its first step gives the last coefficient
        f2 = g1 = g2 = Vec::set(0.0);
    }
    CHEBTOOLS_INLINE void recur(Vec ck, Vec dk) {
        const Vec f = muladd(z2, f1, sub(ck, f2)), g = muladd(z2, g1, sub(dk, g2));
        f2 = f1; f1 = f;
        g2 = g1; g1 = g;
    }
    /// Take a step. Returns true if all solutions are found
    CHEBTOOLS_INLINE bool update(Vec c0, Vec d0, Vec fnoise) {
        constexpr double eps = std::numeric_limits<double>::epsilon();
        const Vec zero = Vec::set(0.0), half = Vec::set(0.5);
        const Vec f = sub(muladd(z, f1, sub(c0, f2)), y), g = muladd(z, g1, sub(d0, g2));
        zneg = select(less(f, zero), z, zneg);
        zpos = select(less(zero, f), z, zpos);
        // Use the step of Newton's method if it stays in the bracket and the steps get smaller, and else bisect.
        // If the derivative is zero, the comparisons with the non-finite values are false
        Vec znew = sub(z, div(f, g));
        const Mask newton = both(less_equal(mul(sub(znew, zneg), sub(znew, zpos)), zero), less_equal(abs(sub(znew, z)), mul(half, step)));
        znew = select(newton, znew, mul(half, add(zneg, zpos)));
        znew = select(less_equal(abs(f), zero), z, znew);
        const Vec d = abs(sub(znew, z));
        // Done if the step is negligible, or f is within its rounding error, or the next step will be negligible.
        // The latter is estimated from the last two steps, as d*(d/newton_step)^2
        const Mask negligible_next = both(newton, less_equal(mul(d, mul(d, d)), mul(Vec::set(eps), mul(newton_step, newton_step))));
        const Mask converged = either(less_equal(d, Vec::set(4*eps)), either(both(newton, less_equal(abs(f), fnoise)), negligible_next));
        // Do not change a solution after it is found, so that it does not depend on the other ones
        z = select(done, z, znew);
        done = either(done, converged);
        step = d;
        newton_step = select(newton, d, zero);
        return all(done);
    }
};

/// U vectors of values of y
template <int U>
struct Solvers {
    Solver first;
    Solvers<U - 1> rest;
    CHEBTOOLS_INLINE void init(const double* y, const double* zneg, const double* zpos, const double* z) {
        first.init(y, zneg, zpos, z);
        rest.init(y + Vec::size, zneg + Vec::size, zpos + Vec::size, z + Vec::size);
    }
    CHEBTOOLS_INLINE void start(Vec clast) { first.start(clast); rest.start(clast); }
    CHEBTOOLS_INLINE void recur(Vec ck, Vec dk) { first.recur(ck, dk); rest.recur(ck, dk); }
    CHEBTOOLS_INLINE bool update(Vec c0, Vec d0, Vec fnoise) {
        const bool a = first.update(c0, d0, fnoise), b = rest.update(c0, d0, fnoise);
        return a && b;
    }
    CHEBTOOLS_INLINE void store(double* z) const { first.z.store(z); rest.store(z + Vec::size); }
};
template <>
struct Solvers<0> {
    CHEBTOOLS_INLINE void init(const double*, const double*, const double*, const double*) {}
    CHEBTOOLS_INLINE void start(Vec) {}
    CHEBTOOLS_INLINE void recur(Vec, Vec) {}
    CHEBTOOLS_INLINE bool update(Vec, Vec, Vec) { return true; }
    CHEBTOOLS_INLINE void store(double*) const {}
};

/// See solve in simd.h; fnoise is the rounding error of the function
template <int U>
CHEBTOOLS_TARGET static void solve_block(const double* c, const double* dc, int degree, double fnoise, const double* y, const double* zneg, const double* zpos, double* z) {
    Solvers<U> s;
    s.init(y, zneg, zpos, z);
    // Far more iterations than needed: after 60 bisections the interval has no width
    for (int iter = 0; iter < 150; ++iter) {
        s.start(Vec::set(c[degree]));
        for (int k = degree - 1; k >= 1; --k) { s.recur(Vec::set(c[k]), Vec::set(dc[k])); }
        if (s.update(Vec::set(c[0]), Vec::set(dc[0]), Vec::set(fnoise))) { break; }
    }
    s.store(z);
}

CHEBTOOLS_TARGET static void solve(const double* c, const double* dc, int degree, const double* y, const double* zneg, const double* zpos, double* z, std::size_t n) {
    double fnoise = 0;
    for (int k = 0; k <= degree; ++k) { fnoise += std::abs(c[k]); }
    fnoise *= std::numeric_limits<double>::epsilon();

    constexpr std::size_t W = Vec::size, B = W*Vec::solve_unroll;
    std::size_t i = 0;
    for (; i + B <= n; i += B) { solve_block<Vec::solve_unroll>(c, dc, degree, fnoise, y + i, zneg + i, zpos + i, z + i); }
    for (; i < n; i += W) {
        double ypad[W], negpad[W], pospad[W], zpad[W];
        for (std::size_t j = 0; j < W; ++j) {
            const std::size_t from = (i + j < n) ? i + j : n - 1;
            ypad[j] = y[from]; negpad[j] = zneg[from]; pospad[j] = zpos[from]; zpad[j] = z[from];
        }
        solve_block<1>(c, dc, degree, fnoise, ypad, negpad, pospad, zpad);
        for (std::size_t j = 0; j < W && i + j < n; ++j) { z[i + j] = zpad[j]; }
    }
}
