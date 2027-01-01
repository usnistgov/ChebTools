#ifndef CHEBTOOLS_SIMD_H
#define CHEBTOOLS_SIMD_H

#include <cstddef>
#include <string>

namespace ChebTools {

/**
Kernels that treat many points at once, with the instruction set selected when the program runs.

Only plain pointers are passed, so no Eigen type is used in code that is compiled for another instruction
set than the rest of the library. The result for a point does not depend on the other points in the call,
but the last digits can depend on the instruction set.
*/
namespace simd {

enum class Level {
    baseline = 0,  ///< What every CPU of this architecture has: SSE2 or NEON, or else no vectorization
    avx2 = 1,      ///< AVX2 and FMA
    avx512 = 2     ///< AVX-512F
};

/// The best level that both this build and this CPU support
Level best_level();
/// The level in use; initially best_level()
Level get_level();
/// Change the level in use, for testing. Throws std::invalid_argument if this build or CPU does not support it
void set_level(Level level);
/// "baseline", "avx2" or "avx512"
std::string to_string(Level level);

/**
Evaluate a Chebyshev expansion with Clenshaw's method
\param c The degree+1 coefficients, in increasing order
\param xmin The value of x that is scaled to -1
\param xmax The value of x that is scaled to 1
\param x The n points
\param y The n values of the expansion (output); can be the same array as x
*/
void evaluate(const double* c, int degree, double xmin, double xmax, const double* x, double* y, std::size_t n);

/**
Solve f(z) = y for many values of y, with Newton's method safeguarded by bisection. All z are scaled to [-1,1].
\param c The degree+1 coefficients of f, in increasing order; degree must be at least 1
\param dc The degree coefficients of df/dz, in increasing order
\param y The n values of y
\param zneg n points at which f(z)-y is negative, or zero
\param zpos n points at which f(z)-y is positive, or zero
\param z On input, n initial guesses between zneg and zpos; on output, the solutions
*/
void solve(const double* c, const double* dc, int degree, const double* y, const double* zneg, const double* zpos, double* z, std::size_t n);

}  // namespace simd
}  // namespace ChebTools
#endif
