#ifndef CHEBTOOLS_BERNSTEIN_H
#define CHEBTOOLS_BERNSTEIN_H

#include "Eigen/Dense"
#include <vector>

namespace ChebTools {

class ChebyshevExpansion;

/**
Certified isolation of the real roots of a Chebyshev expansion in its domain.

The coefficients are converted to the Bernstein basis on [-1,1]. The number of roots is bounded by
the number of sign changes of the Bernstein coefficients (Descartes' rule), so an interval with no sign
changes has no root, and one with a single sign change has exactly one. Other intervals are subdivided
with de Casteljau's algorithm. Bounds on the rounding error are carried along, and a coefficient smaller
than its bound has unknown sign.
*/
namespace bernstein {

/// The largest degree for which the conversion is available; its entries grow quickly with degree
constexpr int max_degree = 32;

/// The matrix M for which b = M*c, where c are Chebyshev coefficients and b Bernstein coefficients on [-1,1]
/// Throws std::invalid_argument if degree is not in [0, max_degree]
const Eigen::MatrixXd& conversion_matrix(int degree);

/// The Bernstein form of an expansion on [-1,1]
struct BernsteinData {
    Eigen::VectorXd b;         ///< Bernstein coefficients
    Eigen::VectorXd tol;       ///< Error bounds: if |b_j| <= tol_j, the sign of b_j is unknown
    double bmin = 0, bmax = 0; ///< Minimum and maximum of b; they enclose the expansion on its domain
};
/// Convert Chebyshev coefficients; usertol is an absolute tolerance added to the rounding error bounds
BernsteinData to_bernstein(const Eigen::VectorXd& cheb_coeffs, double usertol = 0);

/// A root, and an interval that contains it
struct Root {
    double x;
    /// True if the root is proven to be the only one in [xlo, xhi]. For a root at an end of the domain it
    /// means that the value there is zero to within rounding, and that there is no other root in [xlo, xhi].
    bool certified;
    double xlo, xhi;
};

struct IsolateOptions {
    int depth_unknown = 12;  ///< Subdivision depth at which to give up if some signs are unknown
    int depth_max = 50;      ///< Subdivision depth at which to give up in any case
    int node_budget = 2000;  ///< Number of intervals after which no more subdivisions are made
};

/// The real roots of f - y, in ascending order, in coordinates scaled to [-1,1]
/// A constant expansion has no roots
std::vector<Root> isolate_roots(const ChebyshevExpansion& f, const BernsteinData& data, double y = 0, const IsolateOptions& opts = {});

/// If false, f - y certainly has no root in the domain. No subdivision is done.
bool may_have_roots(const BernsteinData& data, double y = 0);

/**
The real roots of f - y in [f.xmin(), f.xmax()], in ascending order.

If any root is not certified, or the degree is larger than max_degree, the roots are those from
ChebyshevExpansion::real_roots, plus any root at an end of the domain that it misses.

\param data The output of to_bernstein for f, or nullptr to do the conversion here
*/
std::vector<double> real_roots_with_fallback(const ChebyshevExpansion& f, double y = 0, const BernsteinData* data = nullptr);

}  // namespace bernstein
}  // namespace ChebTools
#endif
