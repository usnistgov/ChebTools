#include "ChebTools/ChebTools.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ChebTools {
namespace bernstein {

namespace {

constexpr double eps = std::numeric_limits<double>::epsilon();

/// Where intervals are split. Not the middle, so that symmetric roots are not at the end of an interval.
/// It is a multiple of 1/128, so 1-t_split is exact too.
constexpr double t_split = 63.0/128.0;

using Coeffs = std::array<double, max_degree + 1>;

/// An interval [a, b], with the Bernstein coefficients of f - y on it, and their error bounds
struct Node {
    Coeffs w, tol;
    double a, b;
    int depth;
};

/// Pascal's triangle up to row 2*max_degree; the largest entry is 1.8e18, which fits in 64 bits
struct Binomials {
    std::array<std::array<std::int64_t, 2*max_degree + 1>, 2*max_degree + 1> C{};
    Binomials() {
        for (int n = 0; n <= 2*max_degree; ++n) {
            C[n][0] = 1;
            for (int k = 1; k <= n; ++k) { C[n][k] = C[n - 1][k - 1] + C[n - 1][k]; }
        }
    }
};

/**
In the Bernstein basis of degree k, the coefficients of T_k are (-1)^(k-i)*C(2k,2i)/C(k,i). Raising the
degree from k to n gives
    M_jk = sum_i (-1)^(k-i) * C(2k,2i) * C(n-k,j-i) / C(n,j)
All sums are exact in 64-bit integers for n <= 32, so the only rounding is in the final division.
*/
std::array<Eigen::MatrixXd, max_degree + 1> build_conversion_matrices() {
    const Binomials binomials;
    const auto& C = binomials.C;
    std::array<Eigen::MatrixXd, max_degree + 1> matrices;
    for (int n = 0; n <= max_degree; ++n) {
        matrices[n].resize(n + 1, n + 1);
        for (int k = 0; k <= n; ++k) {
            for (int j = 0; j <= n; ++j) {
                std::int64_t sum = 0;
                for (int i = std::max(0, j - (n - k)); i <= std::min(j, k); ++i) {
                    const std::int64_t term = C[2*k][2*i]*C[n - k][j - i];
                    sum += ((k - i) % 2 == 0) ? term : -term;
                }
                matrices[n](j, k) = static_cast<double>(sum)/static_cast<double>(C[n][j]);
            }
        }
    }
    return matrices;
}

/// The signs of a set of coefficients
struct Signs {
    int unknown = 0;  ///< How many coefficients have unknown sign
    int changes = 0;  ///< Sign changes, ignoring the coefficients of unknown sign
};

/// \param w Callable that returns the i-th coefficient
/// \param tol Callable that returns the error bound of the i-th coefficient
template <typename W, typename Tol>
Signs count_signs(int n, const W& w, const Tol& tol) {
    Signs s;
    int last = 0;
    for (int i = 0; i <= n; ++i) {
        const double wi = w(i);
        if (!(std::abs(wi) > tol(i))) { ++s.unknown; continue; }
        const int sign = (wi > 0) ? 1 : -1;
        if (last != 0 && sign != last) { ++s.changes; }
        last = sign;
    }
    return s;
}

/// Error bounds of b_j - y: those of b_j, plus the rounding in the subtraction
double shifted_tol(const BernsteinData& data, int j, double y) { return data.tol[j] + eps*std::abs(y); }

/// The root of f - y in [a, b] in scaled coordinates, where its sign is different at the ends
double refine(const ChebyshevExpansion& f, double y, double a, double b) {
    double fa = f.y_Clenshaw_xscaled(a) - y, fb = f.y_Clenshaw_xscaled(b) - y;
    // Within rounding of an end of the interval, the computed signs might not be different
    if (fa == 0 || fb == 0 || (fa > 0) == (fb > 0)) {
        return (std::abs(fa) < std::abs(fb)) ? a : b;
    }
    double best = (std::abs(fa) < std::abs(fb)) ? a : b, fbest = std::min(std::abs(fa), std::abs(fb));
    constexpr double xtol = 4*eps;
    double width_check = b - a;
    // False position with the Illinois modification, and bisection if that is slow
    int side = 0;
    for (int iter = 1; iter <= 200 && b - a > xtol; ++iter) {
        double x = b - fb*(b - a)/(fb - fa);
        if (iter % 4 == 0) {
            if (b - a > 0.5*width_check) { x = 0.5*(a + b); }
            width_check = b - a;
        }
        // Stay away from the ends, so that the interval shrinks from both sides once x has converged
        x = std::min(std::max(x, a + 0.5*xtol), b - 0.5*xtol);
        const double fx = f.y_Clenshaw_xscaled(x) - y;
        if (std::abs(fx) < fbest) { fbest = std::abs(fx); best = x; }
        if (fx == 0) { break; }
        if ((fx > 0) == (fb > 0)) {
            b = x; fb = fx;
            if (side == 1) { fa *= 0.5; }
            side = 1;
        }
        else {
            a = x; fa = fx;
            if (side == -1) { fb *= 0.5; }
            side = -1;
        }
    }
    return best;
}

/// The best estimate of a root in an interval where the signs are not conclusive
Root uncertified_root(const ChebyshevExpansion& f, double y, const Node& node, int n) {
    const bool left_is_zero = !(std::abs(node.w[0]) > node.tol[0]), right_is_zero = !(std::abs(node.w[n]) > node.tol[n]);
    double x = 0.5*(node.a + node.b);  // perhaps a root of even multiplicity
    if (left_is_zero) { x = node.a; }
    else if (right_is_zero) { x = node.b; }
    else if ((node.w[0] > 0) != (node.w[n] > 0)) { x = refine(f, y, node.a, node.b); }
    return Root{ x, false, node.a, node.b };
}

/// de Casteljau's algorithm; node becomes its left part, and the right part is returned
Node split(Node& node, int n) {
    constexpr double t = t_split, s = 1 - t_split;
    Node right;
    Coeffs w = node.w, tol = node.tol;
    right.w[n] = w[n]; right.tol[n] = tol[n];
    for (int r = 1; r <= n; ++r) {
        for (int j = 0; j <= n - r; ++j) {
            tol[j] = s*tol[j] + t*tol[j + 1] + eps*(s*std::abs(w[j]) + t*std::abs(w[j + 1]));
            w[j] = s*w[j] + t*w[j + 1];
        }
        node.w[r] = w[0]; node.tol[r] = tol[0];
        right.w[n - r] = w[n - r]; right.tol[n - r] = tol[n - r];
    }
    const double mid = node.a + t*(node.b - node.a);
    right.a = mid; right.b = node.b;
    node.b = mid;
    right.depth = ++node.depth;
    return right;
}

/// From [-1,1] to [xmin,xmax], exactly at the ends
double to_x(const ChebyshevExpansion& f, double xscaled) {
    if (xscaled == -1) { return f.xmin(); }
    if (xscaled == 1) { return f.xmax(); }
    return f.unscale_x(xscaled);
}

}  // namespace

const Eigen::MatrixXd& conversion_matrix(int degree) {
    if (degree < 0 || degree > max_degree) {
        throw std::invalid_argument("The degree for conversion to the Bernstein basis must be in [0, " + std::to_string(max_degree) + "]; it is " + std::to_string(degree));
    }
    static const auto matrices = build_conversion_matrices();
    return matrices[degree];
}

BernsteinData to_bernstein(const Eigen::VectorXd& cheb_coeffs, double usertol) {
    const int n = static_cast<int>(cheb_coeffs.size()) - 1;
    const Eigen::MatrixXd& M = conversion_matrix(n);
    BernsteinData data;
    data.b = M*cheb_coeffs;
    data.tol = (eps*(n + 2)*(M.cwiseAbs()*cheb_coeffs.cwiseAbs())).array() + usertol;
    data.bmin = data.b.minCoeff();
    data.bmax = data.b.maxCoeff();
    return data;
}

bool may_have_roots(const BernsteinData& data, double y) {
    const Signs s = count_signs(static_cast<int>(data.b.size()) - 1, [&](int j) { return data.b[j] - y; }, [&](int j) { return shifted_tol(data, j, y); });
    return s.unknown > 0 || s.changes > 0;
}

std::vector<Root> isolate_roots(const ChebyshevExpansion& f, const BernsteinData& data, double y, const IsolateOptions& opts) {
    const int n = static_cast<int>(data.b.size()) - 1;
    if (n > max_degree || data.b.size() != f.coef().size() || data.tol.size() != data.b.size()) {
        throw std::invalid_argument("The Bernstein coefficients do not belong to this expansion");
    }
    std::vector<Root> roots;
    if (n < 1 || !may_have_roots(data, y) || !std::isfinite(y) || !data.b.allFinite()) { return roots; }

    std::vector<Node> stack(1);
    for (int j = 0; j <= n; ++j) {
        stack[0].w[j] = data.b[j] - y;
        stack[0].tol[j] = shifted_tol(data, j, y);
    }
    stack[0].a = -1; stack[0].b = 1; stack[0].depth = 0;

    int nodes = 0;
    while (!stack.empty()) {
        Node& node = stack.back();
        ++nodes;
        const Signs s = count_signs(n, [&](int j) { return node.w[j]; }, [&](int j) { return node.tol[j]; });
        if (s.unknown == 0 && s.changes == 0) {
            stack.pop_back();
            continue;
        }
        if (s.unknown == 0 && s.changes == 1) {
            roots.push_back(Root{ refine(f, y, node.a, node.b), true, node.a, node.b });
            stack.pop_back();
            continue;
        }
        // Is the only unknown sign that of the value at an end of the domain?
        const bool zero_at_left = s.unknown == 1 && node.a == -1 && !(std::abs(node.w[0]) > node.tol[0]);
        const bool zero_at_right = s.unknown == 1 && node.b == 1 && !(std::abs(node.w[n]) > node.tol[n]);
        const bool zero_at_end = zero_at_left || zero_at_right;
        if (zero_at_end && s.changes == 0) {
            // All the other coefficients have the same sign, so the only root, to within rounding, is at that end
            roots.push_back(Root{ zero_at_left ? -1.0 : 1.0, true, node.a, node.b });
            stack.pop_back();
            continue;
        }
        // Subdivision does not change the value at an end, so that one does not count for depth_unknown.
        // If all signs are unknown, f - y is zero to within rounding in the entire interval.
        if (s.unknown == n + 1 || (s.unknown > 0 && !zero_at_end && node.depth >= opts.depth_unknown) || node.depth >= opts.depth_max || nodes >= opts.node_budget) {
            roots.push_back(uncertified_root(f, y, node, n));
            stack.pop_back();
            continue;
        }
        // The left part goes on top of the stack, so the roots are found in ascending order
        Node left = node;
        node = split(left, n);
        stack.push_back(left);
    }
    return roots;
}

std::vector<double> real_roots_with_fallback(const ChebyshevExpansion& f, double y, const BernsteinData* data) {
    const auto n = f.coef().size() - 1;
    std::vector<double> x;
    if (n < 1) { return x; }
    std::vector<Root> roots;
    if (n <= max_degree) {
        roots = (data != nullptr) ? isolate_roots(f, *data, y) : isolate_roots(f, to_bernstein(f.coef()), y);
        if (std::all_of(roots.begin(), roots.end(), [](const Root& r) { return r.certified; })) {
            for (const auto& r : roots) { x.push_back(to_x(f, r.x)); }
            return x;
        }
    }
    x = (f - y).real_roots(true);
    // real_roots misses a root at an end of the domain if rounding puts the eigenvalue outside
    for (const auto& r : roots) {
        if (std::abs(r.x) != 1) { continue; }
        const double xend = to_x(f, r.x), close = 1e-6*(f.xmax() - f.xmin());
        if (std::none_of(x.begin(), x.end(), [&](double xi) { return std::abs(xi - xend) < close; })) { x.push_back(xend); }
    }
    std::sort(x.begin(), x.end());
    return x;
}

}  // namespace bernstein

bernstein::BernsteinData ChebyshevExpansion::bernstein_coeffs() const {
    return bernstein::to_bernstein(m_c);
}

std::vector<bernstein::Root> ChebyshevExpansion::real_roots_bernstein(double tol) const {
    auto roots = bernstein::isolate_roots(*this, bernstein::to_bernstein(m_c, tol));
    for (auto& r : roots) {
        r.x = bernstein::to_x(*this, r.x);
        r.xlo = bernstein::to_x(*this, r.xlo);
        r.xhi = bernstein::to_x(*this, r.xhi);
    }
    return roots;
}

bool ChebyshevExpansion::may_have_roots_bernstein(double tol) const {
    return bernstein::may_have_roots(bernstein::to_bernstein(m_c, tol));
}

}  // namespace ChebTools
