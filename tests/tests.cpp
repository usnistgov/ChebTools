#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
using Catch::Approx;
#include <algorithm>
#include <functional>
#include <iostream>

#include "ChebTools/ChebTools.h"

/*
From numpy:
----------
from numpy.polynomial.chebyshev import Chebyshev
c = Chebyshev([1,2,3,4])
print c.coef
print c.deriv(1).coef
print c.deriv(2).coef
print c.deriv(3).coef
*/
TEST_CASE("Expansion derivatives (3rd order)", "")
{
    Eigen::Vector4d c;
    c << 1, 2, 3, 4;

    auto ce = ChebTools::ChebyshevExpansion(c, -1, 1);
    SECTION("first derivative") {
        Eigen::Vector3d c_expected; c_expected << 14,12,24;
        auto d1 = ce.deriv(1);
        auto d1c = d1.coef();
        auto err = std::abs((c_expected - d1c).sum());
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
    SECTION("second derivative") {
        Eigen::Vector2d c_expected; c_expected << 12, 96;
        auto d2 = ce.deriv(2);
        auto d2c = d2.coef();
        auto err = std::abs((c_expected - d2c).sum());
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
    SECTION("third derivative") {
        Eigen::VectorXd c_expected(1); c_expected << 96;
        auto d3 = ce.deriv(3);
        auto d3c = d3.coef();
        auto err = std::abs((c_expected - d3c).sum());
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
}

/*
From numpy:
----------
from numpy.polynomial.chebyshev import Chebyshev
c = Chebyshev([1,2,3,4,5])
print c.coef
print c.deriv(1).coef
print c.deriv(2).coef
print c.deriv(3).coef
print c.deriv(4).coef
*/
TEST_CASE("Expansion derivatives (4th order)", "")
{
    Eigen::VectorXd c(5);
    c << 1, 2, 3, 4, 5;

    auto ce = ChebTools::ChebyshevExpansion(c, -1, 1);
    SECTION("first derivative") {
        Eigen::Vector4d c_expected; c_expected << 14, 52, 24, 40;
        auto d1c = ce.deriv(1).coef();
        auto err = std::abs((c_expected - d1c).sum());
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
    SECTION("second derivative") {
        Eigen::Vector3d c_expected; c_expected << 172, 96, 240;
        auto d2c = ce.deriv(2).coef();
        auto err = std::abs((c_expected - d2c).sum());
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
    SECTION("third derivative") {
        Eigen::Vector2d c_expected; c_expected << 96, 960;
        auto d3c = ce.deriv(3).coef();
        auto err = std::abs((c_expected - d3c).sum());
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
    SECTION("fourth derivative") {
        Eigen::VectorXd c_expected(1); c_expected << 960;
        auto d4c = ce.deriv(4).coef();
        auto err = std::abs((c_expected - d4c).sum());
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
}

TEST_CASE("Expansion from single monomial term", "")
{
    // From Mason and Handscomb, Chebyshev Polynomials, p. 23
    auto ce = ChebTools::ChebyshevExpansion::from_powxn(4, -1, 1);
    SECTION("Check coefficients",""){
        Eigen::VectorXd c_expected(5); c_expected << 3.0/8.0, 0, 0.5, 0, 1.0/8.0;
        auto err = std::abs((c_expected - ce.coef()).sum());
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
    SECTION("Check calculated value",""){
        auto err = std::abs(pow(3.0, 4.0) - ce.y_Clenshaw(3.0));
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
}

TEST_CASE("Roots of monotonic expansion", "")
{
    for (auto sign : { 1,-1 }) {
        auto ce = ChebTools::ChebyshevExpansion::factory(20, [sign](double x) {return sign*exp(x); }, -1, 1);
        auto y = sign*2.3;
        auto exact = log(sign*y);
        auto soln = ce.monotonic_solvex(y);

        auto err = std::abs(exact - soln);
        CAPTURE(ce.xmin());
        CAPTURE(ce.xmax());
        CAPTURE(sign);
        CAPTURE(err);
        CHECK(err < 1e-13);
    }
    for (auto sign : { 1,-1 }) {
        auto ce = ChebTools::ChebyshevExpansion::factory(20, [sign](double x) {return sign * exp(x); }, 0.725, 3.7854367894535964378);
        auto y = sign * 2.3;
        auto exact = log(sign * y);
        auto soln = ce.monotonic_solvex(y);

        auto err = std::abs(exact - soln);
        CAPTURE(ce.xmin());
        CAPTURE(ce.xmax());
        CAPTURE(sign);
        CAPTURE(err);
        CHECK(err < 1e-13);
    }
}

TEST_CASE("Expansion from polynomial", "")
{
    Eigen::VectorXd c_poly(4); c_poly << 0, 1, 2, 3;
    Eigen::VectorXd c_expected(4); c_expected << 1.0, 3.25, 1.0, 0.75;

    // From https ://docs.scipy.org/doc/numpy/reference/generated/numpy.polynomial.chebyshev.poly2cheb.html
    auto ce = ChebTools::ChebyshevExpansion::from_polynomial(c_poly, -1, 1);

    auto err = std::abs((c_expected - ce.coef()).sum());
    CAPTURE(err);
    CHECK(err < 1e-13);
}
/*
From numpy:
----------
from numpy.polynomial.chebyshev import Chebyshev
c1 = Chebyshev([1,2,3,4])
c2 = Chebyshev([0.1,0.2,0.3])
print (c1*c2).coef.tolist()
*/
TEST_CASE("Product of expansions", "")
{
    Eigen::VectorXd c1(4); c1 << 1, 2, 3, 4;
    Eigen::VectorXd c2(3); c2 << 0.1, 0.2, 0.3;
    Eigen::VectorXd c_expected(6); c_expected << 0.7499999999999999, 1.6, 1.2000000000000002, 1.0, 0.85, 0.6;

    auto C1 = ChebTools::ChebyshevExpansion(c1);
    auto C2 = ChebTools::ChebyshevExpansion(c2);

    auto err = std::abs((c_expected - (C1*C2).coef()).sum());
    CAPTURE(err);
    CHECK(err < 1e-14);
}
TEST_CASE("Expansion times x", "")
{
    Eigen::VectorXd c1(7); c1 << 1, 2, 3, 4, 5, 6, 7;
    SECTION("default range"){
        auto x = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return x; }, -1, 1);
        auto C = ChebTools::ChebyshevExpansion(c1, -1, 1);
        auto xCcoeffs = (x*C).coef();
        auto times_x_coeffs = C.times_x().coef();
        auto err = (times_x_coeffs.array() - xCcoeffs.array()).cwiseAbs().sum();
        CAPTURE(xCcoeffs);
        CAPTURE(times_x_coeffs);
        CAPTURE(err);
        CHECK(err < 1e-12);
    }
    SECTION("non-default range") {
        double xmin = -0.3, xmax = 4.4;
        auto x = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return x; }, xmin, xmax);
        auto C = ChebTools::ChebyshevExpansion(c1, xmin, xmax);
        auto xCcoeffs = (x*C).coef();
        auto times_x_coeffs = C.times_x().coef();
        auto err = (times_x_coeffs.array() - xCcoeffs.array()).cwiseAbs().sum();
        CAPTURE(xCcoeffs);
        CAPTURE(times_x_coeffs);
        CAPTURE(err);
        CHECK(err < 1e-12);
    }
    SECTION("default range") {
        auto x61 = ChebTools::ChebyshevExpansion::from_powxn(5,-1,1).times_x();
        auto x62 = ChebTools::ChebyshevExpansion::from_powxn(6,-1, 1);
        auto err = (x61.coef().array() - x62.coef().array()).cwiseAbs().sum();
        CAPTURE(err);
        CHECK(err < 1e-12);
    }
    SECTION("default range; inplace") {
        auto x = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return x; }, -1, 1);
        auto C = ChebTools::ChebyshevExpansion(c1, -1, 1);
        auto xC2 = ChebTools::ChebyshevExpansion(c1, -1, 1);
        xC2.times_x_inplace();
        auto xCcoeffs = (x*C).coef();
        auto xC2_coeffs = xC2.coef();
        auto err = (xC2_coeffs.array() - xCcoeffs.array()).cwiseAbs().sum();
        CAPTURE(xCcoeffs);
        CAPTURE(xC2_coeffs);
        CAPTURE(err);
        CHECK(err < 1e-12);
    }
    SECTION("non-default range; inplace") {
        auto x = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return x; }, -2, 3.4);
        auto C = ChebTools::ChebyshevExpansion(c1, -2, 3.4);
        auto xC2 = ChebTools::ChebyshevExpansion(c1, -2, 3.4);
        xC2.times_x_inplace();
        auto xCcoeffs = (x*C).coef();
        auto xC2_coeffs = xC2.coef();
        auto err = (xC2_coeffs.array() - xCcoeffs.array()).cwiseAbs().sum();
        CAPTURE(xCcoeffs);
        CAPTURE(xC2_coeffs);
        CAPTURE(err);
        CHECK(err < 1e-12);
    }
}
TEST_CASE("Transform y=x^3 by sin(y) to be y=sin(x^3)", "")
{
    auto C1 = ChebTools::ChebyshevExpansion::factory(30, [](double x) { return x*x*x; }, -2, 3.4);
    std::function<Eigen::ArrayXd(const Eigen::ArrayXd &)> _sinf = [](const Eigen::ArrayXd &y){ return y.sin(); };
    auto C2 = C1.apply(_sinf);
    double y_expected = sin(0.7*0.7*0.7);
    double y = C2.y(0.7);
    
    auto err = std::abs((y_expected - y)/y);
    CAPTURE(err);
    CHECK(err < 1e-13);
}

TEST_CASE("Integrate y=exp(x)", "")
{
    SECTION("Default range foe") {
        auto C1 = ChebTools::ChebyshevExpansion::factory(100, [](double x) { return exp(x); }, -1, 1);
        auto C2 = C1.integrate();
        // Indefinite integrals are equal up to an additive constant, so compare differnces to cancel the additive constant
        double y_expected = exp(0.7) - exp(-1);
        double y = C2.y(0.7)- C2.y(-1);
        double diff = y_expected - y;
        auto err = std::abs((y_expected - y) / y);
        CAPTURE(err);
        CHECK(err < 1e-15);
    }

    SECTION("Non-default range for cos") {
        auto C1 = ChebTools::ChebyshevExpansion::factory(100, [](double x) { return cos(x); }, -4, 13);
        auto C2 = C1.integrate();
        double y_expected = sin(0.7)-sin(-1);
        double y = C2.y(0.7)-C2.y(-1);
        double diff = y_expected - y;
        auto err = std::abs(diff / y);
        CAPTURE(err);
        CHECK(err < 1e-14);
    }
}

TEST_CASE("Integrate f(x) with collection", "")
{
    SECTION("Default range for exponential function") {
        using namespace ChebTools;
        using Container = std::vector<ChebyshevExpansion>;
        auto C1 = ChebyshevExpansion::dyadic_splitting<Container>(18, [](double x) { return exp(x); }, -1, 1, 3, 1e-10, 8);
        auto C2 = ChebyshevCollection(C1);
        double appro = C2.integrate(-0.3, 0.7);
        double exact = exp(0.7) - exp(-0.3);
        auto err = std::abs((appro - exact) / exact);
        CAPTURE(err);
        CHECK(err < 1e-15);
    }

    SECTION("Non-default range for cos") {
        using namespace ChebTools;
        using Container = std::vector<ChebyshevExpansion>;
        auto C1 = ChebyshevExpansion::dyadic_splitting<Container>(18, [](double x) { return cos(x); }, -10, 10, 3, 1e-10, 8);
        auto C2 = ChebyshevCollection(C1);
        auto appro = C2.integrate(-0.9, 0.7);
        auto exact = sin(0.7) - sin(-0.9);
        auto err = std::abs((appro - exact) / exact);
        CAPTURE(err);
        CHECK(err < 1e-15);
    }
}

TEST_CASE("Inverse functions with collection", "")
{
    SECTION("Check sin function inversion") {
        using namespace ChebTools;
        using Container = std::vector<ChebyshevExpansion>;
        auto fx = [](double x) { return sin(x); };
        double PI = EIGEN_PI;
        auto cc = ChebyshevCollection(ChebyshevExpansion::dyadic_splitting<Container>(18, fx, -PI / 2, PI / 2, 3, 1e-10, 12));
        for (auto x : Eigen::ArrayXd::LinSpaced(101, -0.5, 0.5)) {
            auto y = sin(x);
            auto asins = cc.solve_for_x(y);
            auto exact = asin(y);
            auto appro = asins.front();
            auto err = std::abs((appro - exact) / exact);
            CAPTURE(err);
            CAPTURE(exact);
            if (std::abs(exact) > 1e-16) {
                CHECK(err < 1e-13);
            }
        }
    }
    SECTION("Non-default range for sin") {
        using namespace ChebTools;
        using Container = std::vector<ChebyshevExpansion>;
        auto cc = ChebyshevCollection(ChebyshevExpansion::dyadic_splitting<Container>(18, [](double x) { return sin(x); }, -11, 10.0, 3, 1e-10, 12));
        auto inv = cc.make_inverse(18, -0.5, 0.5, 3, 1e-12, 8, false);
        
        auto appro = inv(0.1);
        auto exact = asin(0.1);

        auto err = std::abs((appro - exact) / exact);
        CAPTURE(err);
        CHECK(err < 1e-13);
    }
    SECTION("cos(x) over two periods") {
        using namespace ChebTools;
        using Container = std::vector<ChebyshevExpansion>;
        double PI = EIGEN_PI;
        auto C2 = ChebyshevCollection(ChebyshevExpansion::dyadic_splitting<Container>(18, [](double x) { return cos(x); }, -PI*2.0, PI*2.0, 3, 1e-12, 8));
        auto extrema = C2.get_extrema();
        double xmin = C2.get_exps().front().xmin();
        double xmax = C2.get_exps().back().xmax();
        
        // Build one-to-one portions, including the extrema points
        auto points = extrema;
        if (std::abs(points.front()-xmin) > 2.2e-13*(xmax-xmin)) {
            points.insert(points.begin(), xmin);
        }
        if (std::abs(points.back() - xmax) > 2.2e-13*(xmax-xmin)) {
            points.push_back(xmax);
        }
        for (auto i = 0; i < points.size()-1; ++i) {
            double xmin = points[i], xmax = points[i + 1];
            try {
                auto inv = C2.make_inverse(18, xmin, xmax, 3, 1e-14, 8);

                for (double x : Eigen::ArrayXd::LinSpaced(7, xmin, xmax)) {
                    auto y = C2(x);
                    auto appro = inv(y);
                    auto err = std::abs(appro - x);
                    CAPTURE(x); 
                    CAPTURE(y);
                    CAPTURE(appro);
                    CAPTURE(err);
                    CHECK(err < 1e-13);
                }
            }
            catch(std::exception &e){
                std::cout << xmin << "," << xmax << "::" << e.what() << std::endl;

            }
        }
    }
}

TEST_CASE("Sums of expansions", "")
{
    Eigen::VectorXd c4(4); c4 << 1, 2, 3, 4;
    Eigen::VectorXd c3(3); c3 << 0.1, 0.2, 0.3;
    double xmin = 0.1, xmax = 3.8;

    SECTION("same lengths") {
        Eigen::VectorXd c_expected(4); c_expected << 2,4,6,8;
        auto C1 = ChebTools::ChebyshevExpansion(c4, xmin, xmax);
        auto C2 = ChebTools::ChebyshevExpansion(c4, xmin, xmax);

        auto err = std::abs((c_expected - (C1 + C2).coef()).sum());
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
    SECTION("first longer lengths") {
        Eigen::VectorXd c_expected(4); c_expected << 1.1, 2.2, 3.3, 4;
        auto C1 = ChebTools::ChebyshevExpansion(c4, xmin, xmax);
        auto C2 = ChebTools::ChebyshevExpansion(c3, xmin, xmax);

        auto err = std::abs((c_expected - (C1 + C2).coef()).sum());
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
    SECTION("second longer length") {
        Eigen::VectorXd c_expected(4); c_expected << 1.1, 2.2, 3.3, 4;
        auto C1 = ChebTools::ChebyshevExpansion(c3, xmin, xmax);
        auto C2 = ChebTools::ChebyshevExpansion(c4, xmin, xmax);

        auto err = std::abs((c_expected - (C1 + C2).coef()).sum());
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
}
TEST_CASE("Constant value 1.0", "")
{
    Eigen::VectorXd c(1); c << 1.0;
    Eigen::VectorXd x1(1); x1 << 0.5;
    Eigen::VectorXd x2(2); x2 << 0.5, 0.5;
    auto C = ChebTools::ChebyshevExpansion(c, 0, 10);

    double err = std::abs(C.y_recurrence(0.5) - 1.0);
    CAPTURE(err);
    CHECK(err < 1e-100);

    double err1 = (C.y(x1).array() - 1.0).cwiseAbs().sum();
    CAPTURE(err1);
    CHECK(err1 < 1e-100);

    double err2 = (C.y(x2).array() - 1.0).cwiseAbs().sum();
    CAPTURE(err2);
    CHECK(err2 < 1e-100);

}

TEST_CASE("Constant value y=x", "")
{
    Eigen::VectorXd c(2); c << 0.0, 1.0;
    Eigen::VectorXd x1(1); x1 << 0.5;
    Eigen::VectorXd x2(2); x2 << 0.5, 0.5;

    auto C = ChebTools::ChebyshevExpansion(c, -1, 1);

    SECTION("One element with recurrence", ""){
        double err = std::abs(C.y_recurrence(x1(0)) - x1(0));
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
    SECTION("One element with Clenshaw", "") {
        double err = std::abs(C.y_Clenshaw(x1(0)) - x1(0));
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
    SECTION("One element vector", "") {
        double err = (C.y(x1).array() - x1.array()).cwiseAbs().sum();
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
    SECTION("Two element vector",""){
        double err = (C.y(x2).array() - x2.array()).cwiseAbs().sum();
        CAPTURE(err);
        CHECK(err < 1e-100);
    }
}

TEST_CASE("unary negation operator", ""){
    Eigen::VectorXd c(2); c << 0.0, 1.0;
    auto C = ChebTools::ChebyshevExpansion(c, -1, 1);
    auto C2 = -C;
    double err = std::abs(C.y_recurrence(0.5) + C2.y_recurrence(0.5));
    CAPTURE(err);
    CHECK(err < 1e-100);
}

TEST_CASE("multiplication for domain [-1,1]", "") {
    auto C1 = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return x; }, -1, 1);
    auto C2 = ChebTools::ChebyshevExpansion::factory(2, [](double x) { return x*x; }, -1, 1);
    auto C = C1 * C2;
    double err = std::abs(C.y_recurrence(0.7) - pow(0.7, 3));
    CAPTURE(err);
    CHECK(err < 1e-15);
}

TEST_CASE("multiplication for domain not equal to [-1,1]", "") {
    auto C1 = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return x; }, 0.01, 1);
    auto C2 = ChebTools::ChebyshevExpansion::factory(2, [](double x) { return x*x; }, 0.01, 1);
    auto C = C1 * C2;
    double err = std::abs(C.y_recurrence(0.7) - pow(0.7, 3));
    CAPTURE(err);
    CHECK(err < 1e-15);
}

TEST_CASE("subtraction for domain not equal to [-1,1]", "") {
    auto C1 = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return x; }, 0.01, 1);
    auto C2 = ChebTools::ChebyshevExpansion::factory(10, [](double x) { return x * x; }, 0.01, 1);
    SECTION("first one shorter") {
        auto C = C2 - C1;
        auto yexact = pow(0.7, 2) - pow(0.7, 1);
        auto y = C.y_recurrence(0.7);
        double err = std::abs(y - yexact);
        CAPTURE(err);
        CHECK(err < 1e-15);
    }
    SECTION("second one shorter") {
        auto C = C1 - C2;
        auto yexact = pow(0.7, 1) - pow(0.7, 2);
        auto y = C.y_recurrence(0.7);
        double err = std::abs(y - yexact);
        CAPTURE(err);
        CHECK(err < 1e-15);
    }
}

TEST_CASE("inplace subtraction for domain not equal to [-1,1]", "") {
    auto C1 = ChebTools::ChebyshevExpansion::factory(3, [](double x) { return x; }, 0.01, 1);
    auto C2 = ChebTools::ChebyshevExpansion::factory(10, [](double x) { return x * x; }, 0.01, 1);
    SECTION("first one shorter") {
        auto C = C2;
        C -= C1;
        auto yexact = pow(0.7, 2) - pow(0.7, 1);
        auto y = C.y_Clenshaw(0.7);
        double err = std::abs(y - yexact);
        CAPTURE(err);
        CHECK(err < 1e-15);
    }
    SECTION("second one shorter") {
        auto C = C1;
        C -= C2;
        auto yexact = pow(0.7, 1) - pow(0.7, 2);
        auto y = C.y_Clenshaw(0.7);
        double err = std::abs(y - yexact);
        CAPTURE(err);
        CHECK(err < 1e-15);
    }
}
/////// ******* This test case fails, but it is not a problem with the library, rather it is a problem with approximation more generally
//TEST_CASE("reciprocal, lots of zeros") {
//    // Reference values for the exact solution
//    auto x = 1789.0;
//    auto Cexact = ChebTools::ChebyshevExpansion::factory(10, [](double x) { return 1/x; }, 0.0000001, 10000);
//    auto yrecip = Cexact.y_Clenshaw(x);
//    auto yexact = 1/x;
//
//    auto C = ChebTools::ChebyshevExpansion::factory(10, [](double x) { return x; }, 0.0000001, 10000);
//    auto Crecip = 1/C;
//    auto ydiv = Crecip.y_Clenshaw(x);
//    double err1 = std::abs(ydiv - yexact);
//    CAPTURE(err1);
//    CHECK(err1 < 1e-15);
//    double err2 = std::abs(ydiv - yexact);
//    CAPTURE(err2);
//    CHECK(err2 < 1e-15);
//}
TEST_CASE("division operator", "") {

    // Reference values for the exact solution
    auto Cref = ChebTools::ChebyshevExpansion::factory(30, [](double x) { return 1 / (2+x*x); }, 0.01, 1);
    auto yrecip = Cref.y_recurrence(0.7);
    auto yrecipexact = (1 / (2 + 0.7*0.7));

    auto C = ChebTools::ChebyshevExpansion::factory(30, [](double x) { return 2+x*x; }, 0.01, 1);
    auto Cdiv = C.reciprocal();    std::function<Eigen::ArrayXd(const Eigen::ArrayXd & x)> f = [](const Eigen::ArrayXd& x) {return 1 / x; };
    auto Cdiv2 = C.apply(f);
    auto ydiv = Cdiv.y_recurrence(0.7);
    auto ydiv2 = Cdiv2.y_recurrence(0.7); 
    double err = std::abs(ydiv-yrecipexact);
    CAPTURE(err);
    double err2 = std::abs(ydiv2 - yrecipexact);
    CAPTURE(err2);
    CHECK(err < 1e-15);
}

TEST_CASE("Check monotonicity", "") 
{
    CHECK(!ChebTools::ChebyshevExpansion::from_powxn(2, -1, 1).is_monotonic());
    CHECK(ChebTools::ChebyshevExpansion::from_powxn(3, -1, 1).is_monotonic());
}

TEST_CASE("Check dyadic splitting", "")
{
    SECTION("EXP(x)") {
        auto x = 0.7;
        auto expans = ChebTools::ChebyshevExpansion::dyadic_splitting(8, [](double x)->double {return exp(x); }, -1, 1, 3, 1e-14);
        for (auto& ex : expans) {
            if (x > ex.xmin() && x < ex.xmax()) {
                CHECK(ex.xmax() > ex.xmin());
                auto diff = ex.y_Clenshaw(x) - exp(x);
                CAPTURE(diff);
                CHECK(std::abs(diff) < 1e-14);
            }
        }
    }
    SECTION("funky") {
        auto x = 7;
        auto f = [](double x)->double {return exp(x) * sin(x) * log(x + 1); };
        auto expans = ChebTools::ChebyshevExpansion::dyadic_splitting(8, f, 0, 100, 3, 1e-13, 10);
        for (auto& ex : expans) {
            if (x > ex.xmin() && x < ex.xmax()) {
                CHECK(ex.xmax() > ex.xmin());
                auto y = f(x);
                auto diff = std::abs(ex.y_Clenshaw(x) - f(x))/y;
                CAPTURE(diff);
                CAPTURE(y);
                CHECK(diff < 1e-14);
            }
        }
    }
}

constexpr double MY_PI = 3.14159265358979323846;

TEST_CASE("FFT and DCT", "")
{
    auto n = 21;
    auto nodes = ChebTools::get_CLnodes(n); 
    Eigen::VectorXd f(nodes.size());
    for (auto i = 0; i < f.size(); ++i) {
        auto x = nodes[i];
        f[i] = exp(x) * sin(MY_PI * x) + x;
    }
    auto ce = ChebTools::ChebyshevExpansion::factoryf(n, f, -1, 1);
    auto ceFFT = ChebTools::ChebyshevExpansion::factoryfFFT(n, f, -1, 1);

    auto coef1 = ce.coef();
    auto coefFFT = ceFFT.coef();
    CHECK((coef1 - coefFFT).cwiseAbs().maxCoeff() < 1e-10);
    
}

TEST_CASE("Extrapolation with Taylor series", "[extrapolation]")
{
    auto n = 21;
    auto f = [](double x) { return exp(x); };
    auto ce = ChebTools::ChebyshevExpansion::factory(n, f, -1, 1);
    auto tay = ChebTools::make_Taylor_extrapolator(ce, 0.8, 8);

    auto x = 2.0;
    auto exact = f(x);
    auto approx = tay(x);

    CHECK(std::abs(exact-approx) < 1e-4);

}

TEST_CASE("Constant value y=x with generation from factory", "")
{
    Eigen::VectorXd x1(1); x1 << 0.5;

    SECTION("Standard range", "") {
        auto C = ChebTools::ChebyshevExpansion::factory(2, [](double x){ return x; }, -1, 1);
        double err = (C.y(x1).array() - x1.array()).cwiseAbs().sum();
        CAPTURE(err);
        CHECK(err < 1e-14);
    }
    SECTION("Range(0,10)", "") {
        auto C = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return x; }, 0, 10);
        double err = (C.y(x1).array() - x1.array()).cwiseAbs().sum();
        CAPTURE(err);
        CHECK(err < 1e-14);
    }
}
TEST_CASE("product commutativity","") {
    auto rhoRT = 1e3; // Just a dummy variable
    double deltamin = 1e-12, deltamax = 6;
    auto delta = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return x; }, deltamin, deltamax);
    auto one = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return 1; }, deltamin, deltamax);
    Eigen::VectorXd c(10); c << 0,1,2,3,4,5,6,7,8,9;
    auto c0 = ((ChebTools::ChebyshevExpansion(c, deltamin, deltamax)*delta + one)*(rhoRT*delta)).coef();
    auto c1 = ((rhoRT*delta)*(ChebTools::ChebyshevExpansion(c, deltamin, deltamax)*delta + one)).coef();
    double err = (c0.array() - c1.array()).cwiseAbs().sum();
    CAPTURE(err);
    CHECK(err < 1e-14);
}
TEST_CASE("product commutativity with simple multiplication", "") {
    auto rhoRT = 1e3; // Just a dummy variable
    double deltamin = 1e-12, deltamax = 6;
    auto delta = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return x; }, deltamin, deltamax);
    auto one = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return 1; }, deltamin, deltamax);
    Eigen::VectorXd c(10); c << 0, 1, 2, 3, 4, 5, 6, 7, 8, 9;
    auto c0 = (ChebTools::ChebyshevExpansion(c, deltamin, deltamax)*rhoRT).coef();
    auto c1 = (rhoRT*ChebTools::ChebyshevExpansion(c, deltamin, deltamax)).coef();
    double err = (c0.array() - c1.array()).cwiseAbs().sum();
    CAPTURE(err);
    CHECK(err < 1e-14);
}

TEST_CASE("root finding corner cases", "[roots]") {
    SECTION("sin(x) at edges") {
        auto ce = ChebTools::ChebyshevExpansion::factory(10, [](double x) { return sin(x); }, 0, EIGEN_PI / 2);
        bool only_in_domain = true;
        SECTION("0") {
            auto roots = ce.real_roots(only_in_domain);
            auto roots2 = ce.real_roots2(only_in_domain);
            auto rootsmono = ce.monotonic_solvex(0);
            CHECK(rootsmono == Approx(roots2.front()).margin(1e-8));
            CHECK(rootsmono == Approx(0));
        }
        SECTION("1") {
            auto roots = (ce-1).real_roots(only_in_domain);
            auto roots2 = (ce-1).real_roots2(only_in_domain);
            auto rootsmono = ce.monotonic_solvex(1.0);
            CHECK(rootsmono == Approx(roots2.front()));
            CHECK(rootsmono == Approx(EIGEN_PI/2));
        }
        SECTION("C-L nodes") {
            auto ynodes = ce.get_node_function_values();
            auto xnodes = ce.get_nodes_realworld();
            auto xtol = 1e-13;
            for (auto i = 1; i < xnodes.size()-1; ++i) {
                auto y = ynodes[i], x = xnodes[i];
                auto roots = (ce - y).real_roots(false /*only_in_domain*/);
                roots.erase(std::remove_if(roots.begin(), roots.end(), [&](double x) { return (x  < 0 - xtol) || (x > EIGEN_PI / 2 + xtol); }), roots.end());
                auto roots2 = (ce - y).real_roots2(only_in_domain);
                auto rootsmono = ce.monotonic_solvex(y);
                CAPTURE(y);
                CAPTURE(x);
                CHECK(roots.size() > 0);
                CHECK((roots.size() > 0 && x == Approx(roots.front()))); 
                CHECK(roots2.size() > 0);
                CHECK((roots2.size() > 0 && x == Approx(roots2.front())));
                CHECK(rootsmono == Approx(x));
            }
        }
    }
}


TEST_CASE("Clenshaw for low-degree expansions", "[Clenshaw]") {
    const std::vector<double> c{ 1.0, 2.0, -0.5, 0.25 };
    Eigen::VectorXd x(5); x << -1, -0.3, 0, 0.7, 1;
    // T_0(x), T_1(x), T_2(x), T_3(x), written out
    const Eigen::ArrayXd xa = x.array();
    const std::vector<Eigen::ArrayXd> T{ Eigen::ArrayXd::Ones(5), xa, 2*xa.square() - 1, 4*xa.cube() - 3*xa };
    Eigen::ArrayXd expected = Eigen::ArrayXd::Zero(5);
    for (std::size_t degree = 0; degree < c.size(); ++degree) {
        expected += c[degree]*T[degree];
        ChebTools::ChebyshevExpansion ce(std::vector<double>(c.begin(), c.begin() + degree + 1), -1, 1);
        Eigen::VectorXd y = ce.y_Clenshaw_xscaled(x);
        CAPTURE(degree);
        REQUIRE(y.size() == x.size());
        CHECK((y.array() - expected).abs().maxCoeff() < 1e-14);
        for (Eigen::Index i = 0; i < x.size(); ++i) {
            CAPTURE(x[i]);
            CHECK(std::abs(ce.y_Clenshaw_xscaled(x[i]) - expected[i]) < 1e-14);
        }
    }
}

TEST_CASE("Derivative of a linear expansion is constant", "[Clenshaw]") {
    auto ce = ChebTools::ChebyshevExpansion::factory(1, [](double x) { return 1 + 2*x; }, 0, 4);
    auto deriv = ce.deriv(1);
    for (double x : { 0.0, 0.5, 2.0, 4.0 }) {
        CAPTURE(x);
        CHECK(deriv.y(x) == Approx(2.0));
    }
}

TEST_CASE("Roots of linear expansions with real_roots2", "[roots]") {
    SECTION("one expansion") {
        // y = 1 + 2*xscaled is zero at xscaled = -0.5, which is x = 2.5 in [2, 4]
        ChebTools::ChebyshevExpansion ce(std::vector<double>{ 1, 2 }, 2, 4);
        auto roots = ce.real_roots2(true);
        REQUIRE(roots.size() == 1);
        CHECK(roots[0] == Approx(2.5));
    }
    SECTION("collection") {
        auto f = [](double x) { return 3*x - 1; };
        ChebTools::ChebyshevCollection coll({
            ChebTools::ChebyshevExpansion::factory(1, f, 0, 1),
            ChebTools::ChebyshevExpansion::factory(1, f, 1, 2) });
        auto solns = coll.solve_for_x(f(1.3));
        REQUIRE(solns.size() == 1);
        CHECK(solns[0] == Approx(1.3));
    }
}

//some corner cases if someone wanted to try and initialize a linear ChebyshevExpansion
TEST_CASE("corner cases with linear ChebyshevExpansion",""){
  double error;
  SECTION("root finding of linear ChebyshevExpansion"){
    Eigen::VectorXd coeffs(2);
    coeffs<<0,1;
    ChebTools::ChebyshevExpansion linCheb = ChebTools::ChebyshevExpansion(coeffs,-1,1);
    double root = linCheb.real_roots(true).at(0);
    error = std::abs(root);
    CAPTURE(error);
    CHECK(error<1e-14);
  }

  SECTION("root finding of linear ChebyshevExpansion test 2"){
    Eigen::VectorXd coeffs(3);
    coeffs<<-1,1,0;
    ChebTools::ChebyshevExpansion linCheb = ChebTools::ChebyshevExpansion(coeffs,-1,1);
    double root = linCheb.real_roots(true).at(0);
    error = std::abs(1-root);
    CAPTURE(error);
    CHECK(error<1e-14);
  }

  SECTION("root finding of linear ChebyshevExpansion test 3"){
    Eigen::VectorXd coeffs(3);
    coeffs<<0,1,0;
    ChebTools::ChebyshevExpansion linCheb = ChebTools::ChebyshevExpansion(coeffs,-1,1);
    double root = linCheb.real_roots(true).at(0);
    error = std::abs(root);
    CAPTURE(error);
    CHECK(error<1e-14);
  }

  SECTION("root finding of linear ChebyshevExpansion test 4"){
    Eigen::VectorXd coeffs(3);
    coeffs<<0,0,0;
    ChebTools::ChebyshevExpansion linCheb = ChebTools::ChebyshevExpansion(coeffs,-1,1);
    auto roots = linCheb.real_roots(true).size();
    CAPTURE(roots);
    CHECK(roots==0);
    CHECK(linCheb.coef().size()==3);
  }
}

TEST_CASE("monomial from Chebyshev")
{
    auto c = ChebTools::get_monomial_from_Cheb_basis(6);
    CAPTURE(c);
    // increasing degree
    CHECK(c[6] == 32);
    CHECK(c[0] == -1);
    // T_6 is even, so the odd coefficients are zero
    for (auto i : { 1, 3, 5 }) { CHECK(c[i] == 0); }
}

TEST_CASE("Check monotonicity with Descartes' rule")
{
    // y=(x-0.5)^2 is not monotonic in [-1, 1], has extremum at x=0.5
    auto cnonmono = ChebTools::ChebyshevExpansion::factory(3, [](double x){ return (x-0.5)*(x-0.5); }, -1, 1);
    CHECK(!cnonmono.is_monotonic());
    auto aa = cnonmono.to_monomial_increasing();
//    std::cout << aa << std::endl;
    CHECK(aa[0] == Approx(0.25));
    CHECK(aa[1] == Approx(-1));
    CHECK(aa[2] == Approx(1));
    CHECK(ChebTools::count_sign_changes(aa, 1e-10) == 2);
    CHECK(cnonmono.deriv(1).has_real_roots_Descartes(1e-10));
    
    // x^1 is monotonic in [-1, 1]
    auto cmono = ChebTools::ChebyshevExpansion::from_powxn(1, -1, 1);
    CHECK(cmono.is_monotonic());
    CHECK(!cmono.deriv(1).has_real_roots_Descartes(1e-10));
    auto bb = cmono.deriv(1).to_monomial_increasing();
    CHECK(ChebTools::count_sign_changes(bb, 1e-12) == 0);
//    std::cout << bb << std::endl;
    CHECK(bb[0] == 1);
}

namespace {
// A function with many roots and extrema, and one expansion of it on each of 26 intervals
double wiggly(double x) { return sin(5*x) + 0.5*cos(13*x) + 0.1*x; }
std::vector<ChebTools::ChebyshevExpansion> wiggly_pieces() {
    std::vector<ChebTools::ChebyshevExpansion> pieces;
    for (auto i = 0; i < 26; ++i) {
        pieces.push_back(ChebTools::ChebyshevExpansion::factory(16, wiggly, -3 + 6*i/26.0, -3 + 6*(i + 1)/26.0));
    }
    return pieces;
}
// The expansion of prod(x - r_i) in [-1, 1], times an optional factor
ChebTools::ChebyshevExpansion from_roots(const std::vector<double>& r, const std::function<double(double)>& factor = [](double) { return 1.0; }, int degree = 12) {
    return ChebTools::ChebyshevExpansion::factory(degree, [&](double x) { double p = factor(x); for (auto ri : r) { p *= x - ri; } return p; }, -1, 1);
}
}

TEST_CASE("Bernstein conversion matrix", "[bernstein]") {
    using namespace ChebTools;
    for (int n = 0; n <= bernstein::max_degree; ++n) {
        CAPTURE(n);
        const auto& M = bernstein::conversion_matrix(n);
        REQUIRE(M.rows() == n + 1);
        REQUIRE(M.cols() == n + 1);
        CHECK((M.col(0).array() == 1).all());
        // The end coefficients are T_k(-1) and T_k(1)
        for (int k = 0; k <= n; ++k) {
            CHECK(M(0, k) == ((k % 2 == 0) ? 1 : -1));
            CHECK(M(n, k) == 1);
        }
        // Evaluation with de Casteljau's algorithm agrees with Clenshaw's
        Eigen::VectorXd c(n + 1);
        for (int k = 0; k <= n; ++k) { c[k] = cos(3.0*k + 1); }
        auto data = bernstein::to_bernstein(c);
        ChebyshevExpansion ce(c, -1, 1);
        for (double t : { 0.0, 0.1, 0.35, 0.5, 0.82, 1.0 }) {
            Eigen::VectorXd w = data.b;
            for (int r = 1; r <= n; ++r) {
                for (int j = 0; j <= n - r; ++j) { w[j] = (1 - t)*w[j] + t*w[j + 1]; }
            }
            CHECK(std::abs(w[0] - ce.y(2*t - 1)) <= 2*data.tol.maxCoeff());
        }
    }
    CHECK_THROWS_AS(bernstein::conversion_matrix(-1), std::invalid_argument);
    CHECK_THROWS_AS(bernstein::conversion_matrix(bernstein::max_degree + 1), std::invalid_argument);
}

TEST_CASE("Bernstein coefficients enclose the expansion", "[bernstein]") {
    for (const auto& ce : wiggly_pieces()) {
        auto data = ce.bernstein_coeffs();
        CHECK(data.bmin == data.b.minCoeff());
        CHECK(data.bmax == data.b.maxCoeff());
        for (double x : Eigen::ArrayXd::LinSpaced(21, ce.xmin(), ce.xmax())) {
            CHECK(ce.y(x) >= data.bmin - 1e-13);
            CHECK(ce.y(x) <= data.bmax + 1e-13);
        }
        CHECK((data.tol.array() > 0).all());
        CHECK((data.tol.array() < 1e-11).all());
    }
    Eigen::VectorXd c(2); c << 1, 2;
    CHECK(ChebTools::bernstein::to_bernstein(c, 0.5).tol.minCoeff() >= 0.5);
}

TEST_CASE("Bernstein roots agree with the eigenvalues of the companion matrix", "[bernstein]") {
    using namespace ChebTools;
    std::size_t Nroots = 0;
    for (const auto& ce : wiggly_pieces()) {
        auto data = ce.bernstein_coeffs();
        for (double y : Eigen::ArrayXd::LinSpaced(150, -1.713, 1.707)) {
            auto eig = (ce - y).real_roots(true);
            std::sort(eig.begin(), eig.end());
            auto roots = bernstein::isolate_roots(ce, data, y);
            CAPTURE(y); CAPTURE(ce.xmin());
            REQUIRE(roots.size() == eig.size());
            for (std::size_t i = 0; i < roots.size(); ++i) {
                CHECK(roots[i].certified);
                CHECK(roots[i].xlo <= roots[i].x);
                CHECK(roots[i].x <= roots[i].xhi);
                CHECK(std::abs(ce.unscale_x(roots[i].x) - eig[i]) < 1e-10);
            }
            Nroots += roots.size();
        }
    }
    CHECK(Nroots > 1000);
}

TEST_CASE("Hard cases for Bernstein root isolation", "[bernstein]") {
    SECTION("close pairs of roots are separated") {
        for (double gap : { 1e-3, 1e-6 }) {
            auto roots = from_roots({ 0.3, 0.3 + gap }).real_roots_bernstein();
            CAPTURE(gap);
            REQUIRE(roots.size() == 2);
            CHECK(roots[0].certified);
            CHECK(roots[1].certified);
            CHECK(std::abs(roots[0].x - 0.3) < 1e-8);
            CHECK(std::abs(roots[1].x - 0.3 - gap) < 1e-8);
        }
    }
    SECTION("roots too close to separate are not certified") {
        for (double gap : { 1e-9, 0.0 }) {
            auto roots = from_roots({ 0.3, 0.3 + gap }).real_roots_bernstein();
            CAPTURE(gap);
            REQUIRE(roots.size() >= 1);
            CHECK(roots.size() <= 2);
            for (auto& root : roots) {
                CHECK(!root.certified);
                CHECK(std::abs(root.x - 0.3) < 1e-2);
            }
            CHECK(roots.front().xlo <= 0.3);
            CHECK(roots.back().xhi >= 0.3);
        }
    }
    SECTION("a minimum slightly above zero is not a root") {
        auto ce = ChebTools::ChebyshevExpansion::factory(4, [](double x) { return (x - 0.3)*(x - 0.3) + 1e-12; }, -1, 1);
        CHECK(ce.real_roots_bernstein().empty());
    }
    SECTION("simple roots at the ends of the domain") {
        for (double end : { -1.0, 1.0 }) {
            auto roots = from_roots({ end }, [](double x) { return exp(x); }, 16).real_roots_bernstein();
            CAPTURE(end);
            REQUIRE(roots.size() == 1);
            CHECK(roots[0].x == end);
            CHECK(roots[0].certified);
        }
        auto both = from_roots({ -1, 1 }).real_roots_bernstein();
        REQUIRE(both.size() == 2);
        CHECK(both[0].x == -1);
        CHECK(both[1].x == 1);
    }
    SECTION("root at an end and another one close to it") {
        auto roots = from_roots({ -1, -1 + 1e-5 }).real_roots_bernstein();
        REQUIRE(roots.size() == 2);
        CHECK(roots[0].x == -1);
        CHECK(std::abs(roots[1].x + 1 - 1e-5) < 1e-9);
    }
    SECTION("root at the midpoint") {
        auto roots = from_roots({ 0 }, [](double x) { return 2 + x; }).real_roots_bernstein();
        REQUIRE(roots.size() == 1);
        CHECK(roots[0].certified);
        CHECK(std::abs(roots[0].x) < 1e-15);
    }
    SECTION("constants, zero and non-finite values") {
        using V = std::vector<double>;
        CHECK(ChebTools::ChebyshevExpansion(V{ 1 }, -1, 1).real_roots_bernstein().empty());
        CHECK(ChebTools::ChebyshevExpansion(V{ 0 }, -1, 1).real_roots_bernstein().empty());
        // Zero everywhere: one root that is not certified, rather than thousands of them
        auto zero = ChebTools::ChebyshevExpansion(V{ 0, 0, 0 }, -1, 1).real_roots_bernstein();
        REQUIRE(zero.size() == 1);
        CHECK(!zero[0].certified);
        CHECK(ChebTools::ChebyshevExpansion(V{ 0, std::nan(""), 1 }, -1, 1).real_roots_bernstein().empty());
    }
    SECTION("roots and brackets are in the units of x") {
        auto ce = ChebTools::ChebyshevExpansion::factory(12, [](double x) { return x*x - 2; }, 1, 5);
        auto roots = ce.real_roots_bernstein();
        REQUIRE(roots.size() == 1);
        CHECK(std::abs(roots[0].x - sqrt(2.0)) < 1e-14);
        CHECK(roots[0].xlo >= 1);
        CHECK(roots[0].xlo <= roots[0].x);
        CHECK(roots[0].xhi >= roots[0].x);
        CHECK(roots[0].xhi <= 5);
    }
    SECTION("invalid input") {
        auto f = [](double x) { return cos(x); };
        CHECK_THROWS_AS(ChebTools::ChebyshevExpansion::factory(33, f, 0, 9).real_roots_bernstein(), std::invalid_argument);
        auto ce = ChebTools::ChebyshevExpansion::factory(8, f, 0, 9), other = ChebTools::ChebyshevExpansion::factory(9, f, 0, 9);
        CHECK_THROWS_AS(ChebTools::bernstein::isolate_roots(ce, other.bernstein_coeffs()), std::invalid_argument);
    }
}

TEST_CASE("Bernstein exclusion test", "[bernstein]") {
    using namespace ChebTools;
    // The fixtures of the test of Descartes' rule
    CHECK(ChebyshevExpansion::factory(3, [](double x) { return (x - 0.5)*(x - 0.5); }, -1, 1).deriv(1).may_have_roots_bernstein());
    CHECK(!ChebyshevExpansion::from_powxn(1, -1, 1).deriv(1).may_have_roots_bernstein());
    // The tolerance makes signs unknown
    ChebyshevExpansion ce(std::vector<double>{ 2, 1 }, -1, 1);
    CHECK(!ce.may_have_roots_bernstein());
    CHECK(ce.may_have_roots_bernstein(1.5));
    std::size_t excluded = 0;
    for (const auto& piece : wiggly_pieces()) {
        auto data = piece.bernstein_coeffs();
        for (double y : Eigen::ArrayXd::LinSpaced(50, -1.713, 1.707)) {
            if (!bernstein::may_have_roots(data, y)) {
                ++excluded;
                CHECK((piece - y).real_roots(true).empty());
            }
        }
    }
    CHECK(excluded > 500);
}

TEST_CASE("Bernstein roots with fallback", "[bernstein]") {
    using namespace ChebTools;
    SECTION("double root") {
        auto ce = from_roots({ 0.3, 0.3, -0.5 });
        auto expected = ce.real_roots(true);
        std::sort(expected.begin(), expected.end());
        CHECK(bernstein::real_roots_with_fallback(ce) == expected);
    }
    SECTION("degree too high for the conversion") {
        auto ce = ChebyshevExpansion::factory(40, [](double x) { return cos(x); }, 0, 10);
        auto roots = bernstein::real_roots_with_fallback(ce);
        REQUIRE(roots.size() == 3);
        for (auto i = 0; i < 3; ++i) { CHECK(std::abs(roots[i] - EIGEN_PI*(i + 0.5)) < 1e-12); }
    }
    SECTION("roots at the ends of the domain are exact") {
        auto f = [](double x) { return exp(x); };
        auto ce = ChebyshevExpansion::factory(16, f, 0.1, 0.7);
        for (double x : { 0.1, 0.7 }) {
            CHECK(bernstein::real_roots_with_fallback(ce, f(x)) == std::vector<double>{ x });
        }
    }
    SECTION("minimum at an end of the domain") {
        // The eigenvalues are complex or outside of the domain
        auto ce = ChebyshevExpansion::factory(12, [](double x) { return 1 - cos(x - 0.1); }, 0.1, 0.7);
        auto roots = bernstein::real_roots_with_fallback(ce);
        REQUIRE(!roots.empty());
        CHECK(std::abs(roots[0] - 0.1) < 1e-7);
    }
}

TEST_CASE("Piecewise root finding with Bernstein isolation", "[bernstein]") {
    using namespace ChebTools;
    auto pieces = wiggly_pieces();
    ChebyshevCollection coll(pieces);
    SECTION("solve_for_x finds every root") {
        for (double y : Eigen::ArrayXd::LinSpaced(500, -1.713, 1.707)) {
            std::vector<double> expected;
            for (const auto& piece : pieces) {
                auto r = (piece - y).real_roots(true);
                std::sort(r.begin(), r.end());
                expected.insert(expected.end(), r.begin(), r.end());
            }
            auto roots = coll.solve_for_x(y);
            CAPTURE(y);
            REQUIRE(roots.size() == expected.size());
            for (std::size_t i = 0; i < roots.size(); ++i) { CHECK(std::abs(roots[i] - expected[i]) < 1e-10); }
        }
    }
    SECTION("solve_for_x at the edges of the pieces") {
        for (const auto& piece : pieces) {
            auto err = 1e99;
            for (auto x : coll.solve_for_x(piece.y(piece.xmax()))) { err = std::min(err, std::abs(x - piece.xmax())); }
            CAPTURE(piece.xmax());
            CHECK(err < 1e-13);
        }
    }
    SECTION("solve_for_x after a piece was changed") {
        auto changed = coll;
        for (auto& ex : changed.get_exps_mutable()) { ex += 10.0; }
        CHECK(changed.solve_for_x(0.5).empty());
        CHECK(changed.solve_for_x(10.5).size() == coll.solve_for_x(0.5).size());
    }
    SECTION("pieces of high degree") {
        ChebyshevCollection high({ ChebyshevExpansion::factory(40, [](double x) { return cos(x); }, 0, 10) });
        CHECK(high.solve_for_x(0).size() == 3);
    }
    SECTION("get_extrema") {
        auto extrema = coll.get_extrema();
        CHECK(extrema.size() > 10);
        for (auto x : extrema) { CHECK(std::abs(5*cos(5*x) - 6.5*sin(13*x) + 0.1) < 1e-7); }
    }
    SECTION("real_roots_intervals") {
        std::vector<ChebyshevExpansion> shifted;
        for (const auto& piece : pieces) { shifted.push_back(piece - 0.3); }
        auto roots = ChebyshevExpansion::real_roots_intervals(shifted, true), expected = coll.solve_for_x(0.3);
        REQUIRE(roots.size() == expected.size());
        for (std::size_t i = 0; i < roots.size(); ++i) { CHECK(std::abs(roots[i] - expected[i]) < 1e-13); }
        // All real roots, including those outside of the domain, still come from the eigenvalues
        std::vector<double> all;
        for (const auto& piece : shifted) { auto r = piece.real_roots(false); all.insert(all.end(), r.begin(), r.end()); }
        CHECK(ChebyshevExpansion::real_roots_intervals(shifted, false) == all);
    }
}

namespace {
/// Run a function for each instruction set that this CPU supports, and restore the original one
template<typename F> void for_each_simd_level(const F& f) {
    using namespace ChebTools;
    struct Restore { simd::Level level = simd::get_level(); ~Restore() { simd::set_level(level); } } restore;
    for (int i = 0; i <= static_cast<int>(simd::best_level()); ++i) {
        simd::set_level(static_cast<simd::Level>(i));
        CAPTURE(simd::to_string(simd::get_level()));
        f();
    }
}
}

TEST_CASE("Selection of the instruction set", "[simd]") {
    using namespace ChebTools;
    CHECK(simd::get_level() == simd::best_level());
    CHECK(simd::to_string(simd::Level::baseline) == "baseline");
    CHECK(simd::to_string(simd::Level::avx2) == "avx2");
    CHECK(simd::to_string(simd::Level::avx512) == "avx512");
    for_each_simd_level([] {});
    CHECK(simd::get_level() == simd::best_level());
    CHECK_THROWS_AS(simd::set_level(static_cast<simd::Level>(static_cast<int>(simd::best_level()) + 1)), std::invalid_argument);
    CHECK_THROWS_AS(simd::set_level(static_cast<simd::Level>(-1)), std::invalid_argument);
}

TEST_CASE("Evaluation of an expansion at many points", "[simd]") {
    using namespace ChebTools;
    auto f = [](double x) { return exp(-x)*sin(3*x) + 0.3*x; };
    for_each_simd_level([&] {
        for (int degree : { 0, 1, 2, 3, 8, 16, 40 }) {
            CAPTURE(degree);
            // A degree of zero cannot be fitted
            auto ce = (degree == 0) ? ChebyshevExpansion(std::vector<double>{ 0.7 }, -1, 3) : ChebyshevExpansion::factory(degree, f, -1, 3);
            const double scale = ce.coef().cwiseAbs().sum();
            // All numbers of points that are not a multiple of the number in a block
            for (int n = 0; n <= 70; ++n) {
                Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(n, -1, 3);
                Eigen::VectorXd y = ce.y(x), y2 = ce.y_Clenshaw_xscaled(Eigen::VectorXd((x.array() - 1)/2));
                REQUIRE(y.size() == n);
                REQUIRE(y2.size() == n);
                double err = 0, err2 = 0, diff = 0;
                for (int i = 0; i < n; ++i) {
                    err = std::max(err, std::abs(y[i] - ce.y(x[i])));
                    err2 = std::max(err2, std::abs(y2[i] - ce.y(x[i])));
                    // Exactly the same result if it is the only point
                    diff = std::max(diff, std::abs(ce.y(Eigen::VectorXd(x.segment(i, 1)))[0] - y[i]));
                }
                CAPTURE(n);
                CHECK(err <= 2e-15*(degree + 1)*scale);
                CHECK(err2 <= 2e-15*(degree + 1)*scale);
                CHECK(diff == 0);
            }
        }
        // No points outside of the output are written, and the output can be the input
        auto ce = ChebyshevExpansion::factory(8, f, -1, 3);
        for (int n = 0; n <= 40; ++n) {
            std::vector<double> x(n + 2, 0.25);
            x[0] = -99; x[n + 1] = 99;
            simd::evaluate(ce.coef().data(), 8, -1, 3, x.data() + 1, x.data() + 1, n);
            CHECK(x[0] == -99);
            CHECK(x[n + 1] == 99);
            for (int i = 1; i <= n; ++i) { CHECK(std::abs(x[i] - ce.y(0.25)) < 1e-14); }
        }
    });
}

TEST_CASE("Evaluation of a collection at many points", "[simd]") {
    using namespace ChebTools;
    auto pieces = wiggly_pieces();
    ChebyshevCollection coll(pieces);
    auto check = [](const ChebyshevCollection& c, const Eigen::VectorXd& x) {
        Eigen::VectorXd y = c.y_unsafe(x);
        REQUIRE(y.size() == x.size());
        double err = 0;
        for (auto i = 0; i < x.size(); ++i) { err = std::max(err, std::abs(y[i] - c.y_unsafe(x[i]))); }
        return err;
    };
    for_each_simd_level([&] {
        // Sorted, in reverse, and mixed
        Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(1001, -3, 3);
        CHECK(check(coll, x) < 1e-13);
        CHECK(check(coll, x.reverse()) < 1e-13);
        Eigen::VectorXd mixed(x.size());
        for (auto i = 0; i < x.size(); ++i) { mixed[i] = x[(i*389) % x.size()]; }
        CHECK(check(coll, mixed) < 1e-13);
        CHECK((coll(mixed) - coll.y_unsafe(mixed)).cwiseAbs().maxCoeff() == 0);
        // The edges of the pieces, and no points at all
        Eigen::VectorXd edges(pieces.size());
        for (std::size_t i = 0; i < pieces.size(); ++i) { edges[i] = pieces[i].xmax(); }
        CHECK(check(coll, edges) < 1e-13);
        CHECK(coll(Eigen::VectorXd()).size() == 0);
        // One piece, two pieces, pieces with different degrees, and a gap between pieces
        auto f = [](double x) { return exp(x); };
        auto a = ChebyshevExpansion::factory(12, f, 0, 1), b = ChebyshevExpansion::factory(7, f, 1, 1.5), c = ChebyshevExpansion::factory(9, f, 2, 3);
        for (const auto& exps : std::vector<std::vector<ChebyshevExpansion>>{ { a }, { a, b }, { a, b, c }, { a, c } }) {
            CHECK(check(ChebyshevCollection(exps), Eigen::VectorXd::LinSpaced(333, -0.1, 3.1)) < 1e-12);
        }
    });
    Eigen::VectorXd bad = Eigen::VectorXd::LinSpaced(50, -3, 3);
    bad[17] = 3.5;
    CHECK_THROWS_AS(coll(bad), std::invalid_argument);
    bad[17] = -3.5;
    CHECK_THROWS_AS(coll(bad), std::invalid_argument);
}

TEST_CASE("Inversion of a monotonic expansion for many values", "[simd]") {
    using namespace ChebTools;
    struct Case { std::function<double(double)> f, df; double xmin, xmax; int degree; double tol; };
    std::vector<Case> cases{
        { [](double x) { return exp(x) + x; }, [](double x) { return exp(x) + 1; }, 0, 1, 16, 1e-14 },
        { [](double x) { return 1e-12*exp(-2*x); }, [](double x) { return -2e-12*exp(-2*x); }, 2, 3, 16, 1e-13 },
        { [](double x) { return 5 - 3*x; }, [](double) { return -3.0; }, -7, 9, 1, 1e-13 },
        // Very steep at one side
        { [](double x) { return exp(8*x); }, [](double x) { return 8*exp(8*x); }, 0, 1, 30, 1e-10 },
    };
    for_each_simd_level([&] {
        for (std::size_t k = 0; k < cases.size(); ++k) {
            const auto& t = cases[k];
            CAPTURE(k);
            auto ce = ChebyshevExpansion::factory(t.degree, t.f, t.xmin, t.xmax);
            for (int n : { 0, 1, 5, 333 }) {
                Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(n, t.xmin, t.xmax), y(n);
                for (int i = 0; i < n; ++i) { y[i] = ce.y(x[i]); }
                Eigen::VectorXd sol = ce.monotonic_solvex(y);
                REQUIRE(sol.size() == n);
                double err = 0, diff = 0;
                for (int i = 0; i < n; ++i) {
                    err = std::max(err, std::abs(sol[i] - x[i]));
                    diff = std::max(diff, std::abs(ce.monotonic_solvex(Eigen::VectorXd(y.segment(i, 1)))[0] - sol[i]));
                }
                CHECK(err < t.tol);
                CHECK(diff == 0);
            }
        }
        // The derivative is zero inside of the domain, or at one end of it
        auto cubic = ChebyshevExpansion::factory(3, [](double x) { return x*x*x; }, -1, 1);
        Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(200, -1, 1), x = cubic.monotonic_solvex(y);
        for (int i = 0; i < 200; ++i) { CHECK(std::abs(x[i] - std::cbrt(y[i])) < 1e-12); }
        auto parabola = ChebyshevExpansion::factory(2, [](double x) { return x*x; }, 0, 1);
        y = Eigen::VectorXd::LinSpaced(200, 0, 1); x = parabola.monotonic_solvex(y);
        for (int i = 0; i < 200; ++i) { CHECK(std::abs(x[i] - sqrt(y[i])) < 1e-13); }
    });
    auto ce = ChebyshevExpansion::factory(8, [](double x) { return exp(x); }, 0, 1);
    CHECK_THROWS_AS(ce.monotonic_solvex(Eigen::VectorXd(Eigen::VectorXd::LinSpaced(9, 0.9, 2))), std::invalid_argument);
    CHECK_THROWS_AS(ce.monotonic_solvex(Eigen::VectorXd(Eigen::VectorXd::LinSpaced(9, 1.1, 2.8))), std::invalid_argument);
    Eigen::VectorXd nan = Eigen::VectorXd::Constant(3, 2.0); nan[1] = std::nan("");
    CHECK_THROWS_AS(ce.monotonic_solvex(nan), std::invalid_argument);
    CHECK_THROWS_AS(ChebyshevExpansion(std::vector<double>{ 1 }, 0, 1).monotonic_solvex(Eigen::VectorXd(Eigen::VectorXd::Constant(3, 2.0))), std::invalid_argument);
}

TEST_CASE("Inverse of a monotonic collection", "[simd]") {
    using namespace ChebTools;
    for_each_simd_level([&] {
        for (bool decreasing : { false, true }) {
            auto f = [&](double x) { return decreasing ? exp(-x) - x : exp(x) + x; };
            CAPTURE(decreasing);
            ChebyshevCollection coll(ChebyshevExpansion::dyadic_splitting<std::vector<ChebyshevExpansion>>(12, f, -2, 3, 3, 1e-13, 8));
            REQUIRE(coll.get_exps().size() > 2);
            auto inv = coll.make_inverse(12, -2, 3, 3, 1e-13, 10, true);
            auto slow = coll.make_inverse(12, -2, 3, 3, 1e-13, 10, false);
            CHECK(inv.get_exps().size() == slow.get_exps().size());
            for (double x : Eigen::ArrayXd::LinSpaced(301, -2, 3)) {
                CHECK(std::abs(inv.y_unsafe(f(x)) - x) < 1e-11);
            }
        }
    });
    // The range of x is only a part of the collection
    ChebyshevCollection coll(ChebyshevExpansion::dyadic_splitting<std::vector<ChebyshevExpansion>>(12, [](double x) { return exp(x); }, -2, 3, 3, 1e-13, 8));
    auto part = coll.make_inverse(12, -0.5, 1.2, 3, 1e-13, 10, true);
    CHECK(std::abs(part(1.0)) < 1e-12);
    // y(x) is not one-to-one
    ChebyshevCollection sine(ChebyshevExpansion::dyadic_splitting<std::vector<ChebyshevExpansion>>(12, [](double x) { return sin(x); }, 0, 8, 3, 1e-13, 8));
    CHECK_THROWS_AS(sine.make_inverse(12, 0.5, 7, 3, 1e-13, 10, true), std::invalid_argument);
}

TEST_CASE("Extrema at the edge between two expansions", "[extrema]") {
    using namespace ChebTools;
    using Container = std::vector<ChebyshevExpansion>;
    // Fits of f in [m-0.5, m] and [m+gap, m+0.5]
    auto two_pieces = [](const std::function<double(double)>& f, double m, double gap = 0) {
        return ChebyshevCollection(Container{ ChebyshevExpansion::factory(14, f, m - 0.5, m), ChebyshevExpansion::factory(14, f, m + gap, m + 0.5) });
    };
    SECTION("one extremum, at many places") {
        int wrong = 0, misplaced = 0;
        for (int i = 0; i < 1000; ++i) {
            const double m = 3*sin(1.0 + 7*i), k = 1 + 3*std::abs(cos(5.0*i)), sign = (i % 2 == 0) ? 1 : -1;
            auto extrema = two_pieces([=](double x) { return sign*cos(k*(x - m)) + 2; }, m).get_extrema();
            // For large k there are other extrema, which are far from the edge
            auto N = std::count_if(extrema.begin(), extrema.end(), [m](double x) { return std::abs(x - m) < 1e-3; });
            wrong += (N != 1);
            for (auto x : extrema) { misplaced += (std::abs(x - m) < 1e-3 && std::abs(x - m) > 1e-10); }
            CHECK(std::is_sorted(extrema.begin(), extrema.end()));
        }
        CHECK(wrong == 0);
        CHECK(misplaced == 0);
    }
    SECTION("cos(x) over two periods") {
        const double PI = EIGEN_PI;
        ChebyshevCollection coll(ChebyshevExpansion::dyadic_splitting<Container>(18, [](double x) { return cos(x); }, -PI*2.0, PI*2.0, 3, 1e-12, 8));
        auto extrema = coll.get_extrema();
        for (double x : { -PI, 0.0, PI }) {
            CAPTURE(x);
            CHECK(std::count_if(extrema.begin(), extrema.end(), [x](double e) { return std::abs(e - x) < 1e-7; }) == 1);
        }
    }
    SECTION("very flat extremum") {
        for (double m : { 0.1, 0.7, 1.3, -2.1 }) {
            CAPTURE(m);
            auto extrema = two_pieces([m](double x) { return std::pow(x - m, 4); }, m).get_extrema();
            REQUIRE(extrema.size() == 1);
            CHECK(std::abs(extrema[0] - m) < 1e-3);
        }
    }
    SECTION("extrema close to the edge are kept") {
        for (double d : { -1e-3, 1e-3 }) {
            auto extrema = two_pieces([d](double x) { return cos(x - 0.3 - d); }, 0.3).get_extrema();
            REQUIRE(extrema.size() == 1);
            CHECK(std::abs(extrema[0] - 0.3 - d) < 1e-10);
        }
    }
    SECTION("no extremum") {
        // Monotonic, a corner where the derivative is not zero, and a gap between the expansions
        CHECK(two_pieces([](double x) { return exp(x); }, 0.3).get_extrema().empty());
        ChebyshevCollection corner(Container{ ChebyshevExpansion::factory(4, [](double x) { return -x; }, -1, 0), ChebyshevExpansion::factory(4, [](double x) { return x; }, 0, 1) });
        CHECK(corner.get_extrema().empty());
        CHECK(two_pieces([](double x) { return cos(x - 0.35); }, 0.3, 0.1).get_extrema().empty());
    }
    SECTION("stationary point that is not an extremum is listed at most once") {
        for (double m : { 0.1, 0.7, 1.3 }) {
            CHECK(two_pieces([m](double x) { return std::pow(x - m, 3); }, m).get_extrema().size() <= 1);
        }
    }
}
