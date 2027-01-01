#include "ChebTools/simd.h"

#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#define CHEBTOOLS_X86_64
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define CHEBTOOLS_ARM64
#include <arm_neon.h>
#endif

// The rest of the library does not need to be compiled for these instruction sets, and neither does this file:
// the functions that use them have an attribute, except for MSVC, which does not need one
#if defined(__GNUC__) || defined(__clang__)
#define CHEBTOOLS_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define CHEBTOOLS_TARGET_AVX512 __attribute__((target("avx512f")))
#define CHEBTOOLS_TARGET_XSAVE __attribute__((target("xsave")))
#define CHEBTOOLS_FORCE_INLINE inline __attribute__((always_inline))
#else
#define CHEBTOOLS_TARGET_AVX2
#define CHEBTOOLS_TARGET_AVX512
#define CHEBTOOLS_TARGET_XSAVE
#define CHEBTOOLS_FORCE_INLINE __forceinline
#endif
#define CHEBTOOLS_INLINE CHEBTOOLS_TARGET CHEBTOOLS_FORCE_INLINE

namespace ChebTools {
namespace simd {
namespace {

#if defined(CHEBTOOLS_X86_64)

namespace baseline {
#define CHEBTOOLS_TARGET 
struct Vec {
    static constexpr std::size_t size = 2;
    static constexpr int eval_unroll = 4, solve_unroll = 4;
    __m128d v;
    CHEBTOOLS_INLINE static Vec load(const double* p) { return { _mm_loadu_pd(p) }; }
    CHEBTOOLS_INLINE static Vec set(double x) { return { _mm_set1_pd(x) }; }
    CHEBTOOLS_INLINE void store(double* p) const { _mm_storeu_pd(p, v); }
};
struct Mask { __m128d m; };
CHEBTOOLS_INLINE static Vec add(Vec a, Vec b) { return { _mm_add_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec sub(Vec a, Vec b) { return { _mm_sub_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec mul(Vec a, Vec b) { return { _mm_mul_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec div(Vec a, Vec b) { return { _mm_div_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec muladd(Vec a, Vec b, Vec c) { return { _mm_add_pd(_mm_mul_pd(a.v, b.v), c.v) }; }
CHEBTOOLS_INLINE static Vec abs(Vec a) { return { _mm_andnot_pd(_mm_set1_pd(-0.0), a.v) }; }
CHEBTOOLS_INLINE static Mask less(Vec a, Vec b) { return { _mm_cmplt_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Mask less_equal(Vec a, Vec b) { return { _mm_cmple_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Mask both(Mask a, Mask b) { return { _mm_and_pd(a.m, b.m) }; }
CHEBTOOLS_INLINE static Mask either(Mask a, Mask b) { return { _mm_or_pd(a.m, b.m) }; }
CHEBTOOLS_INLINE static Vec select(Mask m, Vec a, Vec b) { return { _mm_or_pd(_mm_and_pd(m.m, a.v), _mm_andnot_pd(m.m, b.v)) }; }
CHEBTOOLS_INLINE static bool all(Mask a) { return _mm_movemask_pd(a.m) == 3; }
#include "simd_kernels.inc"
#undef CHEBTOOLS_TARGET
}  // namespace baseline

namespace avx2 {
#define CHEBTOOLS_TARGET CHEBTOOLS_TARGET_AVX2
struct Vec {
    static constexpr std::size_t size = 4;
    static constexpr int eval_unroll = 4, solve_unroll = 4;
    __m256d v;
    CHEBTOOLS_INLINE static Vec load(const double* p) { return { _mm256_loadu_pd(p) }; }
    CHEBTOOLS_INLINE static Vec set(double x) { return { _mm256_set1_pd(x) }; }
    CHEBTOOLS_INLINE void store(double* p) const { _mm256_storeu_pd(p, v); }
};
struct Mask { __m256d m; };
CHEBTOOLS_INLINE static Vec add(Vec a, Vec b) { return { _mm256_add_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec sub(Vec a, Vec b) { return { _mm256_sub_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec mul(Vec a, Vec b) { return { _mm256_mul_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec div(Vec a, Vec b) { return { _mm256_div_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec muladd(Vec a, Vec b, Vec c) { return { _mm256_fmadd_pd(a.v, b.v, c.v) }; }
CHEBTOOLS_INLINE static Vec abs(Vec a) { return { _mm256_andnot_pd(_mm256_set1_pd(-0.0), a.v) }; }
CHEBTOOLS_INLINE static Mask less(Vec a, Vec b) { return { _mm256_cmp_pd(a.v, b.v, _CMP_LT_OQ) }; }
CHEBTOOLS_INLINE static Mask less_equal(Vec a, Vec b) { return { _mm256_cmp_pd(a.v, b.v, _CMP_LE_OQ) }; }
CHEBTOOLS_INLINE static Mask both(Mask a, Mask b) { return { _mm256_and_pd(a.m, b.m) }; }
CHEBTOOLS_INLINE static Mask either(Mask a, Mask b) { return { _mm256_or_pd(a.m, b.m) }; }
CHEBTOOLS_INLINE static Vec select(Mask m, Vec a, Vec b) { return { _mm256_blendv_pd(b.v, a.v, m.m) }; }
CHEBTOOLS_INLINE static bool all(Mask a) { return _mm256_movemask_pd(a.m) == 15; }
#include "simd_kernels.inc"
#undef CHEBTOOLS_TARGET
}  // namespace avx2

namespace avx512 {
#define CHEBTOOLS_TARGET CHEBTOOLS_TARGET_AVX512
struct Vec {
    static constexpr std::size_t size = 8;
    static constexpr int eval_unroll = 8, solve_unroll = 4;
    __m512d v;
    CHEBTOOLS_INLINE static Vec load(const double* p) { return { _mm512_loadu_pd(p) }; }
    CHEBTOOLS_INLINE static Vec set(double x) { return { _mm512_set1_pd(x) }; }
    CHEBTOOLS_INLINE void store(double* p) const { _mm512_storeu_pd(p, v); }
};
struct Mask { __mmask8 m; };
CHEBTOOLS_INLINE static Vec add(Vec a, Vec b) { return { _mm512_add_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec sub(Vec a, Vec b) { return { _mm512_sub_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec mul(Vec a, Vec b) { return { _mm512_mul_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec div(Vec a, Vec b) { return { _mm512_div_pd(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec muladd(Vec a, Vec b, Vec c) { return { _mm512_fmadd_pd(a.v, b.v, c.v) }; }
CHEBTOOLS_INLINE static Vec abs(Vec a) { return { _mm512_abs_pd(a.v) }; }
CHEBTOOLS_INLINE static Mask less(Vec a, Vec b) { return { _mm512_cmp_pd_mask(a.v, b.v, _CMP_LT_OQ) }; }
CHEBTOOLS_INLINE static Mask less_equal(Vec a, Vec b) { return { _mm512_cmp_pd_mask(a.v, b.v, _CMP_LE_OQ) }; }
CHEBTOOLS_INLINE static Mask both(Mask a, Mask b) { return { static_cast<__mmask8>(a.m & b.m) }; }
CHEBTOOLS_INLINE static Mask either(Mask a, Mask b) { return { static_cast<__mmask8>(a.m | b.m) }; }
CHEBTOOLS_INLINE static Vec select(Mask m, Vec a, Vec b) { return { _mm512_mask_blend_pd(m.m, b.v, a.v) }; }
CHEBTOOLS_INLINE static bool all(Mask a) { return a.m == 0xFF; }
#include "simd_kernels.inc"
#undef CHEBTOOLS_TARGET
}  // namespace avx512

#elif defined(CHEBTOOLS_ARM64)

namespace baseline {
#define CHEBTOOLS_TARGET 
struct Vec {
    static constexpr std::size_t size = 2;
    static constexpr int eval_unroll = 8, solve_unroll = 4;
    float64x2_t v;
    CHEBTOOLS_INLINE static Vec load(const double* p) { return { vld1q_f64(p) }; }
    CHEBTOOLS_INLINE static Vec set(double x) { return { vdupq_n_f64(x) }; }
    CHEBTOOLS_INLINE void store(double* p) const { vst1q_f64(p, v); }
};
struct Mask { uint64x2_t m; };
CHEBTOOLS_INLINE static Vec add(Vec a, Vec b) { return { vaddq_f64(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec sub(Vec a, Vec b) { return { vsubq_f64(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec mul(Vec a, Vec b) { return { vmulq_f64(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec div(Vec a, Vec b) { return { vdivq_f64(a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec muladd(Vec a, Vec b, Vec c) { return { vfmaq_f64(c.v, a.v, b.v) }; }
CHEBTOOLS_INLINE static Vec abs(Vec a) { return { vabsq_f64(a.v) }; }
CHEBTOOLS_INLINE static Mask less(Vec a, Vec b) { return { vcltq_f64(a.v, b.v) }; }
CHEBTOOLS_INLINE static Mask less_equal(Vec a, Vec b) { return { vcleq_f64(a.v, b.v) }; }
CHEBTOOLS_INLINE static Mask both(Mask a, Mask b) { return { vandq_u64(a.m, b.m) }; }
CHEBTOOLS_INLINE static Mask either(Mask a, Mask b) { return { vorrq_u64(a.m, b.m) }; }
CHEBTOOLS_INLINE static Vec select(Mask m, Vec a, Vec b) { return { vbslq_f64(m.m, a.v, b.v) }; }
CHEBTOOLS_INLINE static bool all(Mask a) { return vgetq_lane_u64(a.m, 0) != 0 && vgetq_lane_u64(a.m, 1) != 0; }
#include "simd_kernels.inc"
#undef CHEBTOOLS_TARGET
}  // namespace baseline

#else

namespace baseline {
#define CHEBTOOLS_TARGET 
struct Vec {
    static constexpr std::size_t size = 1;
    static constexpr int eval_unroll = 4, solve_unroll = 4;
    double v;
    CHEBTOOLS_INLINE static Vec load(const double* p) { return { *p }; }
    CHEBTOOLS_INLINE static Vec set(double x) { return { x }; }
    CHEBTOOLS_INLINE void store(double* p) const { *p = v; }
};
struct Mask { bool m; };
CHEBTOOLS_INLINE static Vec add(Vec a, Vec b) { return { a.v + b.v }; }
CHEBTOOLS_INLINE static Vec sub(Vec a, Vec b) { return { a.v - b.v }; }
CHEBTOOLS_INLINE static Vec mul(Vec a, Vec b) { return { a.v * b.v }; }
CHEBTOOLS_INLINE static Vec div(Vec a, Vec b) { return { a.v / b.v }; }
CHEBTOOLS_INLINE static Vec muladd(Vec a, Vec b, Vec c) { return { a.v*b.v + c.v }; }
CHEBTOOLS_INLINE static Vec abs(Vec a) { return { std::abs(a.v) }; }
CHEBTOOLS_INLINE static Mask less(Vec a, Vec b) { return { a.v < b.v }; }
CHEBTOOLS_INLINE static Mask less_equal(Vec a, Vec b) { return { a.v <= b.v }; }
CHEBTOOLS_INLINE static Mask both(Mask a, Mask b) { return { a.m && b.m }; }
CHEBTOOLS_INLINE static Mask either(Mask a, Mask b) { return { a.m || b.m }; }
CHEBTOOLS_INLINE static Vec select(Mask m, Vec a, Vec b) { return { m.m ? a.v : b.v }; }
CHEBTOOLS_INLINE static bool all(Mask a) { return a.m; }
#include "simd_kernels.inc"
#undef CHEBTOOLS_TARGET
}  // namespace baseline

#endif

#if defined(CHEBTOOLS_X86_64)
#if defined(_MSC_VER)
CHEBTOOLS_TARGET_XSAVE unsigned long long read_xcr0() { return _xgetbv(0); }
#endif
/// The level that the CPU and the operating system support
Level detect_level() {
#if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) { return Level::baseline; }
    __cpuid(info, 1);
    const bool fma = (info[2] & (1 << 12)) != 0, osxsave = (info[2] & (1 << 27)) != 0;
    if (!fma || !osxsave) { return Level::baseline; }
    // The registers that the operating system saves: 0x6 for AVX, and 0xE0 in addition for AVX-512
    const auto saved = read_xcr0();
    __cpuidex(info, 7, 0);
    const bool has_avx2 = (info[1] & (1 << 5)) != 0 && (saved & 0x6) == 0x6;
    const bool has_avx512 = (info[1] & (1 << 16)) != 0 && (saved & 0xE6) == 0xE6;
#else
    __builtin_cpu_init();
    const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    const bool has_avx512 = __builtin_cpu_supports("avx512f");
#endif
    return !has_avx2 ? Level::baseline : (has_avx512 ? Level::avx512 : Level::avx2);
}
#else
Level detect_level() { return Level::baseline; }
#endif

std::atomic<Level>& current_level() {
    static std::atomic<Level> level{ best_level() };
    return level;
}

}  // namespace

Level best_level() {
    static const Level level = detect_level();
    return level;
}

Level get_level() { return current_level().load(std::memory_order_relaxed); }

void set_level(Level level) {
    if (level < Level::baseline || level > best_level()) {
        throw std::invalid_argument("This instruction set is not supported; the best one is " + to_string(best_level()));
    }
    current_level().store(level, std::memory_order_relaxed);
}

std::string to_string(Level level) {
    switch (level) {
        case Level::baseline: return "baseline";
        case Level::avx2: return "avx2";
        case Level::avx512: return "avx512";
    }
    return "unknown";
}

void evaluate(const double* c, int degree, double xmin, double xmax, const double* x, double* y, std::size_t n) {
    if (degree == 0) {
        for (std::size_t i = 0; i < n; ++i) { y[i] = c[0]; }
        return;
    }
#if defined(CHEBTOOLS_X86_64)
    switch (get_level()) {
        case Level::avx512: return avx512::evaluate(c, degree, xmin, xmax, x, y, n);
        case Level::avx2: return avx2::evaluate(c, degree, xmin, xmax, x, y, n);
        case Level::baseline: break;
    }
#endif
    baseline::evaluate(c, degree, xmin, xmax, x, y, n);
}

void solve(const double* c, const double* dc, int degree, const double* y, const double* zneg, const double* zpos, double* z, std::size_t n) {
#if defined(CHEBTOOLS_X86_64)
    switch (get_level()) {
        case Level::avx512: return avx512::solve(c, dc, degree, y, zneg, zpos, z, n);
        case Level::avx2: return avx2::solve(c, dc, degree, y, zneg, zpos, z, n);
        case Level::baseline: break;
    }
#endif
    baseline::solve(c, dc, degree, y, zneg, zpos, z, n);
}

}  // namespace simd
}  // namespace ChebTools
