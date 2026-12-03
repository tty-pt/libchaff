#ifndef TTYPT_CHAFF_SURF_H
#define TTYPT_CHAFF_SURF_H

/**
 * @file ttypt/chaff_surf.h
 * @brief Canonical Continuous Multi-Scale 2D Surface Field.
 *
 * LICENSE: BSD-2-Clause
 * Copyright (c) 2026, tty-pt
 *
 * Single source of truth for continuous multi-scale procedural surfaces in libchaff:
 *   1. 2D C2-quintic gradient noise with exact analytical (val, dx, dy) and
 *      64-direction uniform isotropic unit gradients (zero value-noise pillowing).
 *   2. Exact integer torus periodicity: world_span = period_n * 2^period_base_shift,
 *      with zero seam across wrap boundaries and irrational per-octave phase offsets.
 *   3. Torus-periodic domain warp with exact 2x2 Jacobian chain-rule gradients.
 *   4. Smooth C2 ridged multifractal blending (1 - sqrt(n^2 + eps^2)) and
 *      scale-invariant slope-damped erosion (1 / (1 + k * |grad|^2)).
 *   5. Exact additive Nyquist partition of unity:
 *        L(lambda, coarse) + max(0, L(lambda, fine) - L(lambda, coarse)) == L(lambda, fine)
 *   6. One flat data descriptor (chaff_surf_t) drives:
 *        - scalar eval (chaff_surf_eval, chaff_surf_eval_i32, chaff_surf_eval_band)
 *        - 4-wide batch (chaff_surf_eval_i32_4x)
 *        - scanline row eval (chaff_surf_eval_row_i32)
 *        - exact O(1) conservative bounds (chaff_surf_bounds)
 *        - GPU GLSL ES 3.0 UBO evaluator (CHAFF_GLSL_SURF_FN in chaff_glsl.h)
 *
 * Pure C99, zero heap allocations, zero domain/game constants.
 */

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Maximum number of octaves evaluated in a surface cascade. */
#define CHAFF_SURF_MAX_OCTAVES   24u
/** @brief Multiplicative prime constant used to derive per-octave seeds. */
#define CHAFF_SURF_SEED_PRIME    0x85EBCA77u
/** @brief XOR salt used to derive the Y-channel domain warp seed. */
#define CHAFF_SURF_WARP_Y_SALT   0x9E3779B9u

/** @brief Surface cascade flag: disable domain warp even if warp_amp > 0. */
#define CHAFF_SURF_FLAG_NO_WARP  (1u << 1)

/** @brief Flat, pointer-free multi-scale surface descriptor (maps directly to GLSL UBO). */
typedef struct {
	uint32_t seed;               /**< Base deterministic seed for the surface cascade. */
	uint8_t  min_shift;          /**< Finest octave cell size = 2^min_shift world units. */
	uint8_t  max_shift;          /**< Coarsest octave cell size = 2^max_shift world units. */
	uint8_t  period_base_shift;  /**< Torus base shift P: world_w = period_nx << P, world_h = period_ny << P. */
	uint8_t  flags;              /**< Bitmask of CHAFF_SURF_FLAG_* flags. */
	uint32_t period_nx;          /**< Torus period multiplier along X (0 = aperiodic). */
	uint32_t period_ny;          /**< Torus period multiplier along Y (0 = aperiodic). */

	uint32_t warp_seed;          /**< Primary domain warp seed (Y uses warp_seed ^ 0x9E3779B9u). */
	uint8_t  warp_min_shift;     /**< Finest warp octave shift. */
	uint8_t  warp_max_shift;     /**< Coarsest warp octave shift. */
	uint8_t  _pad0[2];           /**< Reserved alignment padding (zero). */
	float    warp_amp;           /**< Total warp displacement amplitude in world units. */

	float    base_amp;           /**< Amplitude at max_shift. */
	float    persistence;        /**< Gain per finer octave (typical: 0.45f..0.55f). */
	float    ridge_mix;          /**< 0.0f = pure gradient fBm, 1.0f = smooth C2 ridged multifractal. */
	float    ridge_eps;          /**< Crest smoothing floor eps in sqrt(n^2 + eps^2) (0 -> 0.06f). */
	float    slope_damp;         /**< Slope-driven erosion damping k in 1/(1 + k*|grad|^2). */
} chaff_surf_t;

/** @brief Continuous scalar value plus exact analytical world-space gradient. */
typedef struct {
	float val;                   /**< Scalar height / field value. */
	float dx;                    /**< Analytical d(val)/dx (value per world unit). */
	float dy;                    /**< Analytical d(val)/dy (value per world unit). */
} chaff_eval_t;

/* 64 uniformly spaced unit gradient vectors: cos(2*pi*k/64), sin(2*pi*k/64).
 * Matches GLSL `float a = float(h & 63u) * 0.09817477042468103; vec2(cos(a), sin(a))`
 * to < 1e-6 with zero sqrt/trig on CPU and exact full-circle isotropy. */
static const float s_chaff_grad64_x[64] = {
	 1.00000000f,  0.99518473f,  0.98078528f,  0.95694034f,
	 0.92387953f,  0.88192126f,  0.83146961f,  0.77301045f,
	 0.70710678f,  0.63439328f,  0.55557023f,  0.47139674f,
	 0.38268343f,  0.29028468f,  0.19509032f,  0.09801714f,
	 0.00000000f, -0.09801714f, -0.19509032f, -0.29028468f,
	-0.38268343f, -0.47139674f, -0.55557023f, -0.63439328f,
	-0.70710678f, -0.77301045f, -0.83146961f, -0.88192126f,
	-0.92387953f, -0.95694034f, -0.98078528f, -0.99518473f,
	-1.00000000f, -0.99518473f, -0.98078528f, -0.95694034f,
	-0.92387953f, -0.88192126f, -0.83146961f, -0.77301045f,
	-0.70710678f, -0.63439328f, -0.55557023f, -0.47139674f,
	-0.38268343f, -0.29028468f, -0.19509032f, -0.09801714f,
	 0.00000000f,  0.09801714f,  0.19509032f,  0.29028468f,
	 0.38268343f,  0.47139674f,  0.55557023f,  0.63439328f,
	 0.70710678f,  0.77301045f,  0.83146961f,  0.88192126f,
	 0.92387953f,  0.95694034f,  0.98078528f,  0.99518473f
};

static const float s_chaff_grad64_y[64] = {
	 0.00000000f,  0.09801714f,  0.19509032f,  0.29028468f,
	 0.38268343f,  0.47139674f,  0.55557023f,  0.63439328f,
	 0.70710678f,  0.77301045f,  0.83146961f,  0.88192126f,
	 0.92387953f,  0.95694034f,  0.98078528f,  0.99518473f,
	 1.00000000f,  0.99518473f,  0.98078528f,  0.95694034f,
	 0.92387953f,  0.88192126f,  0.83146961f,  0.77301045f,
	 0.70710678f,  0.63439328f,  0.55557023f,  0.47139674f,
	 0.38268343f,  0.29028468f,  0.19509032f,  0.09801714f,
	 0.00000000f, -0.09801714f, -0.19509032f, -0.29028468f,
	-0.38268343f, -0.47139674f, -0.55557023f, -0.63439328f,
	-0.70710678f, -0.77301045f, -0.83146961f, -0.88192126f,
	-0.92387953f, -0.95694034f, -0.98078528f, -0.99518473f,
	-1.00000000f, -0.99518473f, -0.98078528f, -0.95694034f,
	-0.92387953f, -0.88192126f, -0.83146961f, -0.77301045f,
	-0.70710678f, -0.63439328f, -0.55557023f, -0.47139674f,
	-0.38268343f, -0.29028468f, -0.19509032f, -0.09801714f
};

/**
 * @brief Bit-exact 8-byte XXH32-style hash on full 32-bit integer lattice
 * coordinates (@p ix, @p iy).
 *
 * Zero 16-bit wrap collision even on Earth-scale (b=23) planets.
 * Matches GLSL chaff_hash2i.
 */
static inline uint32_t
chaff_hash2i(int32_t ix, int32_t iy, uint32_t seed)
{
	uint32_t h = seed + 0x165667B9u;
	h += (uint32_t)ix * 0xC2B2AE3Du;
	h = ((h << 17u) | (h >> 15u)) * 0x27D4EB2Fu;
	h += (uint32_t)iy * 0xC2B2AE3Du;
	h = ((h << 17u) | (h >> 15u)) * 0x27D4EB2Fu;
	h ^= h >> 15u;
	h *= 0x85EBCA77u;
	h ^= h >> 13u;
	h *= 0xC2B2AE3Du;
	h ^= h >> 16u;
	return h;
}

#if defined(__wasm_simd128__)
/** @brief 4-lane WASM SIMD128 variant of chaff_hash2i(). */
static inline v128_t
chaff_hash2i_v128(v128_t vix, v128_t viy, uint32_t seed)
{
	const v128_t p3 = wasm_i32x4_splat((int32_t)0xC2B2AE3Du);
	const v128_t p4 = wasm_i32x4_splat((int32_t)0x27D4EB2Fu);
	const v128_t p2 = wasm_i32x4_splat((int32_t)0x85EBCA77u);
	v128_t vh = wasm_i32x4_splat((int32_t)(seed + 0x165667B9u));
	vh = wasm_i32x4_add(vh, wasm_i32x4_mul(vix, p3));
	vh = wasm_i32x4_mul(wasm_v128_or(wasm_i32x4_shl(vh, 17), wasm_u32x4_shr(vh, 15)), p4);
	vh = wasm_i32x4_add(vh, wasm_i32x4_mul(viy, p3));
	vh = wasm_i32x4_mul(wasm_v128_or(wasm_i32x4_shl(vh, 17), wasm_u32x4_shr(vh, 15)), p4);
	vh = wasm_v128_xor(vh, wasm_u32x4_shr(vh, 15));
	vh = wasm_i32x4_mul(vh, p2);
	vh = wasm_v128_xor(vh, wasm_u32x4_shr(vh, 13));
	vh = wasm_i32x4_mul(vh, p3);
	vh = wasm_v128_xor(vh, wasm_u32x4_shr(vh, 16));
	return vh;
}
#endif

/**
 * @brief Continuous C2-quintic Nyquist low-pass transfer weight
 * L(wavelength, step_wu) in [0, 1].
 *
 *   - step_wu <= 0            -> 1.0 (unfiltered point sample)
 *   - wavelength <= 2*step_wu -> 0.0 (sub-Nyquist, skip octave)
 *   - wavelength >= 4*step_wu -> 1.0 (fully resolved)
 */
static inline float
chaff_lowpass_f(float wavelength, float step_wu)
{
	if (step_wu <= 0.0f) return 1.0f;
	float lo = 2.0f * step_wu;
	if (wavelength <= lo) return 0.0f;
	if (wavelength >= 4.0f * step_wu) return 1.0f;
	float t = (wavelength - lo) / lo;
	return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

/**
 * @brief Exact additive complementary Nyquist band-pass weight.
 *
 * B(lambda; fine_step, coarse_step) = max(0, L(lambda, fine_step) - L(lambda, coarse_step)).
 * Satisfies exact partition of unity for ALL fine_step <= coarse_step and ALL wavelengths:
 *   L(lambda, coarse_step) + B(lambda; fine_step, coarse_step) == L(lambda, fine_step)
 */
static inline float
chaff_bandpass_f(float wavelength, float fine_step_wu, float coarse_step_wu)
{
	float wf = chaff_lowpass_f(wavelength, fine_step_wu);
	if (wf <= 0.0f) return 0.0f;
	float wc = chaff_lowpass_f(wavelength, coarse_step_wu);
	float d = wf - wc;
	return (d > 0.0f) ? d : 0.0f;
}

/**
 * @brief Compute exact integer torus cell count for an octave of shift @p shift.
 *
 * Returns 0 for an axis if aperiodic or if cell count overflows int32.
 */
static inline uint32_t
chaff_surf_axis_cells(uint32_t period_n, uint8_t period_base_shift, uint8_t shift)
{
	if (period_n == 0u) return 0u;
	if (shift <= period_base_shift) {
		unsigned d = (unsigned)(period_base_shift - shift);
		if (d >= 31u) return 0u;
		uint64_t cells = (uint64_t)period_n << d;
		return (cells <= 0x7FFFFFFFu) ? (uint32_t)cells : 0u;
	}
	unsigned d = (unsigned)(shift - period_base_shift);
	if (d >= 32u) return 1u;
	uint32_t cells = period_n >> d;
	return (cells > 0u) ? cells : 1u;
}

/** @brief Wrap signed integer cell coordinate @p c into [0, @p n) (or return @p c if @p n == 0). */
static inline int32_t
chaff_wrap_cell_i32(int32_t c, uint32_t n)
{
	if (n == 0u) return c;
	if ((uint32_t)c < n) return c;
	if ((n & (n - 1u)) == 0u) return (int32_t)((uint32_t)c & (n - 1u));
	int32_t m = c % (int32_t)n;
	return (m < 0) ? (m + (int32_t)n) : m;
}

/**
 * @brief Branch-minimal inline floor-to-int32 for bounded floats.
 *
 * Avoids libm floorf@PLT register spills inside the octave loop on baseline
 * x86_64 SSE2 targets.
 */
static inline int32_t
chaff_fast_floor_i32(float x)
{
	int32_t i = (int32_t)x;
	return (x < (float)i) ? (i - 1) : i;
}

/**
 * @brief Irrational-spaced fractional phase offset per octave in [0, 1).
 *
 * Prevents octave lattice lines from aligning across scales while preserving
 * exact torus wrap.
 */
static inline void
chaff_octave_phase(uint8_t shift, float *out_px, float *out_py)
{
	float k = (float)shift;
	float px = k * 0.381966011f;
	float py = k * 0.618033989f;
	*out_px = px - (float)chaff_fast_floor_i32(px);
	*out_py = py - (float)chaff_fast_floor_i32(py);
}

/**
 * @brief Single-octave 2D C2-quintic periodic gradient noise with exact
 * analytical world-space gradient.
 *
 * Input coordinate is split as exact integer world units (wx_i, wy_i) + float
 * offset (wx_f, wy_f) so precision remains full 24-bit intra-cell even at
 * Earth-scale coordinates (~10^9 wu).
 * Output value is strictly in [-1.0, +1.0]; (dx, dy) is in value-per-world-unit.
 */
static inline chaff_eval_t
chaff_grad_octave_2d(int32_t wx_i, float wx_f, int32_t wy_i, float wy_f,
                     uint8_t shift, uint32_t nx, uint32_t ny, uint32_t seed)
{
	const float SQRT2 = 1.41421356237f;
	const uint32_t step = 1u << shift;
	const uint32_t mask = step - 1u;
	const float inv_step = 1.0f / (float)step;

	int32_t dx_i = chaff_fast_floor_i32(wx_f);
	int32_t dy_i = chaff_fast_floor_i32(wy_f);
	float dx_f = wx_f - (float)dx_i;
	float dy_f = wy_f - (float)dy_i;
	int32_t tx = wx_i + dx_i;
	int32_t ty = wy_i + dy_i;

	int32_t rx = (int32_t)((uint32_t)tx & mask);
	int32_t ry = (int32_t)((uint32_t)ty & mask);
	int32_t cx0 = (tx - rx) >> shift;
	int32_t cy0 = (ty - ry) >> shift;

	float ph_x, ph_y;
	chaff_octave_phase(shift, &ph_x, &ph_y);
	float fx = ((float)rx + dx_f) * inv_step + ph_x;
	float fy = ((float)ry + dy_f) * inv_step + ph_y;
	if (fx >= 1.0f) { fx -= 1.0f; cx0 += 1; }
	if (fy >= 1.0f) { fy -= 1.0f; cy0 += 1; }

	int32_t x0 = chaff_wrap_cell_i32(cx0, nx);
	int32_t y0 = chaff_wrap_cell_i32(cy0, ny);
	int32_t x1 = (nx > 0u) ? ((x0 + 1 >= (int32_t)nx) ? 0 : (x0 + 1)) : (x0 + 1);
	int32_t y1 = (ny > 0u) ? ((y0 + 1 >= (int32_t)ny) ? 0 : (y0 + 1)) : (y0 + 1);

	uint32_t h00, h10, h01, h11;
#if defined(__wasm_simd128__)
	{
		v128_t vx = wasm_i32x4_make(x0, x1, x0, x1);
		v128_t vy = wasm_i32x4_make(y0, y0, y1, y1);
		uint32_t hc[4];
		wasm_v128_store(hc, chaff_hash2i_v128(vx, vy, seed));
		h00 = hc[0] & 63u; h10 = hc[1] & 63u;
		h01 = hc[2] & 63u; h11 = hc[3] & 63u;
	}
#else
	h00 = chaff_hash2i(x0, y0, seed) & 63u;
	h10 = chaff_hash2i(x1, y0, seed) & 63u;
	h01 = chaff_hash2i(x0, y1, seed) & 63u;
	h11 = chaff_hash2i(x1, y1, seed) & 63u;
#endif

	float g00x = s_chaff_grad64_x[h00], g00y = s_chaff_grad64_y[h00];
	float g10x = s_chaff_grad64_x[h10], g10y = s_chaff_grad64_y[h10];
	float g01x = s_chaff_grad64_x[h01], g01y = s_chaff_grad64_y[h01];
	float g11x = s_chaff_grad64_x[h11], g11y = s_chaff_grad64_y[h11];

	float fx1 = fx - 1.0f;
	float fy1 = fy - 1.0f;
	float v00 = g00x * fx  + g00y * fy;
	float v10 = g10x * fx1 + g10y * fy;
	float v01 = g01x * fx  + g01y * fy1;
	float v11 = g11x * fx1 + g11y * fy1;

	float ux  = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
	float uy  = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
	float dux = 30.0f * fx * fx * (fx * (fx - 2.0f) + 1.0f);
	float duy = 30.0f * fy * fy * (fy * (fy - 2.0f) + 1.0f);

	float k0 = v10 - v00;
	float k1 = v01 - v00;
	float k2 = v11 - v01 - k0;

	float val = SQRT2 * (v00 + k0 * ux + k1 * uy + k2 * ux * uy);

	float uxy = ux * uy;
	float gx_i = g00x + (g10x - g00x) * ux + (g01x - g00x) * uy + (g11x - g01x - g10x + g00x) * uxy;
	float gy_i = g00y + (g10y - g00y) * ux + (g01y - g00y) * uy + (g11y - g01y - g10y + g00y) * uxy;

	float scale_d = SQRT2 * inv_step;
	chaff_eval_t out;
	out.val = val;
	out.dx  = scale_d * (gx_i + dux * (k0 + k2 * uy));
	out.dy  = scale_d * (gy_i + duy * (k1 + k2 * ux));
	return out;
}

/**
 * @brief Evaluate the torus-periodic 2D domain warp vector w(p) and its 2x2
 * Jacobian J = [[1 + dwx/dx, dwx/dy], [dwy/dx, 1 + dwy/dy]].
 */
static inline void
chaff_surf_eval_warp(const chaff_surf_t *c,
                     int32_t wx_i, float wx_f, int32_t wy_i, float wy_f,
                     float step_wu,
                     float *out_wx, float *out_wy,
                     float *out_dwx_dx, float *out_dwx_dy,
                     float *out_dwy_dx, float *out_dwy_dy)
{
	float ox = 0.0f, oy = 0.0f;
	float dxx = 0.0f, dxy = 0.0f, dyx = 0.0f, dyy = 0.0f;

	if (!c || (c->flags & CHAFF_SURF_FLAG_NO_WARP) || c->warp_amp <= 0.0f ||
	    c->warp_min_shift > c->warp_max_shift) {
		*out_wx = 0.0f; *out_wy = 0.0f;
		*out_dwx_dx = 0.0f; *out_dwx_dy = 0.0f;
		*out_dwy_dx = 0.0f; *out_dwy_dy = 0.0f;
		return;
	}

	int n_oct = (int)c->warp_max_shift - (int)c->warp_min_shift + 1;
	if (n_oct > (int)CHAFF_SURF_MAX_OCTAVES) n_oct = (int)CHAFF_SURF_MAX_OCTAVES;
	float norm = 0.0f;
	float a = 1.0f;
	for (int i = 0; i < n_oct; i++) {
		norm += a;
		a *= 0.5f;
	}
	float amp = c->warp_amp / (norm > 0.0f ? norm : 1.0f);
	uint32_t seed_x = c->warp_seed;
	uint32_t seed_y = c->warp_seed ^ CHAFF_SURF_WARP_Y_SALT;

	for (int s = (int)c->warp_max_shift; s >= (int)c->warp_min_shift; s--) {
		float wl = (float)(1u << (unsigned)s);
		float w = chaff_lowpass_f(wl, step_wu);
		if (w <= 0.0f) break;
		float ea = amp * w;
		uint32_t nx = chaff_surf_axis_cells(c->period_nx, c->period_base_shift, (uint8_t)s);
		uint32_t ny = chaff_surf_axis_cells(c->period_ny, c->period_base_shift, (uint8_t)s);
		uint32_t sx = seed_x ^ ((uint32_t)s * CHAFF_SURF_SEED_PRIME + 1u);
		uint32_t sy = seed_y ^ ((uint32_t)s * CHAFF_SURF_SEED_PRIME + 1u);
		chaff_eval_t ex = chaff_grad_octave_2d(wx_i, wx_f, wy_i, wy_f, (uint8_t)s, nx, ny, sx);
		chaff_eval_t ey = chaff_grad_octave_2d(wx_i, wx_f, wy_i, wy_f, (uint8_t)s, nx, ny, sy);
		ox  += ex.val * ea;
		oy  += ey.val * ea;
		dxx += ex.dx  * ea;
		dxy += ex.dy  * ea;
		dyx += ey.dx  * ea;
		dyy += ey.dy  * ea;
		amp *= 0.5f;
	}

	*out_wx = ox;  *out_wy = oy;
	*out_dwx_dx = dxx; *out_dwx_dy = dxy;
	*out_dwy_dx = dyx; *out_dwy_dy = dyy;
}

/**
 * @brief Evaluate the continuous multi-scale surface at split (int32 + float)
 * world coordinates with Nyquist low-pass step @p step_wu (0.0f = unfiltered).
 */
static inline chaff_eval_t
chaff_surf_eval_split(const chaff_surf_t *c,
                      int32_t wx_i, float wx_f, int32_t wy_i, float wy_f,
                      float step_wu)
{
	chaff_eval_t out = { 0.0f, 0.0f, 0.0f };
	if (!c || c->min_shift > c->max_shift || c->base_amp == 0.0f)
		return out;

	float wox, woy, dwx_dx, dwx_dy, dwy_dx, dwy_dy;
	chaff_surf_eval_warp(c, wx_i, wx_f, wy_i, wy_f, step_wu,
	                     &wox, &woy, &dwx_dx, &dwx_dy, &dwy_dx, &dwy_dy);

	int32_t wox_i = chaff_fast_floor_i32(wox);
	int32_t woy_i = chaff_fast_floor_i32(woy);
	int32_t qx_i = wx_i + wox_i;
	int32_t qy_i = wy_i + woy_i;
	float qx_f = wx_f + (wox - (float)wox_i);
	float qy_f = wy_f + (woy - (float)woy_i);

	float amp = c->base_amp;
	float pers = (c->persistence > 0.0f) ? c->persistence : 0.5f;
	float rmix = c->ridge_mix;
	if (rmix < 0.0f) rmix = 0.0f;
	if (rmix > 1.0f) rmix = 1.0f;
	float reps = (c->ridge_eps > 1e-4f) ? c->ridge_eps : 0.06f;
	float reps2 = reps * reps;
	float sdamp = (c->slope_damp > 0.0f) ? c->slope_damp : 0.0f;

	float acc_val = 0.0f;
	float acc_gx = 0.0f;
	float acc_gy = 0.0f;

	int min_s = (int)c->min_shift;
	int max_s = (int)c->max_shift;
	if (max_s - min_s >= (int)CHAFF_SURF_MAX_OCTAVES)
		min_s = max_s - (int)CHAFF_SURF_MAX_OCTAVES + 1;

	for (int s = max_s; s >= min_s; s--) {
		float wl = (float)(1u << (unsigned)s);
		float w = chaff_lowpass_f(wl, step_wu);
		if (w <= 0.0f) break;

		uint32_t nx = chaff_surf_axis_cells(c->period_nx, c->period_base_shift, (uint8_t)s);
		uint32_t ny = chaff_surf_axis_cells(c->period_ny, c->period_base_shift, (uint8_t)s);
		uint32_t oct_seed = c->seed ^ ((uint32_t)s * CHAFF_SURF_SEED_PRIME + 1u);

		chaff_eval_t e = chaff_grad_octave_2d(qx_i, qx_f, qy_i, qy_f, (uint8_t)s, nx, ny, oct_seed);
		float v = e.val;
		float gx = e.dx;
		float gy = e.dy;

		if (rmix > 0.0f) {
			float sr = sqrtf(v * v + reps2);
			float r = (1.0f - sr) * 2.0f - 1.10f;
			float dr_dv = -2.0f * v / sr;
			float dv = (1.0f - rmix) + rmix * dr_dv;
			v = (1.0f - rmix) * v + rmix * r;
			gx *= dv;
			gy *= dv;
		}

		float damp = 1.0f;
		if (sdamp > 0.0f) {
			float g2 = acc_gx * acc_gx + acc_gy * acc_gy;
			damp = 1.0f / (1.0f + sdamp * g2);
		}

		float ea = amp * w * damp;
		acc_val += v  * ea;
		acc_gx  += gx * ea;
		acc_gy  += gy * ea;
		amp *= pers;
	}

	out.val = acc_val;
	out.dx  = acc_gx * (1.0f + dwx_dx) + acc_gy * dwy_dx;
	out.dy  = acc_gx * dwx_dy + acc_gy * (1.0f + dwy_dy);
	return out;
}

/** @brief Evaluate the continuous multi-scale surface at double-precision world coordinates (@p wx, @p wy). */
static inline chaff_eval_t
chaff_surf_eval(const chaff_surf_t *c, double wx, double wy, float step_wu)
{
	double ix = floor(wx);
	double iy = floor(wy);
	return chaff_surf_eval_split(c, (int32_t)ix, (float)(wx - ix),
	                             (int32_t)iy, (float)(wy - iy), step_wu);
}

/** @brief Evaluate the continuous multi-scale surface at integer world coordinates (@p wx, @p wy). */
static inline chaff_eval_t
chaff_surf_eval_i32(const chaff_surf_t *c, int32_t wx, int32_t wy, float step_wu)
{
	return chaff_surf_eval_split(c, wx, 0.0f, wy, 0.0f, step_wu);
}

/**
 * @brief Complementary sub-texel band-pass evaluator matching GLSL chaff_eval_surf_band.
 *
 * Evaluates strictly the octaves resolved between @p fine_step_wu and @p coarse_step_wu
 * using additive partition-of-unity weight max(0, L(lambda, fine) - L(lambda, coarse)).
 */
static inline chaff_eval_t
chaff_surf_eval_band_split(const chaff_surf_t *c,
                           int32_t wx_i, float wx_f, int32_t wy_i, float wy_f,
                           float fine_step_wu, float coarse_step_wu,
                           float seed_gx, float seed_gy)
{
	chaff_eval_t out = { 0.0f, 0.0f, 0.0f };
	if (!c || c->min_shift > c->max_shift || c->base_amp == 0.0f)
		return out;
	if (coarse_step_wu <= 0.0f || (fine_step_wu > 0.0f && fine_step_wu >= coarse_step_wu))
		return out;

	float wox, woy, dwx_dx, dwx_dy, dwy_dx, dwy_dy;
	chaff_surf_eval_warp(c, wx_i, wx_f, wy_i, wy_f, coarse_step_wu,
	                     &wox, &woy, &dwx_dx, &dwx_dy, &dwy_dx, &dwy_dy);

	int32_t wox_i = chaff_fast_floor_i32(wox);
	int32_t woy_i = chaff_fast_floor_i32(woy);
	int32_t qx_i = wx_i + wox_i;
	int32_t qy_i = wy_i + woy_i;
	float qx_f = wx_f + (wox - (float)wox_i);
	float qy_f = wy_f + (woy - (float)woy_i);

	float amp = c->base_amp;
	float pers = (c->persistence > 0.0f) ? c->persistence : 0.5f;
	float rmix = c->ridge_mix;
	if (rmix < 0.0f) rmix = 0.0f;
	if (rmix > 1.0f) rmix = 1.0f;
	float reps = (c->ridge_eps > 1e-4f) ? c->ridge_eps : 0.06f;
	float reps2 = reps * reps;
	float sdamp = (c->slope_damp > 0.0f) ? c->slope_damp : 0.0f;

	float band_val = 0.0f;
	float band_gx = 0.0f;
	float band_gy = 0.0f;

	int min_s = (int)c->min_shift;
	int max_s = (int)c->max_shift;
	if (max_s - min_s >= (int)CHAFF_SURF_MAX_OCTAVES)
		min_s = max_s - (int)CHAFF_SURF_MAX_OCTAVES + 1;

	for (int s = max_s; s >= min_s; s--) {
		float wl = (float)(1u << (unsigned)s);
		float wf = chaff_lowpass_f(wl, fine_step_wu);
		if (wf <= 0.0f) break;
		float wc = chaff_lowpass_f(wl, coarse_step_wu);
		float w = wf - wc;
		if (w > 0.0f) {
			uint32_t nx = chaff_surf_axis_cells(c->period_nx, c->period_base_shift, (uint8_t)s);
			uint32_t ny = chaff_surf_axis_cells(c->period_ny, c->period_base_shift, (uint8_t)s);
			uint32_t oct_seed = c->seed ^ ((uint32_t)s * CHAFF_SURF_SEED_PRIME + 1u);

			chaff_eval_t e = chaff_grad_octave_2d(qx_i, qx_f, qy_i, qy_f, (uint8_t)s, nx, ny, oct_seed);
			float v = e.val;
			float gx = e.dx;
			float gy = e.dy;

			if (rmix > 0.0f) {
				float sr = sqrtf(v * v + reps2);
				float r = (1.0f - sr) * 2.0f - 1.10f;
				float dr_dv = -2.0f * v / sr;
				float dv = (1.0f - rmix) + rmix * dr_dv;
				v = (1.0f - rmix) * v + rmix * r;
				gx *= dv;
				gy *= dv;
			}

			float damp = 1.0f;
			if (sdamp > 0.0f) {
				float tx = seed_gx + band_gx;
				float ty = seed_gy + band_gy;
				damp = 1.0f / (1.0f + sdamp * (tx * tx + ty * ty));
			}

			float ea = amp * w * damp;
			band_val += v  * ea;
			band_gx  += gx * ea;
			band_gy  += gy * ea;
		}
		amp *= pers;
	}

	out.val = band_val;
	out.dx  = band_gx * (1.0f + dwx_dx) + band_gy * dwy_dx;
	out.dy  = band_gx * dwx_dy + band_gy * (1.0f + dwy_dy);
	return out;
}

/** @brief Complementary sub-texel band-pass evaluator at double-precision world coordinates (@p wx, @p wy). */
static inline chaff_eval_t
chaff_surf_eval_band(const chaff_surf_t *c, double wx, double wy,
                     float fine_step_wu, float coarse_step_wu,
                     float seed_gx, float seed_gy)
{
	double ix = floor(wx);
	double iy = floor(wy);
	return chaff_surf_eval_band_split(c, (int32_t)ix, (float)(wx - ix),
	                                  (int32_t)iy, (float)(wy - iy),
	                                  fine_step_wu, coarse_step_wu,
	                                  seed_gx, seed_gy);
}

/** @brief 4-wide batch evaluator bit-exact with 4 calls to chaff_surf_eval_i32(). */
static inline void
chaff_surf_eval_i32_4x(const chaff_surf_t *c,
                       const int32_t wx[4], const int32_t wy[4],
                       float step_wu, chaff_eval_t out[4])
{
	if (!c || c->min_shift > c->max_shift || c->base_amp == 0.0f) {
		for (int i = 0; i < 4; i++) {
			out[i].val = 0.0f; out[i].dx = 0.0f; out[i].dy = 0.0f;
		}
		return;
	}

	float wox[4], woy[4], dxx[4], dxy[4], dyx[4], dyy[4];
	int32_t qx_i[4], qy_i[4];
	float qx_f[4], qy_f[4];
	for (int i = 0; i < 4; i++) {
		chaff_surf_eval_warp(c, wx[i], 0.0f, wy[i], 0.0f, step_wu,
		                     &wox[i], &woy[i], &dxx[i], &dxy[i], &dyx[i], &dyy[i]);
		int32_t wxi = chaff_fast_floor_i32(wox[i]);
		int32_t wyi = chaff_fast_floor_i32(woy[i]);
		qx_i[i] = wx[i] + wxi;
		qy_i[i] = wy[i] + wyi;
		qx_f[i] = wox[i] - (float)wxi;
		qy_f[i] = woy[i] - (float)wyi;
	}

	float amp = c->base_amp;
	float pers = (c->persistence > 0.0f) ? c->persistence : 0.5f;
	float rmix = c->ridge_mix;
	if (rmix < 0.0f) rmix = 0.0f;
	if (rmix > 1.0f) rmix = 1.0f;
	float reps = (c->ridge_eps > 1e-4f) ? c->ridge_eps : 0.06f;
	float reps2 = reps * reps;
	float sdamp = (c->slope_damp > 0.0f) ? c->slope_damp : 0.0f;

	float acc_val[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	float acc_gx[4]  = { 0.0f, 0.0f, 0.0f, 0.0f };
	float acc_gy[4]  = { 0.0f, 0.0f, 0.0f, 0.0f };

	int min_s = (int)c->min_shift;
	int max_s = (int)c->max_shift;
	if (max_s - min_s >= (int)CHAFF_SURF_MAX_OCTAVES)
		min_s = max_s - (int)CHAFF_SURF_MAX_OCTAVES + 1;

	for (int s = max_s; s >= min_s; s--) {
		float wl = (float)(1u << (unsigned)s);
		float w = chaff_lowpass_f(wl, step_wu);
		if (w <= 0.0f) break;

		uint32_t nx = chaff_surf_axis_cells(c->period_nx, c->period_base_shift, (uint8_t)s);
		uint32_t ny = chaff_surf_axis_cells(c->period_ny, c->period_base_shift, (uint8_t)s);
		uint32_t oct_seed = c->seed ^ ((uint32_t)s * CHAFF_SURF_SEED_PRIME + 1u);
		float aw = amp * w;

		for (int i = 0; i < 4; i++) {
			chaff_eval_t e = chaff_grad_octave_2d(qx_i[i], qx_f[i], qy_i[i], qy_f[i],
			                                      (uint8_t)s, nx, ny, oct_seed);
			float v = e.val;
			float gx = e.dx;
			float gy = e.dy;

			if (rmix > 0.0f) {
				float sr = sqrtf(v * v + reps2);
				float r = (1.0f - sr) * 2.0f - 1.10f;
				float dr_dv = -2.0f * v / sr;
				float dv = (1.0f - rmix) + rmix * dr_dv;
				v = (1.0f - rmix) * v + rmix * r;
				gx *= dv;
				gy *= dv;
			}

			float damp = 1.0f;
			if (sdamp > 0.0f) {
				float g2 = acc_gx[i] * acc_gx[i] + acc_gy[i] * acc_gy[i];
				damp = 1.0f / (1.0f + sdamp * g2);
			}

			float ea = aw * damp;
			acc_val[i] += v  * ea;
			acc_gx[i]  += gx * ea;
			acc_gy[i]  += gy * ea;
		}
		amp *= pers;
	}

	for (int i = 0; i < 4; i++) {
		out[i].val = acc_val[i];
		out[i].dx  = acc_gx[i] * (1.0f + dxx[i]) + acc_gy[i] * dyx[i];
		out[i].dy  = acc_gx[i] * dxy[i] + acc_gy[i] * (1.0f + dyy[i]);
	}
}

/** @brief Scanline row evaluator over a uniform X span [ox, ox + span_w] at constant @p wy. */
static inline void
chaff_surf_eval_row_i32(const chaff_surf_t *c,
                        int32_t wy, int32_t ox, int32_t span_w,
                        uint32_t count, float step_wu,
                        chaff_eval_t *out_row)
{
	if (!out_row || count == 0u) return;
	int32_t gdim = (count > 1u) ? (int32_t)(count - 1u) : 1;
	uint32_t col = 0u;
	for (; col + 4u <= count; col += 4u) {
		int32_t wx4[4];
		int32_t wy4[4] = { wy, wy, wy, wy };
		for (int k = 0; k < 4; k++) {
			wx4[k] = ox + (int32_t)(((int64_t)(col + (uint32_t)k) * span_w) / gdim);
		}
		chaff_surf_eval_i32_4x(c, wx4, wy4, step_wu, &out_row[col]);
	}
	for (; col < count; col++) {
		int32_t wx = ox + (int32_t)(((int64_t)col * span_w) / gdim);
		out_row[col] = chaff_surf_eval_i32(c, wx, wy, step_wu);
	}
}

/**
 * @brief O(1) strictly conservative value envelope [out_min, out_max] derived
 * directly from the surface descriptor.
 *
 * Guaranteed to contain chaff_surf_eval() for all (wx, wy).
 */
static inline void
chaff_surf_bounds(const chaff_surf_t *c, float step_wu,
                  float *out_min, float *out_max)
{
	if (!c || c->min_shift > c->max_shift || c->base_amp == 0.0f) {
		if (out_min) *out_min = 0.0f;
		if (out_max) *out_max = 0.0f;
		return;
	}

	float amp = c->base_amp;
	float pers = (c->persistence > 0.0f) ? c->persistence : 0.5f;
	float rmix = c->ridge_mix;
	if (rmix < 0.0f) rmix = 0.0f;
	if (rmix > 1.0f) rmix = 1.0f;
	float reps = (c->ridge_eps > 1e-4f) ? c->ridge_eps : 0.06f;

	float r_min = (1.0f - sqrtf(1.0f + reps * reps)) * 2.0f - 1.10f;
	float r_max = (1.0f - reps) * 2.0f - 1.10f;
	float v_min = (1.0f - rmix) * (-1.0f) + rmix * r_min;
	float v_max = (1.0f - rmix) * ( 1.0f) + rmix * r_max;
	if (v_min > 0.0f) v_min = 0.0f;
	if (v_max < 0.0f) v_max = 0.0f;

	float lo = 0.0f, hi = 0.0f;
	int min_s = (int)c->min_shift;
	int max_s = (int)c->max_shift;
	if (max_s - min_s >= (int)CHAFF_SURF_MAX_OCTAVES)
		min_s = max_s - (int)CHAFF_SURF_MAX_OCTAVES + 1;

	for (int s = max_s; s >= min_s; s--) {
		float wl = (float)(1u << (unsigned)s);
		float w = chaff_lowpass_f(wl, step_wu);
		if (w <= 0.0f) break;
		float a = fabsf(amp) * w;
		if (amp >= 0.0f) {
			lo += v_min * a;
			hi += v_max * a;
		} else {
			lo -= v_max * a;
			hi -= v_min * a;
		}
		amp *= pers;
	}

	if (out_min) *out_min = lo;
	if (out_max) *out_max = hi;
}

#ifdef __cplusplus
}
#endif

#endif /* TTYPT_CHAFF_SURF_H */
