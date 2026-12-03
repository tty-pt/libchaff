#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include <time.h>
#include <ttypt/chaff.h>
#include <ttypt/chaff_glsl.h>

static double now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static chaff_surf_t make_planet_surf(void)
{
	chaff_surf_t c;
	memset(&c, 0, sizeof(c));
	c.seed = 0x517CC1B7u;
	c.min_shift = 5;           /* 32 wu (~0.7 m) */
	c.max_shift = 21;          /* 2,097,152 wu (~46.6 km) */
	c.period_base_shift = 21;
	c.period_nx = 5;           /* 10,485,760 wu */
	c.period_ny = 4;           /*  8,388,608 wu */
	c.warp_seed = 0x9E3779B9u;
	c.warp_min_shift = 15;     /* 32,768 wu (~728 m) */
	c.warp_max_shift = 20;     /* 1,048,576 wu (~23.3 km) */
	c.warp_amp = 420000.0f;    /* ~9.3 km domain warp */
	c.base_amp = 75000.0f;     /* ~1,667 m macro base */
	c.persistence = 0.50f;
	c.ridge_mix = 0.45f;
	c.ridge_eps = 0.06f;
	c.slope_damp = 1.8f;
	return c;
}

int main(void)
{
	printf("=== Testing libchaff Continuous Multi-Scale Surface (chaff_surf.h) ===\n");

	/* 1. 64-direction gradient LUT accuracy vs trig formula used in GLSL */
	{
		for (int k = 0; k < 64; k++) {
			double a = (double)k * 0.09817477042468103;
			assert(fabs((double)s_chaff_grad64_x[k] - cos(a)) < 1e-6);
			assert(fabs((double)s_chaff_grad64_y[k] - sin(a)) < 1e-6);
			double len = (double)s_chaff_grad64_x[k] * s_chaff_grad64_x[k]
			           + (double)s_chaff_grad64_y[k] * s_chaff_grad64_y[k];
			assert(fabs(len - 1.0) < 1e-6);
		}
		printf("PASS: 64-direction unit gradient LUT matches GLSL cos/sin to < 1e-6\n");
	}

	/* 2. Exact integer torus periodicity (zero seam across wrap boundaries & negative coords) */
	{
		chaff_surf_t c = make_planet_surf();
		const int32_t W = 5 * (1 << 21); /* 10,485,760 */
		const int32_t H = 4 * (1 << 21); /*  8,388,608 */
		const float steps[4] = { 0.0f, 64.0f, 4096.0f, 180000.0f };
		for (int si = 0; si < 4; si++) {
			for (int i = 0; i < 64; i++) {
				int32_t x = (i * 173891) % W;
				int32_t y = (i * 139717) % H;
				chaff_eval_t e0  = chaff_surf_eval_i32(&c, x, y, steps[si]);
				chaff_eval_t ex  = chaff_surf_eval_i32(&c, x + W, y, steps[si]);
				chaff_eval_t ey  = chaff_surf_eval_i32(&c, x, y + H, steps[si]);
				chaff_eval_t exy = chaff_surf_eval_i32(&c, x - W, y - H, steps[si]);
				assert(e0.val == ex.val  && e0.dx == ex.dx  && e0.dy == ex.dy);
				assert(e0.val == ey.val  && e0.dx == ey.dx  && e0.dy == ey.dy);
				assert(e0.val == exy.val && e0.dx == exy.dx && e0.dy == exy.dy);
			}
		}
		printf("PASS: Exact bit-identical torus wrap across +/-W and +/-H at all LOD steps\n");
	}

	/* 3. Scalar vs 4x batch vs row scanline bit-exactness */
	{
		chaff_surf_t c = make_planet_surf();
		int32_t wx4[4] = { -123456, 77, 5000123, 10485759 };
		int32_t wy4[4] = { 42000, -999999, 3141592, 8388607 };
		chaff_eval_t out4[4];
		chaff_surf_eval_i32_4x(&c, wx4, wy4, 128.0f, out4);
		for (int i = 0; i < 4; i++) {
			chaff_eval_t ref = chaff_surf_eval_i32(&c, wx4[i], wy4[i], 128.0f);
			assert(out4[i].val == ref.val);
			assert(out4[i].dx  == ref.dx);
			assert(out4[i].dy  == ref.dy);
		}

		chaff_eval_t row[49];
		int32_t ox = -40960, oy = 123456, span = 160 * 16;
		chaff_surf_eval_row_i32(&c, oy, ox, span, 49u, 32.0f, row);
		for (uint32_t col = 0; col < 49u; col++) {
			int32_t wx = ox + (int32_t)(((int64_t)col * span) / 48);
			chaff_eval_t ref = chaff_surf_eval_i32(&c, wx, oy, 32.0f);
			assert(row[col].val == ref.val);
			assert(row[col].dx  == ref.dx);
			assert(row[col].dy  == ref.dy);
		}
		printf("PASS: Scalar, 4x batch, and 49-col row scanline are 100%% bit-exact\n");
	}

	/* 4. Exact analytical gradients vs central finite differences (with warp + smooth ridge) */
	{
		chaff_surf_t c = make_planet_surf();
		c.slope_damp = 0.0f; /* Zero slope damping => analytical gradient is 100% exact */
		c.min_shift = 8;
		c.max_shift = 11;
		c.warp_min_shift = 9;
		c.warp_max_shift = 11;
		c.warp_amp = 400.0f;
		c.base_amp = 100.0f;
		c.ridge_mix = 0.65f;

		const double eps = 0.5;
		double max_abs_err = 0.0, sum_g2 = 0.0;
		for (int i = 0; i < 40; i++) {
			double x = 100000.3 + i * 7919.7;
			double y = -50000.6 + i * 5381.3;
			chaff_eval_t e = chaff_surf_eval(&c, x, y, 0.0f);
			chaff_eval_t xp = chaff_surf_eval(&c, x + eps, y, 0.0f);
			chaff_eval_t xm = chaff_surf_eval(&c, x - eps, y, 0.0f);
			chaff_eval_t yp = chaff_surf_eval(&c, x, y + eps, 0.0f);
			chaff_eval_t ym = chaff_surf_eval(&c, x, y - eps, 0.0f);
			double ndx = ((double)xp.val - (double)xm.val) / (2.0 * eps);
			double ndy = ((double)yp.val - (double)ym.val) / (2.0 * eps);
			sum_g2 += ndx * ndx + ndy * ndy;
			double err = hypot((double)e.dx - ndx, (double)e.dy - ndy);
			if (err > max_abs_err) max_abs_err = err;
		}
		double rms_g = sqrt(sum_g2 / 40.0);
		double rel_err = max_abs_err / rms_g;
		assert(rel_err < 2e-3);
		printf("PASS: Analytical warped+ridged gradient matches central FD (max/RMS err = %.6f)\n", rel_err);
	}

	/* 5. Exact additive Nyquist partition of unity: L(coarse) + B(fine, coarse) == L(fine) */
	{
		chaff_surf_t c = make_planet_surf();
		c.slope_damp = 0.0f;
		c.warp_min_shift = 16; /* Fully resolved at both fine & coarse steps below */
		c.warp_max_shift = 20;

		const float pairs[4][2] = {
			{ 0.0f,    128.0f },
			{ 32.0f,   512.0f },
			{ 200.0f,  250.0f }, /* Near-equal ratio: tests zero double-counting bump */
			{ 1024.0f, 8192.0f }
		};
		double max_val_err = 0.0, max_grad_err = 0.0;
		for (int pi = 0; pi < 4; pi++) {
			float f_step = pairs[pi][0];
			float c_step = pairs[pi][1];
			for (int i = 0; i < 32; i++) {
				double x = 250000.25 + i * 31337.5;
				double y = 900000.75 + i * 19283.25;
				chaff_eval_t ef = chaff_surf_eval(&c, x, y, f_step);
				chaff_eval_t ec = chaff_surf_eval(&c, x, y, c_step);
				chaff_eval_t eb = chaff_surf_eval_band(&c, x, y, f_step, c_step, ec.dx, ec.dy);
				double ve = fabs((double)(ec.val + eb.val) - (double)ef.val);
				double ge = hypot((double)(ec.dx + eb.dx) - (double)ef.dx,
				                  (double)(ec.dy + eb.dy) - (double)ef.dy);
				if (ve > max_val_err) max_val_err = ve;
				if (ge > max_grad_err) max_grad_err = ge;
			}
			/* Zero-width band must be identically zero */
			chaff_eval_t ez = chaff_surf_eval_band(&c, 1234.0, 5678.0, c_step, c_step, 0.1f, -0.2f);
			assert(ez.val == 0.0f && ez.dx == 0.0f && ez.dy == 0.0f);
		}
		assert(max_val_err < 1e-2);
		assert(max_grad_err < 1e-4);
		printf("PASS: Additive Nyquist partition of unity exact (val err=%.6f, grad err=%.6f)\n",
		       max_val_err, max_grad_err);
	}

	/* 6. O(1) conservative bounds containment across 60,000 samples */
	{
		chaff_surf_t configs[3] = {
			make_planet_surf(),
			make_planet_surf(),
			make_planet_surf()
		};
		configs[0].ridge_mix = 0.0f; configs[0].slope_damp = 0.0f;
		configs[1].ridge_mix = 1.0f; configs[1].slope_damp = 0.0f;
		configs[2].ridge_mix = 0.5f; configs[2].slope_damp = 2.5f;

		for (int ci = 0; ci < 3; ci++) {
			float bmin = 0.0f, bmax = 0.0f;
			chaff_surf_bounds(&configs[ci], 0.0f, &bmin, &bmax);
			assert(bmin < bmax);
			uint32_t rng = 0x12345678u + (uint32_t)ci * 997u;
			float obs_min = 1e30f, obs_max = -1e30f;
			for (int k = 0; k < 20000; k++) {
				rng = rng * 1664525u + 1013904223u;
				int32_t x = (int32_t)(rng & 0x7FFFFFu);
				rng = rng * 1664525u + 1013904223u;
				int32_t y = (int32_t)(rng & 0x7FFFFFu);
				chaff_eval_t e = chaff_surf_eval_i32(&configs[ci], x, y, 0.0f);
				assert(e.val >= bmin - 1e-2f && e.val <= bmax + 1e-2f);
				if (e.val < obs_min) obs_min = e.val;
				if (e.val > obs_max) obs_max = e.val;
			}
			printf("PASS: O(1) bounds cfg[%d]: env=[%.1f, %.1f], obs=[%.1f, %.1f]\n",
			       ci, bmin, bmax, obs_min, obs_max);
		}
	}

	/* 7. UBO packing & GLSL surface contract string */
	{
		chaff_surf_t c = make_planet_surf();
		chaff_surf_ubo_t ubo;
		chaff_surf_pack_ubo(&c, &ubo);
		assert(sizeof(ubo) == 64);
		assert(ubo.u[0] == c.seed);
		assert(ubo.u[1] == c.warp_seed);
		assert(ubo.u[2] == c.period_nx);
		assert(ubo.u[3] == c.period_ny);
		assert(ubo.u[4] == c.min_shift);
		assert(ubo.u[5] == c.max_shift);
		assert(ubo.u[6] == c.period_base_shift);
		assert((ubo.u[7] & 0xFFu) == c.warp_min_shift);
		assert(((ubo.u[7] >> 8u) & 0xFFu) == c.warp_max_shift);
		assert(ubo.f[0] == c.warp_amp);
		assert(ubo.f[1] == c.base_amp);
		assert(ubo.f[2] == c.persistence);
		assert(ubo.f[3] == c.ridge_mix);

		assert(chaff_surf_axis_cells(2048u, 24u, 2u) == 0u);
		assert(chaff_surf_axis_cells(5u, 28u, 5u) == (5u << 23u));

		const char *glsl = CHAFF_GLSL_SURF_FN;
		assert(strstr(glsl, "chaff_hash2i") != NULL);
		assert(strstr(glsl, "chaff_grad64") != NULL);
		assert(strstr(glsl, "period_n > (0x7FFFFFFFu >> d)") != NULL);
		assert(strstr(glsl, "chaff_eval_surf(") != NULL);
		assert(strstr(glsl, "chaff_eval_surf_band(") != NULL);
		printf("PASS: UBO layout (64 bytes, std140) and GLSL surface shader contract verified\n");
	}

	/* 8. Throughput benchmark: 49x49 chunk at orbital LOD vs ground LOD */
	{
		chaff_surf_t c = make_planet_surf();
		chaff_eval_t row[49];
		double sink = 0.0;

		/* Orbital chunk: span = 4,194,304 wu -> step_wu ~ 87,381 wu (~4 octaves active) */
		double t0 = now_ms();
		for (int iter = 0; iter < 100; iter++) {
			for (int r = 0; r < 49; r++) {
				chaff_surf_eval_row_i32(&c, r * 87381, 0, 4194304, 49u, 87381.0f, row);
				sink += row[r & 31].val;
			}
		}
		double t_orb = (now_ms() - t0) / 100.0;

		/* Ground chunk (L0): span = 160 wu -> step_wu = 3.33 wu (all 17 octaves active) */
		double t1 = now_ms();
		for (int iter = 0; iter < 50; iter++) {
			for (int r = 0; r < 49; r++) {
				chaff_surf_eval_row_i32(&c, r * 3, 0, 160, 49u, 3.33f, row);
				sink += row[r & 31].val;
			}
		}
		double t_gnd = (now_ms() - t1) / 50.0;
		printf("BENCH: 49x49 chunk bake — orbital (band-limited): %.3f ms | ground (17-oct): %.3f ms (sink=%.1f)\n",
		       t_orb, t_gnd, sink * 1e-12);
	}

	printf("=== ALL CHAFF SURF TESTS PASSED ===\n");
	return 0;
}
