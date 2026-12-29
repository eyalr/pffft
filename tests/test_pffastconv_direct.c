/* pffastconv with PFFASTCONV_DIRECT_INP and PFFASTCONV_DIRECT_OUT, which
   test_pffastconv does not set, and calls that mix different flush sizes. */

#include "pffft/pffastconv.h"

#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

#define FILTER_LEN 16
#define BLOCK_LEN 64

static int test_block(int flags, const char *name, int shift) {
  const int channels = (flags & PFFASTCONV_CPLX_INP_OUT) ? 2 : 1;
  float h[FILTER_LEN];
  int blockLen = BLOCK_LEN, numOut, i, k, errors = 0;
  PFFASTCONV_Setup *s;
  float *input, *x, *y;

  for (k = 0; k < FILTER_LEN; ++k)
    h[k] = (float)(k % 3) - 0.75f;
  s = pffastconv_new_setup(h, FILTER_LEN, &blockLen, flags);
  if (!s) {
    printf("%s: no setup\n", name);
    return 1;
  }
  /* DIRECT_INP: aligned input of blockLen samples; DIRECT_OUT: aligned output of as many */
  input = pffastconv_malloc((channels * blockLen + shift) * sizeof(float));
  y = pffastconv_malloc(channels * blockLen * sizeof(float));
  if (!input || !y) {
    pffastconv_free(input);
    pffastconv_free(y);
    pffastconv_destroy_setup(s);
    return 1;
  }
  x = input + shift;
  for (i = 0; i < channels * blockLen; ++i)
    x[i] = (float)((i * 7) % 11) - 5.f;

  /* With no direct output, only the valid prefix may be written. */
  y[channels * (blockLen - FILTER_LEN + 1)] = 12345.f;
  numOut = pffastconv_apply(s, x, blockLen, y, 1);
  if (!(flags & PFFASTCONV_DIRECT_OUT) &&
      y[channels * (blockLen - FILTER_LEN + 1)] != 12345.f) {
    printf("%s: write past valid output\n", name);
    ++errors;
  }
  if (numOut != blockLen - FILTER_LEN + 1) {
    printf("%s: %d outputs, expected %d\n", name, numOut, blockLen - FILTER_LEN + 1);
    ++errors;
  }
  for (i = 0; i < channels * numOut; ++i) {
    double ref = 0;
    for (k = 0; k < FILTER_LEN; ++k)
      ref += (double)x[i + channels * k] * h[FILTER_LEN - 1 - k];
    if (fabs(y[i] - ref) > 1e-4) {
      printf("%s: y[%d] = %g, expected %g\n", name, i, y[i], ref);
      ++errors;
      break;
    }
  }
  pffastconv_free(y);
  pffastconv_free(input);
  pffastconv_destroy_setup(s);
  return errors;
}

static int test(int flags, const char *name) {
  int errors = test_block(flags, name, 0);
  if (!(flags & PFFASTCONV_DIRECT_INP))
    errors += test_block(flags, name, 1);
  return errors;
}

static int test_complex_blocks(int taps, int flags) {
  const float guard = 12345.f;
  float h[FILTER_LEN];
  int blockLen = 1, k, errors = 0;
  PFFASTCONV_Setup *s;

  for (k = 0; k < taps; ++k)
    h[k] = (float)((k * 3) % 11 - 4) / 8;
  flags |= PFFASTCONV_CPLX_INP_OUT | PFFASTCONV_CPLX_SINGLE_FFT;
  s = pffastconv_new_setup(h, taps, &blockLen, flags);
  if (!s) {
    printf("complex blocks: no setup for %d taps, flags %d\n", taps, flags);
    return 1;
  }

  const int step = blockLen - taps + 1;
  const int lengths[] = {taps - 1, blockLen - 1, blockLen, blockLen + 1, 2 * blockLen + 3};
  for (k = 0; k < (int)(sizeof(lengths) / sizeof(lengths[0])); ++k) {
    const int length = lengths[k];
    float *src = pffastconv_malloc((size_t)(2 * length + 1) * sizeof(float));
    float *dst = pffastconv_malloc((size_t)(2 * length + 3) * sizeof(float));
    int i, flush;

    if (!src || !dst) {
      pffastconv_free(dst);
      pffastconv_free(src);
      ++errors;
      break;
    }
    /* Offset each allocation by a float to exercise the unaligned path. */
    for (i = 0; i < 2 * length; ++i)
      src[i + 1] = (float)((i * 7) % 19 - 9) / 4;

    for (flush = 0; flush <= 1; ++flush) {
      const int expected = flush ? length - taps + 1 :
                           length < blockLen ? 0 : ((length - blockLen) / step + 1) * step;
      float *output = dst + 1;

      for (i = 0; i < 2 * length + 3; ++i)
        dst[i] = guard;
      if (pffastconv_apply(s, src + 1, length, output, flush) != expected || dst[0] != guard) {
        printf("complex blocks: output count or head guard (%d taps, length %d, flush %d)\n",
               taps, length, flush);
        ++errors;
        continue;
      }
      for (i = 0; i < 2 * expected; ++i) {
        double ref = 0;
        int j;
        for (j = 0; j < taps; ++j) {
          const int tap = flags & PFFASTCONV_CORRELATION ? j : taps - 1 - j;
          ref += (double)src[i + 2 * j + 1] * h[tap];
        }
        if (!(fabs(output[i] - ref) < 1e-4)) {
          printf("complex blocks: %d taps, length %d, flush %d, y[%d] = %g, expected %g\n",
                 taps, length, flush, i, output[i], ref);
          ++errors;
          break;
        }
      }
      for (i = 2 * expected; i < 2 * length + 2; ++i) {
        if (output[i] != guard) {
          printf("complex blocks: write past output (%d taps, length %d, flush %d)\n",
                 taps, length, flush);
          ++errors;
          break;
        }
      }
    }
    pffastconv_free(dst);
    pffastconv_free(src);
  }
  pffastconv_destroy_setup(s);
  return errors;
}

static float coefficient(int index) {
  uint32_t bits = ((uint32_t)index + 1) * UINT32_C(0x9e3779b9);
  return ((int)(bits >> 16) - 32768) * (1.0f / (32768 * 8192));
}

static int test_mixed_flush(int taps, int flags, int firstOutput) {
  int blockLen = 128, i, k, errors = 0;
  PFFASTCONV_Setup *s = NULL;
  float *h = pffastconv_malloc((size_t)taps * sizeof(float));
  float *x = NULL, *y = NULL;
  uint32_t bits = 1234567;

  if (h) {
    for (i = 0; i < taps; ++i)
      h[i] = coefficient(i);
    s = pffastconv_new_setup(h, taps, &blockLen, flags);
    pffastconv_free(h);
  }
  if (s) {
    x = pffastconv_malloc((size_t)(2 * blockLen + 1) * sizeof(float));
    y = pffastconv_malloc((size_t)(2 * blockLen + 2) * sizeof(float));
  }
  if (!s || !x || !y) {
    printf("mixed flush: setup or allocation failed\n");
    ++errors;
  } else {
    const int mixed[] = {blockLen, taps+127, taps+127, taps, taps+511,
                         2*blockLen, taps+512, taps+1023, taps+1024, taps+1025, taps+1026, taps+1536,
                         taps+1539, taps+2047, taps+127};
    const int large[] = {taps-1, taps+firstOutput-1, taps+127, taps+1538, taps+1539,
                         taps+2046, taps+2047, taps+2048, taps+2051, taps+2052,
                         taps+3077, taps+3078, taps+4095, taps+4096, taps+4606,
                         taps+4607, taps+4608, blockLen, taps+127};
    const int *lengths = firstOutput ? large : mixed;
    const int cases = firstOutput ? sizeof(large) / sizeof(large[0]) : sizeof(mixed) / sizeof(mixed[0]);
    for (i = 0; i <= 2 * blockLen; ++i) {
      bits = bits * UINT32_C(1664525) + UINT32_C(1013904223);
      x[i] = ((int)(bits >> 16) - 32768) * (1.0f / 32768);
    }
    for (k = 0; k < cases; ++k) {
      const float *input = x + (k % 2);
      float *output = y + 1;
      const int flush = firstOutput || k >= 2;
      const int expected = flush ? lengths[k]-taps+1 : k == 0 ? blockLen-taps+1 : 0;
      const int stride = expected > 512 || (firstOutput && expected > 31) ? expected / 31 : 1;
      output[expected] = 17.0f;
      if (pffastconv_apply(s, input, lengths[k], output, flush) != expected ||
          output[expected] != 17.0f) {
        printf("mixed flush: invalid output range (%d taps, case %d)\n", taps, k);
        ++errors;
        break;
      }
      for (i = 0; i < expected; i += stride) {
        double ref = 0;
        int j;
        for (j = 0; j < taps; ++j) {
          const int tap = flags & PFFASTCONV_CORRELATION ? j : taps - 1 - j;
          ref += (double)input[i + j] * coefficient(tap);
        }
        if (!(fabs(output[i] - ref) < 2e-6)) {
          printf("mixed flush: %d taps, case %d, y[%d] = %g, expected %g\n",
                 taps, k, i, output[i], ref);
          ++errors;
          break;
        }
      }
    }
  }
  pffastconv_free(y);
  pffastconv_free(x);
  pffastconv_destroy_setup(s);
  return errors;
}

/* The large-block fallback uses its mutable input as work for this one
   transform layout. Check that assumption against separate buffers on
   every four-lane variant this machine can run, even if it normally splits. */
static int test_work_input(void) {
  enum { N = 262144 };
  const size_t bytes = N * sizeof(float);
  pffft_tuning_t tuning;
  int variant, errors = 0;
  float *input, *expected, *work;
  if (pffft_simd_size() != 4)
    return 0;
  input = pffft_aligned_malloc(bytes);
  expected = pffft_aligned_malloc(bytes);
  work = pffft_aligned_malloc(bytes);
  pffft_default_tuning(&tuning, sizeof(tuning));
  tuning.split_max_real = bytes;
  if (!input || !expected || !work)
    ++errors;
  for (variant = 0; !errors && (!variant || pffft_variant_name(variant)); ++variant) {
    PFFFT_Setup *plan;
    int direction;
    tuning.variant = variant;
    plan = pffft_new_setup_tuned(N, PFFFT_REAL, &tuning);
    if (!plan) {
      if (!variant)
        ++errors;
      continue;
    }
    for (direction = PFFFT_FORWARD; direction <= PFFFT_BACKWARD; ++direction) {
      const pffft_direction_t d = (pffft_direction_t)direction;
      uint32_t bits = 1234567;
      int i;
      for (i = 0; i < N; ++i) {
        bits = bits * UINT32_C(1664525) + UINT32_C(1013904223);
        input[i] = ((int)(bits >> 16) - 32768) * (1.0f / 32768);
      }
      pffft_transform(plan, input, expected, work, d);
      pffft_transform(plan, input, work, input, d);
      if (memcmp(expected, work, bytes)) {
        printf("work input mismatch: variant %d, direction %d\n", variant, direction);
        ++errors;
      }
    }
    pffft_destroy_setup(plan);
  }
  pffft_aligned_free(work);
  pffft_aligned_free(expected);
  pffft_aligned_free(input);
  return errors;
}

int main(void) {
  int errors = 0;
  errors += test(0, "no flags");
  errors += test(PFFASTCONV_DIRECT_INP, "DIRECT_INP");
  errors += test(PFFASTCONV_DIRECT_OUT, "DIRECT_OUT");
  errors += test(PFFASTCONV_DIRECT_INP | PFFASTCONV_DIRECT_OUT, "DIRECT_INP|DIRECT_OUT");
  errors += test(PFFASTCONV_CPLX_INP_OUT, "complex, separate transforms");
  errors += test(PFFASTCONV_CPLX_INP_OUT | PFFASTCONV_CPLX_SINGLE_FFT, "complex, interleaved");
  errors += test(PFFASTCONV_CPLX_INP_OUT | PFFASTCONV_CPLX_SINGLE_FFT |
                 PFFASTCONV_DIRECT_INP | PFFASTCONV_DIRECT_OUT, "complex, direct interleaved");
  errors += test(128, "unknown flag");
  errors += test_complex_blocks(2, 0);
  errors += test_complex_blocks(13, 0);
  errors += test_complex_blocks(13, PFFASTCONV_CORRELATION);
  errors += test_mixed_flush(16001, 0, 0);
  errors += test_mixed_flush(16385, 0, 0);
  errors += test_mixed_flush(16386, 256, 0);
  errors += test_mixed_flush(32768, PFFASTCONV_CORRELATION, 0);
  errors += test_mixed_flush(96000, 0, 3078);
  errors += test_mixed_flush(96000, 128, 3079);
  errors += test_mixed_flush(96000, 256, 4609);
  errors += test_mixed_flush(95232, PFFASTCONV_CORRELATION, 4097);
  errors += test_mixed_flush(95233, 0, 4608);
  errors += test_work_input();
  printf("%s\n", errors ? "FAILED" : "passed");
  return errors ? 1 : 0;
}
