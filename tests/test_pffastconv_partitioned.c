/* SPDX-License-Identifier: BSD-3-Clause */

#undef NDEBUG
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pffft/pffastconv_partitioned.h"

static uint32_t seed = 345678u;

static float sample(void) {
  seed ^= seed << 13;
  seed ^= seed >> 17;
  seed ^= seed << 5;
  return (float)((int)(seed >> 16) - 32768) / 65536.0f;
}

static void compare(float output, double reference) {
  if (!(fabs((double)output - reference) <= 2e-5 * (1.0 + fabs(reference)))) {
    fprintf(stderr, "Output %.9g differs from direct reference %.12g\n", output, reference);
    abort();
  }
}

static void run(PFFASTCONV_Partitioned *setup, const float *input, size_t length,
                const float *filter, size_t taps, size_t block, int in_place) {
  const size_t count = length == 0 ? 0 : length + taps - 1;
  double *ref = (double *)calloc(count + 1, sizeof(*ref));
  float *in = (float *)malloc(block * sizeof(*in));
  float *out = in_place ? in : (float *)malloc(block * sizeof(*out));
  size_t offset = 0;
  size_t i, k;
  size_t produced, left;
  assert(ref && in && out);

  for (i = 0; i < length; ++i) {
    if (input[i] == 0.0f) continue;
    for (k = 0; k < taps; ++k) ref[i + k] += (double)input[i] * filter[k];
  }

  /* Leave a full block to flush when the input length is a multiple. */
  while (length - offset > block) {
    memcpy(in, input + offset, block * sizeof(*in));
    assert(pffastconv_partitioned_process(setup, in, out) == 1);
    for (i = 0; i < block; ++i) compare(out[i], ref[offset + i]);
    offset += block;
  }

  left = length - offset;
  for (i = 0; i < block; ++i) out[i] = -1234.0f;
  if (left != 0) memcpy(in, input + offset, left * sizeof(*in));
  produced = pffastconv_partitioned_flush(setup, left ? in : NULL, left, out);
  for (;;) {
    const size_t expect = count - offset < block ? count - offset : block;
    assert(produced == expect);
    for (i = 0; i < produced; ++i) compare(out[i], ref[offset + i]);
    for (; i < block; ++i) {
      if (in_place && i < left) assert(out[i] == input[offset + i]);
      else assert(out[i] == -1234.0f);
    }
    offset += produced;
    if (!produced) break;
    if (left) assert(pffastconv_partitioned_flush(setup, in, left, out) == 0);
    assert(pffastconv_partitioned_process(setup, in, out) == 0);
    left = 0;
    for (i = 0; i < block; ++i) out[i] = -1234.0f;
    produced = pffastconv_partitioned_flush(setup, NULL, 0, out);
  }
  assert(offset == count);
  assert(pffastconv_partitioned_flush(setup, NULL, 0, out) == 0);
  free(ref);
  free(in);
  if (!in_place) free(out);
}

static void test_filter(int block, size_t taps) {
  const size_t length = (size_t)block * 19 + 7;
  PFFASTCONV_Partitioned *setup;
  float *h = (float *)malloc(taps * sizeof(*h));
  float *x = (float *)malloc(length * sizeof(*x));
  float *out = (float *)malloc((size_t)block * sizeof(*out));
  size_t i;

  assert(h && x && out);
  for (i = 0; i < taps; ++i) h[i] = sample() / 32.0f;
  h[taps - 1] = 0.375f;
  setup = pffastconv_partitioned_new_setup(h, taps, block);
  assert(setup);

  assert(pffastconv_partitioned_flush(setup, x, (size_t)block + 1, out) == 0);
  assert(pffastconv_partitioned_flush(setup, NULL, 1, out) == 0);
  assert(pffastconv_partitioned_flush(setup, x, 1, NULL) == 0);
  assert(pffastconv_partitioned_process(setup, NULL, out) == 0);
  assert(pffastconv_partitioned_process(setup, x, NULL) == 0);
  run(setup, x, 0, h, taps, block, 0);

  pffastconv_partitioned_reset(setup);
  x[0] = 1.0f;
  run(setup, x, 1, h, taps, block, 1);

  pffastconv_partitioned_reset(setup);
  for (i = 0; i < length; ++i) x[i] = sample();
  /* Leave both a completed tail transform and an unfinished group. */
  for (i = 0; i < 9; ++i) {
    assert(pffastconv_partitioned_process(setup, x + i*block, out) == 1);
  }
  pffastconv_partitioned_reset(setup);
  memset(x, 0, length * sizeof(*x));
  run(setup, x, (size_t)block * 3, h, taps, block, 0);

  pffastconv_partitioned_reset(setup);
  x[block - 1] = 0.625f;
  x[block] = -0.25f;
  x[8*block - 1] = -0.5f;
  x[8*block] = 0.875f;
  x[length - 1] = 0.5f;
  run(setup, x, length, h, taps, block, 1);

  pffastconv_partitioned_reset(setup);
  for (i = 0; i < (size_t)block * 5 + 3; ++i) x[i] = sample();
  run(setup, x, (size_t)block * 5 + 3, h, taps, block, 0);
  pffastconv_partitioned_destroy_setup(setup);

  memset(h, 0, taps * sizeof(*h));
  setup = pffastconv_partitioned_new_setup(h, taps, block);
  assert(setup);
  run(setup, x, (size_t)block + 3, h, taps, block, 1);
  pffastconv_partitioned_destroy_setup(setup);
  free(out);
  free(h);
  free(x);
}

/* Check a flush started without a final input block, and the minimum
 * allowed output capacity for a final partial block. */
static void test_short_buffers(void) {
  const float filter[] = {1.0f, 0.5f, -0.25f};
  float in_place[128] = {0};
  float tail[2];
  PFFASTCONV_Partitioned *setup = pffastconv_partitioned_new_setup(filter, 3, 128);
  assert(setup);
  in_place[127] = 0.75f;
  assert(pffastconv_partitioned_process(setup, in_place, in_place) == 1);
  compare(in_place[127], 0.75);
  assert(pffastconv_partitioned_flush(setup, NULL, 0, tail) == 2);
  compare(tail[0], 0.375);
  compare(tail[1], -0.1875);
  assert(pffastconv_partitioned_flush(setup, NULL, 0, NULL) == 0);
  pffastconv_partitioned_destroy_setup(setup);

  setup = pffastconv_partitioned_new_setup(filter, 1, 128);
  assert(setup);
  tail[0] = 0.375f;
  tail[1] = -124.0f;
  assert(pffastconv_partitioned_flush(setup, tail, 1, tail) == 1);
  compare(tail[0], 0.375);
  assert(tail[1] == -124.0f);
  pffastconv_partitioned_destroy_setup(setup);
}

int main(void) {
  const float tap = 1.0f;
  const int blocks[] = {64, 128, 512};
  size_t i, j;
  assert(!pffastconv_partitioned_new_setup(NULL, 1, 128));
  assert(!pffastconv_partitioned_new_setup(&tap, 0, 128));
  assert(!pffastconv_partitioned_new_setup(&tap, SIZE_MAX, 128));
  assert(!pffastconv_partitioned_new_setup(&tap, 1, 0));
  assert(!pffastconv_partitioned_new_setup(&tap, 1, -128));
  assert(!pffastconv_partitioned_new_setup(&tap, 1, 127));
  assert(!pffastconv_partitioned_new_setup(&tap, 1, INT_MAX));
  pffastconv_partitioned_reset(NULL);
  pffastconv_partitioned_destroy_setup(NULL);

  for (i = 0; i < sizeof(blocks)/sizeof(blocks[0]); ++i) {
    const size_t b = (size_t)blocks[i];
    const size_t lengths[] = {
      1, b-1, b, b+1, 8*b-1, 8*b, 8*b+1, 16*b+3, 24*b-1, 24*b, 24*b+1, 65537
    };
    for (j = 0; j < sizeof(lengths)/sizeof(lengths[0]); ++j)
      test_filter(blocks[i], lengths[j]);
  }
  test_short_buffers();
  puts("Partitioned FIR passed direct convolution, tail, reset, and in-place checks");
  return 0;
}
