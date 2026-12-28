/* SPDX-License-Identifier: BSD-3-Clause */

#include "pffft/pffastconv_partitioned.h"
#include "pffft/pffft.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
  TAIL_HOP_FACTOR = 8,
  UNIFORM_MAX_PARTITIONS = 24
};

typedef struct {
  PFFFT_Setup *plan;
  size_t hop;
  size_t fft_size;
  size_t count;
  size_t slot;
  float *input;
  float *result;
  float *work;
  float *sum;
  float *filters;
  float *history;
} PartitionTier;

struct PFFASTCONV_Partitioned {
  PartitionTier head;
  PartitionTier tail;
  size_t filter_length;
  size_t tail_offset;
  size_t remaining;
  int started;
  int flushing;
};

static void reset_tier(PartitionTier *tier) {
  memset(tier->input, 0, tier->fft_size * sizeof(float));
  memset(tier->result, 0, tier->fft_size * sizeof(float));
  memset(tier->history, 0, tier->count * tier->fft_size * sizeof(float));
  tier->slot = 0;
}

static int setup_tier(PartitionTier *tier, const float *filter, size_t length, size_t hop) {
  const size_t fft_size = 2 * hop;
  const size_t count = 1 + (length - 1) / hop;
  /* Four work buffers and two spectra per partition, including enough room
   * for the alignment overhead of pffft_aligned_malloc. */
  const size_t max_buffers = (SIZE_MAX - 64 - sizeof(void *)) / sizeof(float) / fft_size;
  size_t k;
  float *buffers;
  const float scale = 1.0f / (float)fft_size;

  if (max_buffers < 4 || count > (max_buffers - 4) / 2) return 0;
  tier->plan = pffft_new_setup((int)fft_size, PFFFT_REAL);
  if (!tier->plan) return 0;
  buffers = (float *)pffft_aligned_malloc((4 + 2 * count) * fft_size * sizeof(float));
  if (!buffers) return 0;

  tier->hop = hop;
  tier->fft_size = fft_size;
  tier->count = count;
  tier->input = buffers;
  tier->result = tier->input + fft_size;
  tier->work = tier->result + fft_size;
  tier->sum = tier->work + fft_size;
  tier->filters = tier->sum + fft_size;
  tier->history = tier->filters + count * fft_size;
  for (k = 0; k < count; ++k) {
    size_t j;
    const size_t offset = k * hop;
    const size_t samples = length - offset < hop ? length - offset : hop;
    float *spectrum = tier->filters + k * fft_size;
    memcpy(tier->input, filter + offset, samples * sizeof(float));
    memset(tier->input + samples, 0, (fft_size - samples) * sizeof(float));
    pffft_transform(tier->plan, tier->input, spectrum, tier->work, PFFFT_FORWARD);
    for (j = 0; j < fft_size; ++j) spectrum[j] *= scale;
  }
  reset_tier(tier);
  return 1;
}

PFFASTCONV_Partitioned *
pffastconv_partitioned_new_setup(const float *filter, size_t filter_length, int block_size) {
  size_t block;
  size_t tail_hop;
  int use_tail;
  PFFASTCONV_Partitioned *setup;

  /* Keep the FFT lengths, byte counts inside FFT setup, and buffer strides
   * representable on platforms with 32-bit int and size_t. */
  if (!filter || filter_length == 0 || filter_length > SIZE_MAX / sizeof(float) ||
      block_size < 1 || (block_size & (block_size - 1)) != 0 ||
      (size_t)block_size > INT_MAX / (2 * sizeof(float))) return NULL;

  block = (size_t)block_size;
  tail_hop = block * TAIL_HOP_FACTOR;
  if (!pffft_is_valid_size((int)(2 * block), PFFFT_REAL)) return NULL;
  /* For shorter filters, the extra large transform costs more than
   * processing all partitions at the callback hop. */
  use_tail = (filter_length - 1) / block >= UNIFORM_MAX_PARTITIONS;
  if (use_tail &&
      (tail_hop > INT_MAX / (2 * sizeof(float)) ||
       !pffft_is_valid_size((int)(2 * tail_hop), PFFFT_REAL))) return NULL;

  setup = (PFFASTCONV_Partitioned *)calloc(1, sizeof(*setup));
  if (!setup) return NULL;
  setup->filter_length = filter_length;
  if (!setup_tier(&setup->head, filter, use_tail ? tail_hop : filter_length, block) ||
      (use_tail &&
       !setup_tier(&setup->tail, filter + tail_hop, filter_length - tail_hop, tail_hop))) {
    pffastconv_partitioned_destroy_setup(setup);
    return NULL;
  }
  return setup;
}

static void stage_block(float *dest, size_t block, const float *input, size_t count) {
  if (count != 0) memcpy(dest, input, count * sizeof(float));
  if (count < block) memset(dest + count, 0, (block - count) * sizeof(float));
}

static void transform_tier(PartitionTier *tier) {
  const size_t fft_size = tier->fft_size;
  size_t k;
  size_t slot = tier->slot;

  pffft_transform(tier->plan, tier->input, tier->history + slot * fft_size,
                  tier->work, PFFFT_FORWARD);
  pffft_zconvolve(tier->plan, tier->history + slot * fft_size, tier->filters, tier->sum);
  for (k = 1; k < tier->count; ++k) {
    slot = slot == 0 ? tier->count - 1 : slot - 1;
    pffft_zconvolve_accumulate(tier->plan, tier->history + slot * fft_size,
                              tier->filters + k * fft_size, tier->sum, 1.0f);
  }
  pffft_transform(tier->plan, tier->sum, tier->result, tier->work, PFFFT_BACKWARD);
  if (++tier->slot == tier->count) tier->slot = 0;
  memcpy(tier->input, tier->input + tier->hop, tier->hop * sizeof(float));
}

static void process_block(PFFASTCONV_Partitioned *setup, const float *input, size_t input_count,
                          float *output, size_t output_count) {
  PartitionTier *head = &setup->head;
  PartitionTier *tail = &setup->tail;
  const size_t block = head->hop;
  const size_t offset = setup->tail_offset;

  /* Copy to both tiers before touching the caller's output for in-place use. */
  stage_block(head->input + block, block, input, input_count);
  if (tail->plan) stage_block(tail->input + tail->hop + offset, block, input, input_count);

  transform_tier(head);
  if (tail->plan) {
    const float *delayed = tail->result + tail->hop + offset;
    size_t i;
    /* The tail's first tap is delayed by its hop. Use its previous
     * result for this group, then prepare the next group's contribution. */
    for (i = 0; i < output_count; ++i) output[i] = head->result[block + i] + delayed[i];
    setup->tail_offset = offset + block;
    if (setup->tail_offset == tail->hop) {
      transform_tier(tail);
      setup->tail_offset = 0;
    }
  } else {
    memcpy(output, head->result + block, output_count * sizeof(float));
  }
}

int pffastconv_partitioned_process(PFFASTCONV_Partitioned *setup,
                                  const float *input, float *output) {
  if (!setup || !input || !output || setup->flushing) return 0;
  process_block(setup, input, setup->head.hop, output, setup->head.hop);
  setup->started = 1;
  return 1;
}

size_t pffastconv_partitioned_flush(PFFASTCONV_Partitioned *setup, const float *input,
                                   size_t input_count, float *output) {
  size_t pending, produced;
  if (!setup || input_count > setup->head.hop ||
      (input_count && (!input || setup->flushing))) return 0;

  if (setup->flushing) pending = setup->remaining;
  else pending = setup->started || input_count ? input_count + setup->filter_length - 1 : 0;
  if (pending != 0 && !output) return 0;

  setup->flushing = 1;
  if (pending == 0) return 0;
  produced = pending < setup->head.hop ? pending : setup->head.hop;
  process_block(setup, input, input_count, output, produced);
  setup->remaining = pending - produced;
  return produced;
}

void pffastconv_partitioned_reset(PFFASTCONV_Partitioned *setup) {
  if (!setup) return;
  reset_tier(&setup->head);
  if (setup->tail.plan) reset_tier(&setup->tail);
  setup->tail_offset = 0;
  setup->remaining = 0;
  setup->started = 0;
  setup->flushing = 0;
}

void pffastconv_partitioned_destroy_setup(PFFASTCONV_Partitioned *setup) {
  if (!setup) return;
  if (setup->tail.plan) pffft_destroy_setup(setup->tail.plan);
  pffft_aligned_free(setup->tail.input);
  if (setup->head.plan) pffft_destroy_setup(setup->head.plan);
  pffft_aligned_free(setup->head.input);
  free(setup);
}
