/* SPDX-License-Identifier: BSD-3-Clause */

#ifndef PFFASTCONV_PARTITIONED_H
#define PFFASTCONV_PARTITIONED_H

#include <stddef.h>

#ifndef PFFASTCONV_PARTITIONED_EXPORT
  #ifdef PFFASTCONV_PARTITIONED_STATIC_DEFINE
    #define PFFASTCONV_PARTITIONED_EXPORT
  #elif defined(_WIN32) || defined(__CYGWIN__)
    #ifdef PFFASTCONV_PARTITIONED_EXPORTS
      #define PFFASTCONV_PARTITIONED_EXPORT __declspec(dllexport)
    #else
      #define PFFASTCONV_PARTITIONED_EXPORT __declspec(dllimport)
    #endif
  #elif defined(PFFASTCONV_PARTITIONED_EXPORTS) && (defined(__GNUC__) || defined(__clang__))
    #define PFFASTCONV_PARTITIONED_EXPORT __attribute__((visibility("default")))
  #else
    #define PFFASTCONV_PARTITIONED_EXPORT
  #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PFFASTCONV_Partitioned PFFASTCONV_Partitioned;

/*
 * Set up a single-channel, real, float FIR with a fixed block size and
 * zero-initialized history. filter[0] is the zero-delay tap. The filter
 * can be discarded after setup. block_size must be a power of two with
 * a supported real FFT size of 2 * block_size (also 16 * block_size
 * when the filter spans more than 24 blocks). Returns NULL for invalid sizes,
 * a NULL filter, an empty filter, or an allocation failure.
 *
 * Processing uses only the current input and previous history. There is
 * no additional FFT blocking latency beyond the caller's block size.
 * Each instance is for one stream and must not be used concurrently.
 */
PFFASTCONV_PARTITIONED_EXPORT PFFASTCONV_Partitioned *
pffastconv_partitioned_new_setup(const float *filter, size_t filter_length, int block_size);

/*
 * Process exactly block_size samples, writing exactly block_size samples.
 * Input and output need only natural float alignment and may be the same
 * buffer. Returns 1 on success or 0 for NULL arguments or after flushing
 * has started. Does not allocate.
 */
PFFASTCONV_PARTITIONED_EXPORT int
pffastconv_partitioned_process(PFFASTCONV_Partitioned *setup,
                                const float *input, float *output);

/*
 * Finish a stream. On the first call, input_count (0 through block_size)
 * is the number of final samples, with input allowed to be NULL when
 * input_count is zero. On subsequent calls, pass NULL and zero to drain
 * the remaining FIR tail. Writes and returns up to block_size samples,
 * with an empty stream producing none. For a nonempty stream the total
 * output count, including the processed blocks, is the input count plus
 * filter_length - 1. The output buffer must hold block_size floats, or
 * the remaining output count if it is smaller. Input and output may be
 * the same buffer. Returns 0 when finished or for invalid arguments,
 * without consuming input on invalid calls. Does not allocate.
 */
PFFASTCONV_PARTITIONED_EXPORT size_t
pffastconv_partitioned_flush(PFFASTCONV_Partitioned *setup, const float *input,
                              size_t input_count, float *output);

/* Discard history and pending output, retaining the filter. Does not allocate. */
PFFASTCONV_PARTITIONED_EXPORT void
pffastconv_partitioned_reset(PFFASTCONV_Partitioned *setup);

/* Release all resources. NULL is allowed. */
PFFASTCONV_PARTITIONED_EXPORT void
pffastconv_partitioned_destroy_setup(PFFASTCONV_Partitioned *setup);

#ifdef __cplusplus
}
#endif

#endif
