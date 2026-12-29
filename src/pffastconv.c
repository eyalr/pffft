/*
  Copyright (c) 2019  Hayati Ayguen ( h_ayguen@web.de )
 */

#include "pffastconv.h"
#include "pffft.h"

#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <assert.h>
#include <string.h>

#define FASTCONV_DBG_OUT  0


/* detect compiler flavour */
#if defined(_MSC_VER)
#  define RESTRICT __restrict
#pragma warning( disable : 4244 4305 4204 4456 )
#elif defined(__GNUC__)
#  define RESTRICT __restrict
#endif


void *pffastconv_malloc(size_t nb_bytes)
{
  return pffft_aligned_malloc(nb_bytes);
}

void pffastconv_free(void *p)
{
  pffft_aligned_free(p);
}

int pffastconv_simd_size()
{
  return pffft_simd_size();
}

enum {
  FFT_ALIGNMENT = 16,  /* PFFFT real, single precision */
  SHORT_FFT = 2048,
  SHORT_OUTPUT = 512,
  SHORT_PART = SHORT_FFT - SHORT_OUTPUT,
  SHORT_WINDOW = SHORT_FFT - SHORT_PART + 1,
  SHORT_MAX_OUTPUT = 2 * SHORT_WINDOW,
  SHORT_MAX_LARGE_OUTPUT = 9 * SHORT_OUTPUT,
  SHORT_MIN_FFT = 65536,
  SHORT_LARGE_FFT = 262144,
  SHORT_SETUP = 128,  /* private plan flags, assigned only by setup */
  SHORT_SETUP_WORK_INPUT = 256
};

typedef enum {
  SHORT_FILTER_RAW,
  SHORT_FILTER_STAGED,
  SHORT_FILTER_READY
} short_filter_state_t;

struct PFFASTCONV_Setup
{
  float * Xt;      /* input == x in time domain - copy for alignment */
  float * Xf;      /* input spectrum, or the short plan's filter partitions */
  float * Hf;      /* filterCoeffs == H in freq domain */
  float * Mf;      /* input * filterCoeffs in freq domain */
  PFFFT_Setup *st;
  int filterLen;   /* convolution length */
  int Nfft;        /* FFT/block length */
  int flags;
};

typedef struct {
  PFFASTCONV_Setup base;
  PFFFT_Setup *fft;
  short_filter_state_t state;
  int maxOutput;
} short_setup_t;

static void stage_short_filter(short_setup_t *shortSetup)
{
  PFFASTCONV_Setup *s = &shortSetup->base;
  float *part = s->Xf;
  const int Nfft = s->Nfft;
  const float *time = s->Xt;
  int end = Nfft;
  int left;
  /* Save each segment of the circular filter before its time buffer is
     used as FFT scratch for the first time. The first segment ends
     at index zero. Subsequent segments end within the buffer. */
  for (left = s->filterLen; left > 0; left -= SHORT_PART, part += SHORT_FFT) {
    const int taps = left < SHORT_PART ? left : SHORT_PART;
    part[0] = time[end & (Nfft - 1)];
    end -= taps;
    memset(part + 1, 0, (size_t)(SHORT_FFT - taps) * sizeof(float));
    memcpy(part + (SHORT_FFT - taps + 1), time + end + 1,
           (size_t)(taps - 1) * sizeof(float));
  }
  shortSetup->state = SHORT_FILTER_STAGED;
}

static void apply_short(short_setup_t *shortSetup, const float *input, float *output,
                        int count, float *cache, int reuse)
{
  PFFASTCONV_Setup *s = &shortSetup->base;
  float *spectrum = s->Xf;
  const int stride = cache ? SHORT_FFT : 0;
  float *frequency = cache ? cache : s->Mf;
  float *sum = s->Mf + SHORT_FFT;
  int previousLength = SHORT_FFT;
  int offset;
  if (shortSetup->state == SHORT_FILTER_STAGED) {
    float *partSpectrum = spectrum;
    for (offset = 0; offset < s->filterLen; offset += SHORT_PART) {
      int i;
      pffft_transform(shortSetup->fft, partSpectrum, partSpectrum, s->Xt, PFFFT_FORWARD);
      for (i = 0; i < SHORT_FFT; ++i)
        partSpectrum[i] *= 1.0f / SHORT_FFT;
      partSpectrum += SHORT_FFT;
    }
    shortSetup->state = SHORT_FILTER_READY;
  }
  /* Each of these windows supplies the same output indices. Adding the
     products before taking the inverse computes the sum of those outputs. */
  for (offset = 0; offset < s->filterLen; offset += SHORT_PART) {
    const int left = s->filterLen - offset;
    /* The previous window's next partition must have been full. A short
       final partition has different zero padding and needs its own FFT. */
    if (!reuse || left < 2 * SHORT_PART) {
      const int length = (left < SHORT_PART ? left : SHORT_PART) + count - 1;
      memcpy(s->Xt, input + offset, (size_t)length * sizeof(float));
      /* The out-of-place FFT leaves Xt intact. The inputs in a window
         only get shorter at the final partition, so clear each part of
         the zero-padded tail just once. */
      if (length < previousLength)
        memset(s->Xt + length, 0, (size_t)(previousLength - length) * sizeof(float));
      previousLength = length;
      pffft_transform(shortSetup->fft, s->Xt, frequency, s->Xt + SHORT_FFT, PFFFT_FORWARD);
    }
    if (offset)
      pffft_zconvolve_accumulate(shortSetup->fft, frequency, spectrum, sum, 1.0f);
    else
      pffft_zconvolve(shortSetup->fft, frequency, spectrum, sum);
    spectrum += SHORT_FFT;
    frequency += stride;
  }
  pffft_transform(shortSetup->fft, sum, s->Mf, s->Xt, PFFFT_BACKWARD);
  memcpy(output, s->Mf, (size_t)count * sizeof(float));
}

PFFASTCONV_Setup * pffastconv_new_setup( const float * filterCoeffs, int filterLen, int * blockLen, int flags )
{
  PFFASTCONV_Setup *s;
  const int cplxFactor = ( (flags & PFFASTCONV_CPLX_INP_OUT) && (flags & PFFASTCONV_CPLX_SINGLE_FFT) ) ? 2 : 1;
  const int simdSize = pffft_simd_size();
  const int minFftLen = 2*simdSize*simdSize;
  size_t spectrumLength;
  int i, Nfft = 2 * pffft_next_power_of_two(filterLen -1);
#if FASTCONV_DBG_OUT
  const int iOldBlkLen = *blockLen;
#endif

  if ( Nfft < minFftLen )
    Nfft = minFftLen;

  if ( flags & PFFASTCONV_CPLX_FILTER )
    return NULL;

  /* Smaller transforms give less room to amortize the short plan and
     the extra copying of in-place FFTs when falling back to a full block. */
  const int useShort = Nfft >= SHORT_MIN_FFT && *blockLen > 0 && *blockLen <= SHORT_OUTPUT &&
                       !(flags & (PFFASTCONV_CPLX_INP_OUT | PFFASTCONV_DIRECT_INP |
                                  PFFASTCONV_DIRECT_OUT));
  if (*blockLen > Nfft)
    Nfft = pffft_next_power_of_two(*blockLen);
  s = pffastconv_malloc(useShort ? sizeof(short_setup_t) : sizeof(*s));
  if (!s)
    return NULL;
  s->flags = (flags & ~(SHORT_SETUP | SHORT_SETUP_WORK_INPUT)) | (useShort ? SHORT_SETUP : 0);

  *blockLen = Nfft;  /* this is in (complex) samples */

  /* The baseline SSE variant is faster with the real plan at these sizes. */
  const int useComplex = cplxFactor == 2 && simdSize > 1 &&
                        ((Nfft != 256 && Nfft != 1024) ||
                         strcmp(pffft_default_variant(), "SSE1") != 0);
  Nfft *= cplxFactor;
  /* A complex transform counts pairs of floats. The scalar backend keeps
     the real transform over the same interleaved buffer. */
  const int transformLen = Nfft >> useComplex;

  /* also with PFFASTCONV_DIRECT_INP: the filter is staged in it here, and the
     inverse transforms use it as scratch */
  s->Xt = pffastconv_malloc((unsigned)Nfft * sizeof(float));
  spectrumLength = useShort
    ? ((size_t)(filterLen - 1) / SHORT_PART + 1) * SHORT_FFT : (size_t)Nfft;
  s->Xf = pffastconv_malloc(spectrumLength * sizeof(float));
  s->Hf = pffastconv_malloc((unsigned)Nfft * sizeof(float));
  s->Mf = pffastconv_malloc((unsigned)Nfft * sizeof(float));
  /* The unsplit 2^18 real transform with four lanes has eight radix-4
     passes. For this private FFT use, mutable input may be the work
     buffer: both unordered directions finish in the distinct output. */
  if (useShort && Nfft == (1 << 18) && simdSize == 4) {
    pffft_tuning_t tuning;
    pffft_default_tuning(&tuning, sizeof(tuning));
    s->st = pffft_new_setup_tuned(Nfft, PFFFT_REAL, &tuning);
    if (tuning.split_max_real >= (size_t)Nfft * sizeof(float))
      s->flags |= SHORT_SETUP_WORK_INPUT;
  } else {
    s->st = pffft_new_setup(transformLen, useComplex ? PFFFT_COMPLEX : PFFFT_REAL);
  }
  if (useShort) {
    short_setup_t *shortSetup = (short_setup_t *)s;
    shortSetup->state = SHORT_FILTER_RAW;
    shortSetup->fft = pffft_new_setup(SHORT_FFT, PFFFT_REAL);
    /* Reserve at most half of Mf for a window's input spectra, leaving
       room for the shifts, the sum and the inverse transform. */
    shortSetup->maxOutput = Nfft >= SHORT_LARGE_FFT && spectrumLength <= (size_t)Nfft / 2
      ? SHORT_MAX_LARGE_OUTPUT : SHORT_MAX_OUTPUT;
  }
  if ( !s->Xt || !s->Xf || !s->Hf || !s->Mf || !s->st ||
       (useShort && !((short_setup_t *)s)->fft) ) {
    pffastconv_destroy_setup( s );
    return NULL;
  }
  s->filterLen = filterLen;        /* filterLen == convolution length == length of impulse response */
  if ( cplxFactor == 2 )
    s->filterLen = 2 * filterLen - 1;
  s->Nfft = Nfft;  /* number of floats in each FFT buffer */

  if (cplxFactor == 1 && !(flags & PFFASTCONV_CORRELATION) && filterLen > 0) {
    /* Reversal followed by circular placement puts the first filterLen - 1
       coefficients in order at the end of the buffer. */
    s->Xt[0] = filterCoeffs[filterLen - 1];
    memset(s->Xt + 1, 0, (size_t)(Nfft - filterLen) * sizeof(float));
    memcpy(s->Xt + (Nfft - filterLen + 1), filterCoeffs,
           (size_t)(filterLen - 1) * sizeof(float));
  } else {
    memset(s->Xt, 0, (size_t)Nfft * sizeof(float));
    for (i = 0; i < filterLen; ++i) {
      const int tap = (flags & PFFASTCONV_CORRELATION) ? i : filterLen - 1 - i;
      s->Xt[(Nfft - cplxFactor * i) & (Nfft - 1)] = filterCoeffs[tap];
    }
  }

  pffft_transform(s->st, s->Xt, s->Hf, /* tmp = */ s->Mf, PFFFT_FORWARD);

  /* Normalize the inverse transform in the filter spectrum so that the
     per-block multiplication needs no scaling. The transform length is a
     power of two, so scaling commutes with rounding. */
  {
    const float scale = (float)(1.0 / transformLen);
    for ( i = 0; i < Nfft; ++i )
      s->Hf[i] *= scale;
  }

#if FASTCONV_DBG_OUT
  printf("\n  fastConvSetup(filterLen = %d, blockLen %d) --> blockLen %d, OutLen = %d\n"
    , filterLen, iOldBlkLen, *blockLen, Nfft - filterLen +1 );
#endif

  return s;
}


void pffastconv_destroy_setup( PFFASTCONV_Setup * s )
{
  if (!s)
    return;
  if (s->flags & SHORT_SETUP)
    pffft_destroy_setup(((short_setup_t *)s)->fft);
  pffft_destroy_setup(s->st);
  pffastconv_free(s->Mf);
  pffastconv_free(s->Hf);
  pffastconv_free(s->Xf);
  pffastconv_free(s->Xt);
  pffastconv_free(s);
}


static int apply_windows(short_setup_t *shortSetup, const float * RESTRICT input,
                         int total, float * RESTRICT output)
{
  PFFASTCONV_Setup *s = &shortSetup->base;
  const int reuse = total > (SHORT_PART / SHORT_OUTPUT) * SHORT_WINDOW;
  const int window = reuse ? SHORT_OUTPUT : SHORT_WINDOW;
  const int step = reuse ? SHORT_PART : SHORT_WINDOW;
  int start, offset, count;

  /* Without a cache the step is one window, so there is just one pass.
     For cached input, a partition spans three 512-output windows.
     Process every third window together. Advancing one partition
     shifts the input spectra by one, so only the end needs new FFTs. */
  for (start = 0; start < step; start += window) {
    float *cache = s->Mf + 2 * SHORT_FFT;
    int cached = 0;
    for (offset = start; offset < total; offset += step) {
      count = total - offset;
      if (count > window)
        count = window;
      apply_short(shortSetup, input + offset, output + offset,
                  count, reuse ? cache : NULL, cached);
      cache += SHORT_FFT;
      cached = reuse;
    }
  }
  return total;
}

int pffastconv_apply(PFFASTCONV_Setup *s, const float * RESTRICT input,
                     int cplxInputLen, float * RESTRICT output, int applyFlush)
{
  const int flags = s->flags;
  const int isComplex = flags & PFFASTCONV_CPLX_INP_OUT;
  const int interleaved = isComplex && (flags & PFFASTCONV_CPLX_SINGLE_FFT);
  const unsigned numParts = isComplex && !interleaved ? 2 : 1;
  /* One FFT works on pairs of floats. Its filter length is twice the
     tap count minus one, so every block produces whole pairs. */
  const int inputLen = interleaved ? 2 * cplxInputLen : cplxInputLen;
  const int Nfft = s->Nfft;
  const int filterLen = s->filterLen;
  const int maxOff = inputLen - (applyFlush ? filterLen : Nfft) + 1;
  float *forward = s->Xf, *inverse = s->Xf;
  float *forwardWork = s->Mf, *inverseWork = s->Xt;
  int offset, count;

  if (maxOff <= 0)
    return 0;
  if (flags & SHORT_SETUP) {
    short_setup_t *shortSetup = (short_setup_t *)s;
    if (shortSetup->state == SHORT_FILTER_RAW)
      stage_short_filter(shortSetup);
    if (applyFlush && maxOff <= shortSetup->maxOutput)
      return apply_windows(shortSetup, input, maxOff, output);

    /* Short filters occupy Xf. Use the two other buffers in place
       unless both transforms can use their inputs as scratch. */
    if (flags & SHORT_SETUP_WORK_INPUT) {
      forwardWork = s->Xt;
      inverseWork = s->Mf;
    }
    forward = inverseWork;
    inverse = forwardWork;
  } else if (numParts == 1 && inputLen == Nfft) {
    /* A full contiguous block needs no padding or channel conversion.
       Use it directly if aligned, including for interleaved complex input. */
    const float *time = input;
    const int directOut = flags & PFFASTCONV_DIRECT_OUT;
    float *result = directOut ? output : s->Xf;
    if ((uintptr_t)time % FFT_ALIGNMENT) {
      memcpy(s->Xt, time, (size_t)Nfft * sizeof(float));
      time = s->Xt;
    }
    pffft_transform(s->st, time, s->Xf, s->Mf, PFFFT_FORWARD);
    pffft_zconvolve(s->st, s->Xf, s->Hf, s->Mf);
    pffft_transform(s->st, s->Mf, result, directOut ? s->Xf : s->Xt, PFFFT_BACKWARD);
    count = Nfft - filterLen + 1;
    if (!directOut)
      memcpy(output, result, (size_t)count * sizeof(float));
    return interleaved ? count / 2 : count;
  }

  for (offset = 0; offset < maxOff; offset += count) {
    const int length = inputLen - offset < Nfft ? inputLen - offset : Nfft;
    unsigned part;
    count = length - filterLen + 1;
    for (part = 0; part < numParts; ++part) {
      const float *time = input + numParts * offset + part;
      float *dest = output + numParts * offset + part;
      const int directOut = numParts == 1 && (flags & PFFASTCONV_DIRECT_OUT);
      const int directIn = numParts == 1 && (flags & PFFASTCONV_DIRECT_INP);
      const int copy = !directIn && (length < Nfft || (uintptr_t)time % FFT_ALIGNMENT != 0);
      int j;
      if (numParts == 2) {
        for (j = 0; j < length; ++j)
          s->Xt[j] = time[2 * j];
        time = s->Xt;
      } else if (copy) {
        memcpy(s->Xt, time, (size_t)length * sizeof(float));
        time = s->Xt;
      }
      if (!directIn && length < Nfft)
        memset(s->Xt + length, 0, (size_t)(Nfft - length) * sizeof(float));
      pffft_transform(s->st, time, forward, forwardWork, PFFFT_FORWARD);
      pffft_zconvolve(s->st, forward, s->Hf, s->Mf);
      pffft_transform(s->st, s->Mf, directOut ? dest : inverse,
                      directOut ? s->Xf : inverseWork, PFFFT_BACKWARD);
      if (numParts == 2) {
        for (j = 0; j < count; ++j)
          dest[2 * j] = inverse[j];
      } else if (!directOut) {
        memcpy(dest, inverse, (size_t)count * sizeof(float));
      }
    }
  }
  return interleaved ? offset / 2 : offset;
}
