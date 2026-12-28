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
  SHORT_FFT = 2048,
  SHORT_OUTPUT = 512,
  SHORT_PART = SHORT_FFT - SHORT_OUTPUT,
  SHORT_WINDOW = SHORT_FFT - SHORT_PART + 1,
  SHORT_MAX_OUTPUT = 2 * SHORT_WINDOW,
  SHORT_MIN_FFT = 65536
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
  PFFFT_Setup *shortPlan;
  int filterLen;   /* convolution length */
  int Nfft;        /* FFT/block length */
  int flags;
  short_filter_state_t shortState;
};

static void stage_short_filter(PFFASTCONV_Setup *s)
{
  int offset;
  float *part = s->Xf;
  /* Save each segment of the circular filter before its time buffer is
     used as FFT scratch for the first time. */
  for (offset = 0; offset < s->filterLen; offset += SHORT_PART, part += SHORT_FFT) {
    const int left = s->filterLen - offset;
    const int taps = left < SHORT_PART ? left : SHORT_PART;
    part[0] = s->Xt[offset ? s->Nfft - offset : 0];
    memset(part + 1, 0, (size_t)(SHORT_FFT - taps) * sizeof(float));
    memcpy(part + (SHORT_FFT - taps + 1), s->Xt + (s->Nfft - offset - taps + 1),
           (size_t)(taps - 1) * sizeof(float));
  }
  s->shortState = SHORT_FILTER_STAGED;
}

static void apply_short(PFFASTCONV_Setup *s, const float *input, float *output, int count)
{
  float *spectrum = s->Xf;
  float *frequency = s->Mf;
  float *sum = s->Mf + SHORT_FFT;
  int offset;
  if (s->shortState == SHORT_FILTER_STAGED) {
    float *partSpectrum = spectrum;
    for (offset = 0; offset < s->filterLen; offset += SHORT_PART) {
      int i;
      pffft_transform(s->shortPlan, partSpectrum, partSpectrum, s->Xt, PFFFT_FORWARD);
      for (i = 0; i < SHORT_FFT; ++i)
        partSpectrum[i] *= 1.0f / SHORT_FFT;
      partSpectrum += SHORT_FFT;
    }
    s->shortState = SHORT_FILTER_READY;
  }
  /* Each of these windows supplies the same output indices. Adding the
     products before taking the inverse computes the sum of those outputs. */
  for (offset = 0; offset < s->filterLen; offset += SHORT_PART) {
    const int left = s->filterLen - offset;
    const int length = (left < SHORT_PART ? left : SHORT_PART) + count - 1;
    memcpy(s->Xt, input + offset, (size_t)length * sizeof(float));
    memset(s->Xt + length, 0, (SHORT_FFT - length) * sizeof(float));
    pffft_transform(s->shortPlan, s->Xt, frequency, s->Xt + SHORT_FFT, PFFFT_FORWARD);
    if (offset)
      pffft_zconvolve_accumulate(s->shortPlan, frequency, spectrum, sum, 1.0f);
    else
      pffft_zconvolve(s->shortPlan, frequency, spectrum, sum);
    spectrum += SHORT_FFT;
  }
  pffft_transform(s->shortPlan, sum, frequency, s->Xt, PFFFT_BACKWARD);
  memcpy(output, frequency, (size_t)count * sizeof(float));
}



PFFASTCONV_Setup * pffastconv_new_setup( const float * filterCoeffs, int filterLen, int * blockLen, int flags )
{
  PFFASTCONV_Setup * s = NULL;
  const int cplxFactor = ( (flags & PFFASTCONV_CPLX_INP_OUT) && (flags & PFFASTCONV_CPLX_SINGLE_FFT) ) ? 2 : 1;
  const int minFftLen = 2*pffft_simd_size()*pffft_simd_size();
  int useShort;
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
  useShort = Nfft >= SHORT_MIN_FFT && *blockLen > 0 && *blockLen <= SHORT_OUTPUT &&
    !(flags & (PFFASTCONV_CPLX_INP_OUT | PFFASTCONV_DIRECT_INP | PFFASTCONV_DIRECT_OUT));
  s = pffastconv_malloc( sizeof(struct PFFASTCONV_Setup) );
  if ( !s )
    return NULL;
  s->shortState = SHORT_FILTER_RAW;

  if ( *blockLen > Nfft ) {
    Nfft = *blockLen;
    Nfft = pffft_next_power_of_two(Nfft);
  }
  *blockLen = Nfft;  /* this is in (complex) samples */

  Nfft *= cplxFactor;

  /* also with PFFASTCONV_DIRECT_INP: the filter is staged in it here, and the
     inverse transforms use it as scratch */
  s->Xt = pffastconv_malloc((unsigned)Nfft * sizeof(float));
  s->Xf = pffastconv_malloc((useShort ? ((size_t)(filterLen-1) / SHORT_PART + 1) *
                                      SHORT_FFT : (size_t)Nfft) * sizeof(float));
  s->Hf = pffastconv_malloc((unsigned)Nfft * sizeof(float));
  s->Mf = pffastconv_malloc((unsigned)Nfft * sizeof(float));
  s->st = pffft_new_setup(Nfft, PFFFT_REAL);  /* with complex: we do 2 x fft() */
  s->shortPlan = useShort ? pffft_new_setup(SHORT_FFT, PFFFT_REAL) : NULL;
  if ( !s->Xt || !s->Xf || !s->Hf || !s->Mf || !s->st || (useShort && !s->shortPlan) ) {
    pffastconv_destroy_setup( s );
    return NULL;
  }
  s->filterLen = filterLen;        /* filterLen == convolution length == length of impulse response */
  if ( cplxFactor == 2 )
    s->filterLen = 2 * filterLen - 1;
  s->Nfft = Nfft;  /* FFT/block length */
  s->flags = flags;

  if ( cplxFactor == 1 && !(flags & PFFASTCONV_CORRELATION) && filterLen > 0 ) {
    /* Reversal followed by circular placement puts the first filterLen - 1
       coefficients in order at the end of the buffer. */
    s->Xt[0] = filterCoeffs[filterLen - 1];
    memset(s->Xt + 1, 0, (unsigned)(Nfft - filterLen) * sizeof(float));
    memcpy(s->Xt + (Nfft - filterLen + 1), filterCoeffs,
           (unsigned)(filterLen - 1) * sizeof(float));
  } else {
    memset(s->Xt, 0, (unsigned)Nfft * sizeof(float));
    if ( flags & PFFASTCONV_CORRELATION ) {
      for ( i = 0; i < filterLen; ++i )
        s->Xt[ ( Nfft - cplxFactor * i ) & (Nfft -1) ] = filterCoeffs[ i ];
    } else {
      for ( i = 0; i < filterLen; ++i )
        s->Xt[ ( Nfft - cplxFactor * i ) & (Nfft -1) ] = filterCoeffs[ filterLen - 1 - i ];
    }
  }

  pffft_transform(s->st, s->Xt, s->Hf, /* tmp = */ s->Mf, PFFFT_FORWARD);

  /* perform the 1/Nfft normalization of the inverse transform in the
     filter spectrum, so that the per-block frequency-domain
     multiply below needs no scaling at all. this is exact, because Nfft
     comes from pffft_next_power_of_two() and scaling by a power of two
     commutes with rounding: (X*H)*scale == X*(H*scale). */
  {
    const float scale = (float)( 1.0 / Nfft );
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
  if (s->shortPlan)
    pffft_destroy_setup(s->shortPlan);
  pffft_destroy_setup(s->st);
  pffastconv_free(s->Mf);
  pffastconv_free(s->Hf);
  pffastconv_free(s->Xf);
  if ( s->Xt )
    pffastconv_free(s->Xt);
  pffastconv_free(s);
}


int pffastconv_apply(PFFASTCONV_Setup * s, const float *input_, int cplxInputLen, float *output_, int applyFlush)
{
  const float * RESTRICT X = input_;
  float * RESTRICT Y = output_;
  const int Nfft = s->Nfft;
  const int filterLen = s->filterLen;
  const int flags = s->flags;
  const int cplxFactor = ( (flags & PFFASTCONV_CPLX_INP_OUT) && (flags & PFFASTCONV_CPLX_SINGLE_FFT) ) ? 2 : 1;
  const int inputLen = cplxFactor * cplxInputLen;
  int inpOff, procLen, numOut = 0, j, part, cplxOff;

  if (s->shortPlan && s->shortState == SHORT_FILTER_RAW &&
      inputLen >= (applyFlush ? filterLen : Nfft))
    stage_short_filter(s);

  if (applyFlush && s->shortPlan && inputLen >= filterLen &&
      inputLen - filterLen < SHORT_MAX_OUTPUT) {
    const int count = inputLen - filterLen + 1;
    for (inpOff = 0; inpOff < count; inpOff += numOut) {
      numOut = count - inpOff;
      if (numOut > SHORT_WINDOW)
        numOut = SHORT_WINDOW;
      apply_short(s, X + inpOff, Y + inpOff, numOut);
    }
    return count;
  }

  /* applyFlush != 0:
   *     inputLen - inpOff -filterLen + 1 > 0
   * <=> inputLen -filterLen + 1 > inpOff
   * <=> inpOff < inputLen -filterLen + 1
   * 
   * applyFlush == 0:
   *     inputLen - inpOff >= Nfft
   * <=> inputLen - Nfft >= inpOff
   * <=> inpOff <= inputLen - Nfft
   * <=> inpOff < inputLen - Nfft + 1
   */

  if ( cplxFactor == 2 )
  {
    const int maxOff = applyFlush ? (inputLen -filterLen + 1) : (inputLen - Nfft + 1);
#if 0
    printf( "*** inputLen %d, filterLen %d, Nfft %d => maxOff %d\n", inputLen, filterLen, Nfft, maxOff);
#endif
    for ( inpOff = 0; inpOff < maxOff; inpOff += numOut )
    {
      procLen = ( (inputLen - inpOff) >= Nfft ) ? Nfft : (inputLen - inpOff);
      numOut = ( procLen - filterLen + 1 ) & ( ~1 );
      if (!numOut)
        break;
#if 0
      if (!inpOff)
        printf("*** inpOff = %d, numOut = %d\n", inpOff, numOut);
      if (inpOff + filterLen + 2 >= maxOff )
        printf("*** inpOff = %d, inpOff + numOut = %d\n", inpOff, inpOff + numOut);
#endif

      if ( flags & PFFASTCONV_DIRECT_INP )
      {
        pffft_transform(s->st, X + inpOff, s->Xf, /* tmp = */ s->Mf, PFFFT_FORWARD);
      }
      else
      {
        memcpy( s->Xt, X + inpOff, (unsigned)procLen * sizeof(float) );
        if ( procLen < Nfft )
          memset( s->Xt + procLen, 0, (unsigned)(Nfft - procLen) * sizeof(float) );
    
        pffft_transform(s->st, s->Xt, s->Xf, /* tmp = */ s->Mf, PFFFT_FORWARD);
      }

      pffft_zconvolve(s->st, s->Xf, s->Hf, /* tmp = */ s->Mf);

      if ( flags & PFFASTCONV_DIRECT_OUT )
      {
        pffft_transform(s->st, s->Mf, Y + inpOff, s->Xf, PFFFT_BACKWARD);
      }
      else
      {
        pffft_transform(s->st, s->Mf, s->Xf, /* tmp = */ s->Xt, PFFFT_BACKWARD);
        memcpy( Y + inpOff, s->Xf, (unsigned)numOut * sizeof(float) );
      }
    }
    return inpOff / cplxFactor;
  }
  else
  {
    const int maxOff = applyFlush ? (inputLen -filterLen + 1) : (inputLen - Nfft + 1);
    const int numParts = (flags & PFFASTCONV_CPLX_INP_OUT) ? 2 : 1;
    /* Keep the short filter partitions intact during full-size calls. */
    float *forward = s->shortPlan ? s->Xt : s->Xf;
    float *inverse = s->shortPlan ? s->Mf : s->Xf;

    for ( inpOff = 0; inpOff < maxOff; inpOff += numOut )
    {
      procLen = ( (inputLen - inpOff) >= Nfft ) ? Nfft : (inputLen - inpOff);
      numOut = procLen - filterLen + 1;

      for ( part = 0; part < numParts; ++part )  /* iterate per real/imag component */
      {

        if ( flags & PFFASTCONV_CPLX_INP_OUT )
        {
          cplxOff = 2 * inpOff + part;
          for ( j = 0; j < procLen; ++j )
            s->Xt[j] = X[cplxOff + 2 * j];
          if ( procLen < Nfft )
            memset( s->Xt + procLen, 0, (unsigned)(Nfft - procLen) * sizeof(float) );

          pffft_transform(s->st, s->Xt, s->Xf, /* tmp = */ s->Mf, PFFFT_FORWARD);
        }
        else if ( flags & PFFASTCONV_DIRECT_INP )
        {
          pffft_transform(s->st, X + inpOff, s->Xf, /* tmp = */ s->Mf, PFFFT_FORWARD);
        }
        else
        {
          const float *time = X + inpOff;
          if (!s->shortPlan || procLen < Nfft || (uintptr_t)time % 16) {
            memcpy(s->Xt, time, (size_t)procLen * sizeof(float));
            if (procLen < Nfft)
              memset(s->Xt + procLen, 0, (size_t)(Nfft - procLen) * sizeof(float));
            time = s->Xt;
          }
          pffft_transform(s->st, time, forward, s->Mf, PFFFT_FORWARD);
        }

        pffft_zconvolve(s->st, forward, s->Hf, s->Mf);

        if ( flags & PFFASTCONV_CPLX_INP_OUT )
        {
          pffft_transform(s->st, s->Mf, s->Xf, /* tmp = */ s->Xt, PFFFT_BACKWARD);
    
          cplxOff = 2 * inpOff + part;
          for ( j = 0; j < numOut; ++j )
            Y[ cplxOff + 2 * j ] = s->Xf[j];
        }
        else if ( flags & PFFASTCONV_DIRECT_OUT )
        {
          pffft_transform(s->st, s->Mf, Y + inpOff, s->Xf, PFFFT_BACKWARD);
        }
        else
        {
          pffft_transform(s->st, s->Mf, inverse, /* tmp = */ s->Xt, PFFFT_BACKWARD);
          memcpy( Y + inpOff, inverse, (unsigned)numOut * sizeof(float) );
        }

      }
    }

    return inpOff;
  }
}

