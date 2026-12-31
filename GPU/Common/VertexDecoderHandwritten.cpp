#include "Common/CommonTypes.h"
#include "Common/Log.h"
#include "Common/Data/Convert/ColorConv.h"
#include "Core/HDRemaster.h"
#include "GPU/Common/VertexDecoderCommon.h"
#include "GPU/GPUState.h"

#include "Common/Math/CrossSIMD.h"
#include "Common/Math/SIMDHeaders.h"
#include "GPU/Common/VertexDecoderHandwritten.h"
#include "GPU/Math3D.h"

#include <algorithm>
#include <cmath>
#include <cstring>

// Candidates for hand-writing
// (found using our custom Very Sleepy).
// GPU::P:_f_N:_s8_C:_8888_T:_u16__(24b)_040001BE  (5%+ of God of War execution)
// GPU::P:_f_N:_s8_C:_8888_T:_u16_W:_f_(1x)__(28b)_040007BE (1%+ of God of War execution)

// Tekken 6:
// (found using the vertex counter that's active in _DEBUG)

// [04000111] P: s16 C: 565 T: u8  (10b) (736949)    // Also in Midnight Club

// Wipeout Pure:
// [0400013f] P: s16 N: s8 C: 8888 T: f  (24b) (1495430)

// Flatout:
// [04000122] P: s16 N: s8 T: u16  (14b) (3901754)
// [04000116] P: s16 C: 5551 T: u16  (12b) (2225841)

// Test drive:
// [05000100] P: s16  (6b) (2827872)
// [050011ff] P: f N: f C: 8888 T: f I: u16  (36b) (3812112)

// Burnout Dominator:
// [04000122] P: s16 N: s8 T: u16  (14b) (1710813)
// [04000116] P: s16 C: 5551 T: u16  (12b) (7688298)

// This is the first GoW one. TODO: Do two verts at a time.
// God of War.
void VtxDec_Tu16_C8888_Pfloat(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	// Input: 4 + 4 + 4 + 12 = 24 bytes
	struct GOWVTX {
		union {
			struct {
				u16 u;
				u16 v;
			};
			u32 packed_uv;
		};
		u32 col;
		u32 nrm;  // s8 x3, padding
		float x;
		float y;
		float z;
	};
	// NOTE: This might be different for different vertex formats.
	// Output: 8 + 4 + 4 + 12 = 28 bytes.
	struct OutVTX {
		float u;
		float v;
		u32 col;
		u32 nrm;
		float x;
		float y;
		float z;
	};
	const GOWVTX *src = (const GOWVTX *)srcp;
	OutVTX *dst = (OutVTX *)dstp;
	// The HD Remasters double the texture coordinates, see Step_TcU16DoublePrescale.
	const float uvDiv = g_DoubleTextureCoordinates ? (1.0f / 16384.0f) : (1.0f / 32768.0f);
	float uscale = uvScaleOffset->uScale * uvDiv;
	float vscale = uvScaleOffset->vScale * uvDiv;
	float uoff = uvScaleOffset->uOff;
	float voff = uvScaleOffset->vOff;

	u32 alpha = 0xFFFFFFFF;

	// The position is loaded together with the normal, as lanes 1-3. A NaN or infinite coordinate has
	// to come out finite, so that the viewport scale can zero it later like the PSP does. Which finite
	// value doesn't matter, so any lane with an all-ones exponent is zeroed. Lane 0 (the normal) is
	// left alone: its mask is 0, which never equals the exponent.
	alignas(16) static const u32 expMask[4] = { 0, 0x7F800000, 0x7F800000, 0x7F800000 };

#if PPSSPP_ARCH(SSE2)
	__m128 uvOff = _mm_setr_ps(uoff, voff, uoff, voff);
	__m128 uvScale = _mm_setr_ps(uscale, vscale, uscale, vscale);
	const __m128i posExpMask = _mm_load_si128((const __m128i *)expMask);
	const __m128i expAllOnes = _mm_set1_epi32(0x7F800000);
	for (int i = 0; i < count; i++) {
		__m128i uv = _mm_set1_epi32(src[i].packed_uv);
		__m128 fuv = _mm_cvtepi32_ps(_mm_unpacklo_epi16(uv, _mm_setzero_si128()));
		__m128 finalUV = _mm_add_ps(_mm_mul_ps(fuv, uvScale), uvOff);
		const u32 col = src[i].col;
		alpha &= col;
		__m128i nrmpos = _mm_loadu_si128((const __m128i *)&src[i].nrm);
		nrmpos = _mm_andnot_si128(_mm_cmpeq_epi32(_mm_and_si128(nrmpos, posExpMask), expAllOnes), nrmpos);
		_mm_store_sd((double *)&dst[i].u, _mm_castps_pd(finalUV));
		dst[i].col = col;
		_mm_storeu_si128((__m128i *)&dst[i].nrm, nrmpos);
	}

#elif PPSSPP_ARCH(ARM_NEON)
	const float scaleArr[2] = { uscale, vscale };
	float32x2_t uvScale = vld1_f32(scaleArr);
	float32x2_t uvOff = vld1_f32(&uvScaleOffset->uOff);
	const uint32x4_t posExpMask = vld1q_u32(expMask);
	const uint32x4_t expAllOnes = vdupq_n_u32(0x7F800000);
	for (int i = 0; i < count; i++) {
		uint16x4_t uv = vld1_u16(&src[i].u);  // TODO: We only need the first two lanes, maybe there's a better way?
		uint32x2_t fuv = vget_low_u32(vmovl_u16(uv));  // Only using the first two lanes
#if PPSSPP_ARCH(ARM64_NEON)
		// Fused, like the arm64 JIT and the steps as the compiler builds them.
		float32x2_t finalUV = vfma_f32(uvOff, vcvt_f32_u32(fuv), uvScale);
#else
		float32x2_t finalUV = vadd_f32(vmul_f32(vcvt_f32_u32(fuv), uvScale), uvOff);
#endif
		const u32 col = src[i].col;
		alpha &= col;
		uint32x4_t nrmpos = vld1q_u32(&src[i].nrm);
		nrmpos = vbicq_u32(nrmpos, vceqq_u32(vandq_u32(nrmpos, posExpMask), expAllOnes));
		vst1_f32(&dst[i].u, finalUV);
		dst[i].col = col;
		vst1q_u32(&dst[i].nrm, nrmpos);
	}
#else
	for (int i = 0; i < count; i++) {
		float u = src[i].u * uscale + uoff;
		float v = src[i].v * vscale + voff;
		uint32_t color = src[i].col;
		alpha &= color;
		float x = src[i].x;
		float y = src[i].y;
		float z = src[i].z;
		dst[i].col = color;
		dst[i].nrm = src[i].nrm;
		dst[i].u = u;
		dst[i].v = v;
		dst[i].x = x;
		dst[i].y = y;
		dst[i].z = z;
	}
#endif
	// Only cleared, like the steps do: the draws before in the batch count too.
	if ((alpha >> 24) != 0xFF)
		gstate_c.vertexFullAlpha = false;
}

void VtxDec_Tu8_C5551_Ps16(const u8 *srcp, u8 *dstp, int numVerts, const UVScale *uvScaleOffset) {
	struct GTAVTX {
		union {
			struct {
				u8 u;
				u8 v;
			};
			u16 uv;
		};
		u16 col;
		s16 x;
		s16 y;
		s16 z;
	};
	// NOTE: This might be different for different vertex formats.
	struct OutVTX {
		float u;
		float v;
		uint32_t col;
		float x;
		float y;
		float z;
	};
	const GTAVTX *src = (const GTAVTX *)srcp;
	OutVTX *dst = (OutVTX *)dstp;
	float uscale = uvScaleOffset->uScale * (1.0f / 128.0f);
	float vscale = uvScaleOffset->vScale * (1.0f / 128.0f);
	float uoff = uvScaleOffset->uOff;
	float voff = uvScaleOffset->vOff;

	uint64_t alpha = 0xFFFFFFFFFFFFFFFFULL;
	int count = numVerts;

#if PPSSPP_ARCH(SSE2)
	__m128 uvOff = _mm_setr_ps(uoff, voff, uoff, voff);
	__m128 uvScale = _mm_setr_ps(uscale, vscale, uscale, vscale);
	__m128 posScale = _mm_set1_ps(1.0f / 32768.0f);
	__m128i rmask = _mm_set1_epi32(0x001F);
	__m128i gmask = _mm_set1_epi32(0x03E0);
	__m128i bmask = _mm_set1_epi32(0x7c00);
	__m128i amask = _mm_set1_epi32(0x8000);
	__m128i lowbits = _mm_set1_epi32(0x00070707);

	// Two vertices at a time, we can share some calculations.
	while (count >= 2) {
		__m128i pos0 = _mm_loadl_epi64((const __m128i *) & src[0].x);
		__m128i pos1 = _mm_loadl_epi64((const __m128i *) & src[1].x);
		// Translate UV, combined. TODO: Can possibly shuffle UV and col together here
		uint32_t uv0 = (uint32_t)src[0].uv | ((uint32_t)src[1].uv << 16);
		uint64_t col0 = (uint64_t)src[0].col | ((uint64_t)src[1].col << 32);
		__m128i pos0_32 = _mm_srai_epi32(_mm_unpacklo_epi16(pos0, pos0), 16);
		__m128i pos1_32 = _mm_srai_epi32(_mm_unpacklo_epi16(pos1, pos1), 16);
		__m128 pos0_ext = _mm_mul_ps(_mm_cvtepi32_ps(pos0_32), posScale);
		__m128 pos1_ext = _mm_mul_ps(_mm_cvtepi32_ps(pos1_32), posScale);

		__m128i uv8 = _mm_cvtsi32_si128(uv0);
		__m128i uv16 = _mm_unpacklo_epi8(uv8, uv8);
		__m128i uv32 = _mm_srli_epi32(_mm_unpacklo_epi16(uv16, uv16), 24);
		__m128d uvf = _mm_castps_pd(_mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(uv32), uvScale), uvOff));
		alpha &= col0;

		// Combined 5551 -> 8888 RGBA. Nasty.
#if PPSSPP_ARCH(AMD64)
		__m128i col = _mm_cvtsi64_si128(col0);
#else
		__m128i col = _mm_set1_epi64x(col0);
#endif
		__m128i r = _mm_slli_epi32(_mm_and_si128(col, rmask), 8 - 5);
		__m128i g = _mm_slli_epi32(_mm_and_si128(col, gmask), 16 - 10);
		__m128i b = _mm_slli_epi32(_mm_and_si128(col, bmask), 24 - 15);
		__m128i a = _mm_srai_epi32(_mm_slli_epi32(_mm_and_si128(col, amask), 16), 7);
		col = _mm_or_si128(_mm_or_si128(r, g), b);
		col = _mm_or_si128(col, _mm_and_si128(_mm_srli_epi32(col, 5), lowbits));
		col = _mm_or_si128(col, a);

		// TODO: Mix into fewer stores.
		_mm_storeu_ps(&dst[0].x, pos0_ext);
		_mm_storeu_ps(&dst[1].x, pos1_ext);
		_mm_storel_pd((double *)&dst[0].u, uvf);
		_mm_storeh_pd((double *)&dst[1].u, uvf);
#if PPSSPP_ARCH(AMD64)
		u64 colors = _mm_cvtsi128_si64(col);
		dst[0].col = (u32)colors;
		dst[1].col = (u32)(colors >> 32);
#else
		dst[0].col = _mm_cvtsi128_si32(col);
		dst[1].col = _mm_cvtsi128_si32(_mm_shuffle_epi32(col, _MM_SHUFFLE(1, 1, 1, 1)));
#endif
		src += 2;
		dst += 2;
		count -= 2;
	}

	alpha = alpha & (alpha >> 32);

#elif PPSSPP_ARCH(ARM_NEON)

	float32x4_t uvScaleOff = vld1q_f32(&uvScaleOffset->uScale);
	float32x4_t uvScale = vmulq_f32(vcombine_f32(vget_low_f32(uvScaleOff), vget_low_f32(uvScaleOff)), vdupq_n_f32(1.0f / 128.0f));
	float32x4_t uvOffset = vcombine_f32(vget_high_f32(uvScaleOff), vget_high_f32(uvScaleOff));
	float32x4_t posScale = vdupq_n_f32(1.0f / 32768.0f);
	uint32x2_t rmask = vdup_n_u32(0x001F);
	uint32x2_t gmask = vdup_n_u32(0x03E0);
	uint32x2_t bmask = vdup_n_u32(0x7c00);
	uint32x2_t amask = vdup_n_u32(0x8000);
	uint32x2_t lowbits = vdup_n_u32(0x00070707);

	// Two vertices at a time, we can share some calculations.
	// Doing four vertices at a time might be even better, can share more of the pesky color format conversion.
	while (count >= 2) {
		int16x4_t pos0 = vld1_s16(&src[0].x);
		int16x4_t pos1 = vld1_s16(&src[1].x);
		// Translate UV, combined. TODO: Can possibly shuffle UV and col together here
		uint32_t uv0 = (uint32_t)src[0].uv | ((uint32_t)src[1].uv << 16);
		uint64_t col0 = (uint64_t)src[0].col | ((uint64_t)src[1].col << 32);
		int32x4_t pos0_32 = vmovl_s16(pos0);
		int32x4_t pos1_32 = vmovl_s16(pos1);
		float32x4_t pos0_ext = vmulq_f32(vcvtq_f32_s32(pos0_32), posScale);
		float32x4_t pos1_ext = vmulq_f32(vcvtq_f32_s32(pos1_32), posScale);

		uint64x1_t uv8_one = vdup_n_u64(uv0);
		uint8x8_t uv8 = vreinterpret_u8_u64(uv8_one);
		uint16x4_t uv16 = vget_low_u16(vmovl_u8(uv8));
		uint32x4_t uv32 = vmovl_u16(uv16);
#if PPSSPP_ARCH(ARM64_NEON)
		float32x4_t uvf = vfmaq_f32(uvOffset, vcvtq_f32_u32(uv32), uvScale);
#else
		float32x4_t uvf = vaddq_f32(vmulq_f32(vcvtq_f32_u32(uv32), uvScale), uvOffset);
#endif

		alpha &= col0;

		// Combined RGBA
		uint32x2_t col = vreinterpret_u32_u64(vdup_n_u64(col0));
		uint32x2_t r = vshl_n_u32(vand_u32(col, rmask), 8 - 5);
		uint32x2_t g = vshl_n_u32(vand_u32(col, gmask), 16 - 10);
		uint32x2_t b = vshl_n_u32(vand_u32(col, bmask), 24 - 15);
		int32x2_t a_shifted = vshr_n_s32(vreinterpret_s32_u32(vshl_n_u32(vand_u32(col, amask), 16)), 7);
		uint32x2_t a = vreinterpret_u32_s32(a_shifted);
		col = vorr_u32(vorr_u32(r, g), b);
		col = vorr_u32(col, vand_u32(vshr_n_u32(col, 5), lowbits));
		col = vorr_u32(col, a);

		// TODO: Mix into fewer stores.
		vst1q_f32(&dst[0].x, pos0_ext);
		vst1q_f32(&dst[1].x, pos1_ext);
		vst1_f32(&dst[0].u, vget_low_f32(uvf));
		vst1_f32(&dst[1].u, vget_high_f32(uvf));
		dst[0].col = vget_lane_u32(col, 0);
		dst[1].col = vget_lane_u32(col, 1);

		dst += 2;
		src += 2;
		count -= 2;
	}

	alpha = alpha & (alpha >> 32);

#endif

	while (count > 0) {
		float u = src->u * uscale + uoff;
		float v = src->v * vscale + voff;
		alpha &= src->col;
		uint32_t color = RGBA5551ToRGBA8888(src->col);
		float x = src->x * (1.0f / 32768.0f);
		float y = src->y * (1.0f / 32768.0f);
		float z = src->z * (1.0f / 32768.0f);
		dst->col = color;
		dst->u = u;
		dst->v = v;
		dst->x = x;
		dst->y = y;
		dst->z = z;
		src++;
		dst++;
		count--;
	}

	if (!((alpha >> 15) & 1))
		gstate_c.vertexFullAlpha = false;
}

// Converting UV without a prescale is the same as with a scale of 1 and no offset: the division by a power
// of two in the scale is exact either way.
static const UVScale identityUVScale = { 1.0f, 1.0f, 0.0f, 0.0f };

void VtxDec_Tu16_C8888_Pfloat_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	VtxDec_Tu16_C8888_Pfloat(srcp, dstp, count, &identityUVScale);
}

void VtxDec_Tu8_C5551_Ps16_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	VtxDec_Tu8_C5551_Ps16(srcp, dstp, count, &identityUVScale);
}


// The ones below convert like the steps, so the results are the same. With prescale false, they're for the
// UV generation modes that don't prescale (float UV is then copied as is, -0 included).

template <bool prescale>
static void DecodeTu8_C565_Ns16_Pfloat(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	struct InVtx {
		u8 u, v;
		u16 col;
		s16 nrm[3];
		float pos[3];
	};
	struct OutVtx {
		float u, v;
		u32 col;
		s16 nrm[4];
		float pos[3];
	};
	const InVtx *src = (const InVtx *)srcp;
	OutVtx *dst = (OutVtx *)dstp;
	const UVScale uv = *uvScaleOffset;
	for (int i = 0; i < count; i++) {
		const float u = src[i].u * (1.0f / 128.0f), v = src[i].v * (1.0f / 128.0f);
		dst[i].u = prescale ? PrescaleUV(u, uv.uScale, uv.uOff) : u;
		dst[i].v = prescale ? PrescaleUV(v, uv.vScale, uv.vOff) : v;
		dst[i].col = RGB565ToRGBA8888(src[i].col);
		dst[i].nrm[0] = src[i].nrm[0];
		dst[i].nrm[1] = src[i].nrm[1];
		dst[i].nrm[2] = src[i].nrm[2];
		dst[i].nrm[3] = 0;
		// Like Step_PosFloat, which reads and writes four floats.
		Vec4F32::Load(src[i].pos).CleanNaNInfs().Store(dst[i].pos);
	}
}

// ATV Offroad Fury: Blazin' Trails.
void VtxDec_Tu8_C565_Ns16_Pfloat(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeTu8_C565_Ns16_Pfloat<true>(srcp, dstp, count, uvScaleOffset);
}
void VtxDec_Tu8_C565_Ns16_Pfloat_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeTu8_C565_Ns16_Pfloat<false>(srcp, dstp, count, uvScaleOffset);
}

template <bool prescale>
static void DecodeTfloat_C8888_Ns8_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	struct InVtx {
		float uv[2];
		u32 col;
		u32 nrm;  // s8 x3, padding
		s16 pos[3];
		u16 pad;
	};
	struct OutVtx {
		float uv[2];
		u32 col;
		u32 nrm;  // s8 x3, 0
		float pos[3];
	};
	const InVtx *src = (const InVtx *)srcp;
	OutVtx *dst = (OutVtx *)dstp;
	const Vec4F32 uvScale = Vec4F32::Load2(&uvScaleOffset->uScale);
	const Vec4F32 uvOff = Vec4F32::Load2(&uvScaleOffset->uOff);
	const Vec4F32 posScale = Vec4F32::Splat(1.0f / 32768.0f);
	u32 alpha = 0xFFFFFFFF;
	for (int i = 0; i < count; i++) {
		Vec4F32 uv = Vec4F32::Load2(src[i].uv);
		if (prescale)
			uv = MulAdd(uv, uvScale, uvOff);  // Fused where PrescaleUV() is.
		uv.Store2(dst[i].uv);
		const u32 col = src[i].col;
		alpha &= col;
		dst[i].col = col;
		dst[i].nrm = src[i].nrm & 0x00FFFFFF;
		// Writes four floats, the last over the next vertex (or the slack after the buffer).
		(Vec4F32::LoadConvertS16(src[i].pos) * posScale).Store(dst[i].pos);
	}
	if ((alpha >> 24) != 0xFF)
		gstate_c.vertexFullAlpha = false;
}

// Wipeout Pure.
void VtxDec_Tfloat_C8888_Ns8_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeTfloat_C8888_Ns8_Ps16<true>(srcp, dstp, count, uvScaleOffset);
}
void VtxDec_Tfloat_C8888_Ns8_Ps16_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeTfloat_C8888_Ns8_Ps16<false>(srcp, dstp, count, uvScaleOffset);
}

template <bool prescale>
static void DecodeTu16_C4444_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	struct InVtx {
		u16 u, v;
		u16 col;
		s16 pos[3];
	};
	struct OutVtx {
		float u, v;
		u32 col;
		float pos[3];
	};
	const InVtx *src = (const InVtx *)srcp;
	OutVtx *dst = (OutVtx *)dstp;
	const UVScale uv = *uvScaleOffset;
	// The HD Remasters double the texture coordinates, see Step_TcU16DoublePrescale.
	const float uvDiv = g_DoubleTextureCoordinates ? (1.0f / 16384.0f) : (1.0f / 32768.0f);
	const Vec4F32 posScale = Vec4F32::Splat(1.0f / 32768.0f);
	u32 alpha = 0xFFFF;
	for (int i = 0; i < count; i++) {
		const float u = src[i].u * uvDiv, v = src[i].v * uvDiv;
		dst[i].u = prescale ? PrescaleUV(u, uv.uScale, uv.uOff) : u;
		dst[i].v = prescale ? PrescaleUV(v, uv.vScale, uv.vOff) : v;
		const u16 col = src[i].col;
		alpha &= col;
		dst[i].col = RGBA4444ToRGBA8888(col);
		if (i + 1 < count) {
			// Reads one s16 into the next vertex, and writes four floats, the last over the next vertex.
			(Vec4F32::LoadConvertS16(src[i].pos) * posScale).Store(dst[i].pos);
		} else {
			dst[i].pos[0] = src[i].pos[0] * (1.0f / 32768.0f);
			dst[i].pos[1] = src[i].pos[1] * (1.0f / 32768.0f);
			dst[i].pos[2] = src[i].pos[2] * (1.0f / 32768.0f);
		}
	}
	if ((alpha >> 12) != 0xF)
		gstate_c.vertexFullAlpha = false;
}

// Killzone: Liberation, Gods Eater Burst.
void VtxDec_Tu16_C4444_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeTu16_C4444_Ps16<true>(srcp, dstp, count, uvScaleOffset);
}
void VtxDec_Tu16_C4444_Ps16_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeTu16_C4444_Ps16<false>(srcp, dstp, count, uvScaleOffset);
}

template <bool prescale>
static void DecodeW1float_Tu8_C4444_Ns8_Pfloat(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	struct InVtx {
		float w;
		u8 u, v;
		u16 col;
		s8 nrm[3];
		u8 pad;
		float pos[3];
	};
	struct OutVtx {
		float u, v;
		u32 col;
		float nrm[3];
		float pos[3];
	};
	const InVtx *src = (const InVtx *)srcp;
	OutVtx *dst = (OutVtx *)dstp;
	const UVScale uv = *uvScaleOffset;
	// The skin matrix is what ComputeSkinMatrix() makes (0 + bone * weight, for each element), kept as
	// the columns Vec3ByMatrix43() and Norm3ByMatrix43() load, so they come straight from the bone
	// matrix's. Lane 3 ends up only in values overwritten later. Those functions multiply and add in
	// the order below, unfused, so the results are the same.
	const float *bone = gstate.boneMatrix;
	const Vec4F32 bone0 = Vec4F32::Load(bone), bone1 = Vec4F32::Load(bone + 3), bone2 = Vec4F32::Load(bone + 6), bone3 = Vec4F32::Load(bone + 9);
	Vec4F32 col0 = Vec4F32::Zero(), col1 = Vec4F32::Zero(), col2 = Vec4F32::Zero(), col3 = Vec4F32::Zero();
	u32 skinWeightBits = 0;
	bool haveSkin = false;
	u32 alpha = 0xFFFF;
	for (int i = 0; i < count; i++) {
		const float u = src[i].u * (1.0f / 128.0f), v = src[i].v * (1.0f / 128.0f);
		dst[i].u = prescale ? PrescaleUV(u, uv.uScale, uv.uOff) : u;
		dst[i].v = prescale ? PrescaleUV(v, uv.vScale, uv.vOff) : v;
		const u16 col = src[i].col;
		alpha &= col;
		dst[i].col = RGBA4444ToRGBA8888(col);

		u32 weightBits;
		memcpy(&weightBits, &src[i].w, sizeof(weightBits));
		if (!haveSkin || weightBits != skinWeightBits) {
			const float w = src[i].w;
			const Vec4F32 zero = Vec4F32::Zero();
			if (w != 0.0f) {
				const Vec4F32 wv = Vec4F32::Splat(w);
				col0 = zero + bone0 * wv;
				col1 = zero + bone1 * wv;
				col2 = zero + bone2 * wv;
				col3 = zero + bone3 * wv;
			} else {
				col0 = col1 = col2 = col3 = zero;
			}
			skinWeightBits = weightBits;
			haveSkin = true;
		}
		// Each writes four floats, the last over the next field or vertex (or the slack after the buffer).
#if PPSSPP_ARCH(ARM64_NEON)
		// By lane, like Vec3ByMatrix43Internal() here. Reads the padding after the normal and the float after
		// the position (the next vertex's weight, or the bytes after the last), which go to lane 3 only.
		uint32_t nrmBits;
		memcpy(&nrmBits, src[i].nrm, sizeof(nrmBits));
		const int16x8_t n16 = vmovl_s8(vreinterpret_s8_u32(vdup_n_u32(nrmBits)));
		const float32x4_t n = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(n16))), 1.0f / 128.0f);
		const float32x4_t nrm = vaddq_f32(vaddq_f32(vmulq_laneq_f32(col0.v, n, 0), vmulq_laneq_f32(col1.v, n, 1)), vmulq_laneq_f32(col2.v, n, 2));
		vst1q_f32(dst[i].nrm, nrm);
		const float32x4_t p = vld1q_f32(src[i].pos);
		const float32x4_t pos = vaddq_f32(vaddq_f32(vmulq_laneq_f32(col0.v, p, 0), vmulq_laneq_f32(col1.v, p, 1)), vaddq_f32(vmulq_laneq_f32(col2.v, p, 2), col3.v));
		vst1q_f32(dst[i].pos, pos);
#else
		Vec4F32 nrm = (col0 * Vec4F32::Splat(src[i].nrm[0] * (1.0f / 128.0f)) + col1 * Vec4F32::Splat(src[i].nrm[1] * (1.0f / 128.0f))) +
			col2 * Vec4F32::Splat(src[i].nrm[2] * (1.0f / 128.0f));
		nrm.Store(dst[i].nrm);
		Vec4F32 pos = (col0 * Vec4F32::Splat(src[i].pos[0]) + col1 * Vec4F32::Splat(src[i].pos[1])) +
			(col2 * Vec4F32::Splat(src[i].pos[2]) + col3);
		pos.Store(dst[i].pos);
#endif
	}
	if ((alpha >> 12) != 0xF)
		gstate_c.vertexFullAlpha = false;
}

// God of War, skinned with one weight.
void VtxDec_W1float_Tu8_C4444_Ns8_Pfloat(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeW1float_Tu8_C4444_Ns8_Pfloat<true>(srcp, dstp, count, uvScaleOffset);
}
void VtxDec_W1float_Tu8_C4444_Ns8_Pfloat_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeW1float_Tu8_C4444_Ns8_Pfloat<false>(srcp, dstp, count, uvScaleOffset);
}

#if PPSSPP_PLATFORM(WIIU) || defined(WIIU_VTXDEC_TEST)

// For the Wii U, which has no SIMD for these and no instruction to move a value from an integer register to a
// float one: converting a little-endian or integer field to float goes through memory, and reading it back right
// after storing it stalls. So each chunk is first unpacked with integer instructions only (into the bits of the
// doubles 2^52 + 2^31 + v, which converts exactly), and only then converted, in a second pass. The results are
// the steps' (Step_TcU8Prescale or Step_TcU16Prescale, Step_Color5551/4444, Step_PosS16).
template <int tcBytes, int colFmt, bool prescale>
static void DecodeWiiU_T_C16_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	struct OutVtx {
		float u, v;
		u32_le col;
		float pos[3];
	};
	const int inSize = tcBytes * 2 + 2 + 6;
	OutVtx *dst = (OutVtx *)dstp;
	const UVScale uv = *uvScaleOffset;
	const float uvDiv = tcBytes == 1 ? (1.0f / 128.0f) : (g_DoubleTextureCoordinates ? (1.0f / 16384.0f) : (1.0f / 32768.0f));
	const double magic = 4503601774854144.0;
	u32 alpha = 0xFFFF;

	enum { CHUNK = 32 };
	u64 bits[CHUNK * 5];
	for (int base = 0; base < count; base += CHUNK) {
		const int n = std::min((int)CHUNK, count - base);
		const u8 *src = srcp + base * inSize;
		for (int k = 0; k < n; k++, src += inSize) {
			u32 tu, tv;
			if (tcBytes == 1) {
				tu = src[0];
				tv = src[1];
			} else {
				tu = ((const u16_le *)src)[0];
				tv = ((const u16_le *)src)[1];
			}
			const u16 col = *(const u16_le *)(src + tcBytes * 2);
			const s16_le *pos = (const s16_le *)(src + tcBytes * 2 + 2);
			alpha &= col;
			dst[base + k].col = colFmt == GE_VTYPE_COL_5551 ? RGBA5551ToRGBA8888(col) : RGBA4444ToRGBA8888(col);
			u64 *b = &bits[k * 5];
			b[0] = (0x43300000ULL << 32) | (tu ^ 0x80000000);
			b[1] = (0x43300000ULL << 32) | (tv ^ 0x80000000);
			b[2] = (0x43300000ULL << 32) | ((u32)(s32)pos[0] ^ 0x80000000);
			b[3] = (0x43300000ULL << 32) | ((u32)(s32)pos[1] ^ 0x80000000);
			b[4] = (0x43300000ULL << 32) | ((u32)(s32)pos[2] ^ 0x80000000);
		}
		for (int k = 0; k < n; k++) {
			double d[5];
			memcpy(d, &bits[k * 5], sizeof(d));
			OutVtx &o = dst[base + k];
			const float u = (float)(d[0] - magic) * uvDiv;
			const float v = (float)(d[1] - magic) * uvDiv;
			o.u = prescale ? PrescaleUV(u, uv.uScale, uv.uOff) : u;
			o.v = prescale ? PrescaleUV(v, uv.vScale, uv.vOff) : v;
			o.pos[0] = (float)(d[2] - magic) * (1.0f / 32768.0f);
			o.pos[1] = (float)(d[3] - magic) * (1.0f / 32768.0f);
			o.pos[2] = (float)(d[4] - magic) * (1.0f / 32768.0f);
		}
	}

	if (colFmt == GE_VTYPE_COL_5551) {
		if (!((alpha >> 15) & 1))
			gstate_c.vertexFullAlpha = false;
	} else {
		if ((alpha >> 12) != 0xF)
			gstate_c.vertexFullAlpha = false;
	}
}

// GTA: Liberty City Stories and Vice City Stories.
void VtxDecWiiU_Tu8_C5551_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeWiiU_T_C16_Ps16<1, GE_VTYPE_COL_5551, true>(srcp, dstp, count, uvScaleOffset);
}
void VtxDecWiiU_Tu8_C5551_Ps16_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeWiiU_T_C16_Ps16<1, GE_VTYPE_COL_5551, false>(srcp, dstp, count, uvScaleOffset);
}
// Dissidia, Killzone: Liberation, Gods Eater Burst.
void VtxDecWiiU_Tu16_C4444_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeWiiU_T_C16_Ps16<2, GE_VTYPE_COL_4444, true>(srcp, dstp, count, uvScaleOffset);
}
void VtxDecWiiU_Tu16_C4444_Ps16_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	DecodeWiiU_T_C16_Ps16<2, GE_VTYPE_COL_4444, false>(srcp, dstp, count, uvScaleOffset);
}


// Skinned formats (Hajime no Ippo's boxers, and other games' characters): weights (u16 or float), float UV, an
// optional color (565 or 8888), normal and position (s16 or float). Skinned like the steps: ComputeSkinMatrix's
// scalar sum, then Vec3ByMatrix43()/Norm3ByMatrix43(). Fields unpacked with integer instructions first, as above.
static inline int WiiUAlignUp(int v, int a) { return (v + a - 1) & ~(a - 1); }

WiiUSkinLayout WiiUSkinLayoutFor(int wt, int nw, int tc, int col, int nrm, int pos) {
	// Sizes per component of each format value (none, 8-bit, 16-bit, float).
	static const int kSize[4] = { 0, 1, 2, 4 };
	WiiUSkinLayout l{};
	const int wsize = kSize[wt];
	int biggest = wsize;
	int off = nw * wsize;
	l.weightoff = 0;
	const int tsize = kSize[tc];
	off = WiiUAlignUp(off, tsize);
	l.tcoff = off;
	off += tsize * 2;
	biggest = std::max(biggest, tsize);
	if (col) {
		const int csize = col == 7 ? 4 : 2;
		off = WiiUAlignUp(off, csize);
		l.coloff = off;
		off += csize;
		biggest = std::max(biggest, csize);
	}
	if (nrm) {
		const int nsize = kSize[nrm];
		off = WiiUAlignUp(off, nsize);
		l.nrmoff = off;
		off += nsize * 3;
		biggest = std::max(biggest, nsize);
	}
	const int psize = kSize[pos];
	off = WiiUAlignUp(off, psize);
	l.posoff = off;
	off += psize * 3;
	biggest = std::max(biggest, psize);
	l.size = WiiUAlignUp(off, biggest);
	// Decoded: UV (float), color (8888), normal (float), position (float).
	int d = 8;
	l.decC0off = col ? d : 0;
	if (col)
		d += 4;
	l.decNrmoff = nrm ? d : 0;
	if (nrm)
		d += 12;
	l.decPosoff = d;
	d += 12;
	l.decStride = d;
	return l;
}


#if PPSSPP_PLATFORM(WIIU)
// Paired singles (Espresso): two floats per FPR. The skin matrix, as 8 pairs of a 4x4 with padded rows, sums the
// nonzero weights' bones, then transforms the position and the normal. All in one asm block, so the compiler never
// moves or spills a pair (fmr and stfd keep only the first half). psq_l/psq_st use GQR0, which Cafe OS leaves as
// plain floats; WiiUSkinPSWorks() checks that against the scalar code before it's used.
// bones: per nonzero weight, its bone padded to 16 floats (8-byte aligned). pos4/nrm4: x, y, z, (any), 8-aligned.
static inline void WiiUSkinPS(const float *weights, const float *const *bones, int m, const float *pos4, const float *nrm4, float *outPos, float *outNrm) {
	const float *w = weights;
	const float *const *b = bones;
	const float *bone;
	int rest = m - 1;
	__asm__ volatile(
		"lwz %[bone], 0(%[b])\n\t"
		"lfs 8, 0(%[w])\n\t"
		"psq_l 9, 0(%[bone]), 0, 0\n\t"
		"psq_l 10, 8(%[bone]), 0, 0\n\t"
		"psq_l 11, 16(%[bone]), 0, 0\n\t"
		"psq_l 12, 24(%[bone]), 0, 0\n\t"
		"ps_muls0 0, 9, 8\n\t"
		"ps_muls0 1, 10, 8\n\t"
		"psq_l 9, 32(%[bone]), 0, 0\n\t"
		"psq_l 10, 40(%[bone]), 0, 0\n\t"
		"ps_muls0 2, 11, 8\n\t"
		"ps_muls0 3, 12, 8\n\t"
		"psq_l 11, 48(%[bone]), 0, 0\n\t"
		"psq_l 12, 56(%[bone]), 0, 0\n\t"
		"ps_muls0 4, 9, 8\n\t"
		"ps_muls0 5, 10, 8\n\t"
		"ps_muls0 6, 11, 8\n\t"
		"ps_muls0 7, 12, 8\n\t"
		"cmpwi %[rest], 0\n\t"
		"beq 2f\n\t"
		"mtctr %[rest]\n"
		"1:\n\t"
		"lwzu %[bone], 4(%[b])\n\t"
		"lfsu 8, 4(%[w])\n\t"
		"psq_l 9, 0(%[bone]), 0, 0\n\t"
		"psq_l 10, 8(%[bone]), 0, 0\n\t"
		"psq_l 11, 16(%[bone]), 0, 0\n\t"
		"psq_l 12, 24(%[bone]), 0, 0\n\t"
		"ps_madds0 0, 9, 8, 0\n\t"
		"ps_madds0 1, 10, 8, 1\n\t"
		"psq_l 9, 32(%[bone]), 0, 0\n\t"
		"psq_l 10, 40(%[bone]), 0, 0\n\t"
		"ps_madds0 2, 11, 8, 2\n\t"
		"ps_madds0 3, 12, 8, 3\n\t"
		"psq_l 11, 48(%[bone]), 0, 0\n\t"
		"psq_l 12, 56(%[bone]), 0, 0\n\t"
		"ps_madds0 4, 9, 8, 4\n\t"
		"ps_madds0 5, 10, 8, 5\n\t"
		"ps_madds0 6, 11, 8, 6\n\t"
		"ps_madds0 7, 12, 8, 7\n\t"
		"bdnz 1b\n"
		"2:\n\t"
		// Position: xy = r0.xy*x + r1.xy*y + r2.xy*z + r3.xy, z likewise from the zw pairs.
		"psq_l 9, 0(%[pos]), 0, 0\n\t"    // x, y
		"psq_l 10, 8(%[pos]), 0, 0\n\t"   // z, -
		"ps_madds0 11, 0, 9, 6\n\t"
		"ps_madds0 12, 1, 9, 7\n\t"
		"ps_madds1 11, 2, 9, 11\n\t"
		"ps_madds1 12, 3, 9, 12\n\t"
		"ps_madds0 11, 4, 10, 11\n\t"
		"ps_madds0 12, 5, 10, 12\n\t"
		"stfs 11, 0(%[op])\n\t"
		"ps_merge11 13, 11, 11\n\t"
		"stfs 12, 8(%[op])\n\t"
		"stfs 13, 4(%[op])\n\t"
		// Normal: the same without r3.
		"psq_l 9, 0(%[nrm]), 0, 0\n\t"
		"psq_l 10, 8(%[nrm]), 0, 0\n\t"
		"ps_muls0 11, 0, 9\n\t"
		"ps_muls0 12, 1, 9\n\t"
		"ps_madds1 11, 2, 9, 11\n\t"
		"ps_madds1 12, 3, 9, 12\n\t"
		"ps_madds0 11, 4, 10, 11\n\t"
		"ps_madds0 12, 5, 10, 12\n\t"
		"stfs 11, 0(%[on])\n\t"
		"ps_merge11 13, 11, 11\n\t"
		"stfs 12, 8(%[on])\n\t"
		"stfs 13, 4(%[on])\n\t"
		: [w] "+b"(w), [b] "+b"(b), [bone] "=&b"(bone)
		: [rest] "r"(rest), [pos] "b"(pos4), [nrm] "b"(nrm4), [op] "b"(outPos), [on] "b"(outNrm)
		: "fr0", "fr1", "fr2", "fr3", "fr4", "fr5", "fr6", "fr7", "fr8", "fr9", "fr10", "fr11", "fr12", "fr13", "ctr", "cr0", "memory");
}

// The scalar sum and transforms, as DecodeWiiU_Skin did before (the reference for the check below).
static inline void WiiUSkinScalar(const float *weights, const float *const *bones, int m, const float *pos4, const float *nrm4, float *outPos, float *outNrm) {
	float skin[12] = {};
	for (int j = 0; j < m; j++) {
		for (int r = 0; r < 4; r++)
			for (int c = 0; c < 3; c++)
				skin[r * 3 + c] += weights[j] * bones[j][r * 4 + c];
	}
	Norm3ByMatrix43(outNrm, nrm4, skin);
	Vec3ByMatrix43(outPos, pos4, skin);
}

// Whether the paired singles kernel matches the scalar code here (GQR0 being plain floats, mainly).
static bool WiiUSkinPSCheck() {
	alignas(8) float boneData[8][16];
	alignas(8) float pos4[4] = { 0.25f, -0.5f, 0.75f, 0.0f };
	alignas(8) float nrm4[4] = { 0.6f, 0.0f, -0.8f, 0.0f };
	float weights[8];
	const float *bones[8];
	u32 seed = 12345;
	auto rnd = [&]() { seed = seed * 1664525 + 1013904223; return (float)(seed >> 8) / 16777216.0f * 2.0f - 1.0f; };
	for (int j = 0; j < 8; j++) {
		for (int i = 0; i < 16; i++)
			boneData[j][i] = (i & 3) == 3 ? 0.0f : rnd();
		weights[j] = rnd() * 0.5f + 0.5f;
		bones[j] = boneData[j];
	}
	for (int m = 1; m <= 8; m++) {
		float p1[3], n1[3], p2[3], n2[3];
		WiiUSkinPS(weights, bones, m, pos4, nrm4, p1, n1);
		WiiUSkinScalar(weights, bones, m, pos4, nrm4, p2, n2);
		for (int c = 0; c < 3; c++) {
			if (!(fabsf(p1[c] - p2[c]) <= 1e-4f) || !(fabsf(n1[c] - n2[c]) <= 1e-4f)) {
				ERROR_LOG(Log::G3D, "Wii U paired singles skinning doesn't match (m=%d c=%d: %f,%f vs %f,%f), not used", m, c, p1[c], n1[c], p2[c], n2[c]);
				return false;
			}
		}
	}
	NOTICE_LOG(Log::G3D, "Wii U paired singles skinning checked, in use");
	return true;
}

static bool WiiUSkinPSWorks() {
	static const bool works = WiiUSkinPSCheck();
	return works;
}
#endif

// Reads component i of a field as its bits: float bits for float formats, else the bits of the exact double
// 2^52 + 2^31 + v (an integer, signed for normals and positions, unsigned for weights and UV).
template <int FMT, bool isSigned>
static inline void WiiUReadField(const u8 *p, int i, u32 *fb, u64 *db) {
	if (FMT == 3) {
		*fb = ((const u32_le *)p)[i];
	} else {
		u32 v;
		if (FMT == 1)
			v = isSigned ? (u32)(s32)((const s8 *)p)[i] : (u32)p[i];
		else
			v = isSigned ? (u32)(s32)((const s16_le *)p)[i] : (u32)((const u16_le *)p)[i];
		*db = (0x43300000ULL << 32) | (v ^ 0x80000000);
	}
}

template <int FMT>
static inline float WiiUFieldValue(u32 fb, u64 db, float intScale) {
	if (FMT == 3) {
		float f;
		memcpy(&f, &fb, 4);
		return f;
	}
	double d;
	memcpy(&d, &db, 8);
	return (float)(d - 4503601774854144.0) * intScale;
}

template <int WT, int NW, int TC, int COL, int NRM, int POS, bool prescale>
static void DecodeWiiU_Skin(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	static const WiiUSkinLayout L = WiiUSkinLayoutFor(WT, NW, TC, COL, NRM, POS);
	const UVScale uv = *uvScaleOffset;
	const float wScale = WT == 1 ? (1.0f / 128.0f) : (1.0f / 32768.0f);
	const float tcScale = TC == 1 ? (1.0f / 128.0f) : (g_DoubleTextureCoordinates ? (1.0f / 16384.0f) : (1.0f / 32768.0f));
	const float nScale = NRM == 1 ? (1.0f / 128.0f) : (1.0f / 32768.0f);
	const float pScale = POS == 1 ? (1.0f / 128.0f) : (1.0f / 32768.0f);
	// Per vertex: NW weights, 2 UV, 3 normal, 3 position, as float bits or the bits of exact doubles.
	enum { CHUNK = 16, FIELDS = NW + 8 };
	u32 fbits[CHUNK * FIELDS];
	u64 dbits[CHUNK * FIELDS];
	bool fullAlpha = true;
	// The bones padded to 4x4 rows (r3 being the translation), for paired loads.
	alignas(8) float padded[NW][16];
	for (int j = 0; j < NW; j++) {
		const float *bone = &gstate.boneMatrix[j * 12];
		for (int r = 0; r < 4; r++) {
			padded[j][r * 4 + 0] = bone[r * 3 + 0];
			padded[j][r * 4 + 1] = bone[r * 3 + 1];
			padded[j][r * 4 + 2] = bone[r * 3 + 2];
			padded[j][r * 4 + 3] = 0.0f;
		}
	}
#if PPSSPP_PLATFORM(WIIU)
	const bool usePS = WiiUSkinPSWorks();
#endif

	for (int base = 0; base < count; base += CHUNK) {
		const int n = std::min((int)CHUNK, count - base);
		for (int k = 0; k < n; k++) {
			const u8 *src = srcp + (base + k) * L.size;
			u8 *dst = dstp + (base + k) * L.decStride;
			u32 *fb = &fbits[k * FIELDS];
			u64 *db = &dbits[k * FIELDS];
			for (int j = 0; j < NW; j++)
				WiiUReadField<WT, false>(src + L.weightoff, j, &fb[j], &db[j]);
			WiiUReadField<TC, false>(src + L.tcoff, 0, &fb[NW + 0], &db[NW + 0]);
			WiiUReadField<TC, false>(src + L.tcoff, 1, &fb[NW + 1], &db[NW + 1]);
			if (COL == 7) {
				const u8 *c = src + L.coloff;
				if (c[3] != 255)
					fullAlpha = false;
				memcpy(dst + L.decC0off, c, 4);
			} else if (COL != 0) {
				const u16 c = *(const u16_le *)(src + L.coloff);
				u32 rgba;
				if (COL == 4) {
					rgba = RGB565ToRGBA8888(c);
				} else if (COL == 5) {
					if (!(c >> 15))
						fullAlpha = false;
					rgba = RGBA5551ToRGBA8888(c);
				} else {
					if ((c >> 12) != 0xF)
						fullAlpha = false;
					rgba = RGBA4444ToRGBA8888(c);
				}
				*(u32_le *)(dst + L.decC0off) = rgba;
			}
			for (int c = 0; c < 3; c++) {
				if (NRM)
					WiiUReadField<NRM, true>(src + L.nrmoff, c, &fb[NW + 2 + c], &db[NW + 2 + c]);
				WiiUReadField<POS, true>(src + L.posoff, c, &fb[NW + 5 + c], &db[NW + 5 + c]);
			}
		}
		for (int k = 0; k < n; k++) {
			u8 *dst = dstp + (base + k) * L.decStride;
			const u32 *fb = &fbits[k * FIELDS];
			const u64 *db = &dbits[k * FIELDS];

			// The nonzero weights and their bones, in order (ComputeSkinMatrix skips the zero ones too).
			float wl[NW];
			const float *bl[NW];
			int m = 0;
			for (int j = 0; j < NW; j++) {
				const float w = WiiUFieldValue<WT>(fb[j], db[j], wScale);
				if (w != 0.0f) {
					wl[m] = w;
					bl[m] = padded[j];
					m++;
				}
			}

			float *uvOut = (float *)dst;
			const float u = WiiUFieldValue<TC>(fb[NW + 0], db[NW + 0], tcScale);
			const float v = WiiUFieldValue<TC>(fb[NW + 1], db[NW + 1], tcScale);
			uvOut[0] = prescale ? PrescaleUV(u, uv.uScale, uv.uOff) : u;
			uvOut[1] = prescale ? PrescaleUV(v, uv.vScale, uv.vOff) : v;

			alignas(8) float fn[4] = {}, fp[4];
			for (int c = 0; c < 3; c++) {
				if (NRM)
					fn[c] = WiiUFieldValue<NRM>(fb[NW + 2 + c], db[NW + 2 + c], nScale);
				fp[c] = WiiUFieldValue<POS>(fb[NW + 5 + c], db[NW + 5 + c], pScale);
			}
			fp[3] = 0.0f;
			float noNormal[3];
			float *outNrm = NRM ? (float *)(dst + L.decNrmoff) : noNormal;
			float *outPos = (float *)(dst + L.decPosoff);
			if (m == 0) {
				memset(outNrm, 0, 12);
				memset(outPos, 0, 12);
			}
#if PPSSPP_PLATFORM(WIIU)
			else if (usePS) {
				WiiUSkinPS(wl, bl, m, fp, fn, outPos, outNrm);
			}
#endif
			else {
				float skin[12] = {};
				for (int j = 0; j < m; j++) {
					for (int r = 0; r < 4; r++)
						for (int c = 0; c < 3; c++)
							skin[r * 3 + c] += wl[j] * bl[j][r * 4 + c];
				}
				if (NRM)
					Norm3ByMatrix43(outNrm, fn, skin);
				Vec3ByMatrix43(outPos, fp, skin);
			}
		}
	}
	if (!fullAlpha)
		gstate_c.vertexFullAlpha = false;
}

#define WIIU_SKIN_N(WT, TC, COL, NRM, POS, PS) \
	{ &DecodeWiiU_Skin<WT, 1, TC, COL, NRM, POS, PS>, &DecodeWiiU_Skin<WT, 2, TC, COL, NRM, POS, PS>, &DecodeWiiU_Skin<WT, 3, TC, COL, NRM, POS, PS>, &DecodeWiiU_Skin<WT, 4, TC, COL, NRM, POS, PS>, \
	  &DecodeWiiU_Skin<WT, 5, TC, COL, NRM, POS, PS>, &DecodeWiiU_Skin<WT, 6, TC, COL, NRM, POS, PS>, &DecodeWiiU_Skin<WT, 7, TC, COL, NRM, POS, PS>, &DecodeWiiU_Skin<WT, 8, TC, COL, NRM, POS, PS> }
#define WIIU_SKIN_FAMILY(WT, TC, COL, NRM, POS) \
	{ WT, TC, COL, NRM, POS, { WIIU_SKIN_N(WT, TC, COL, NRM, POS, true), WIIU_SKIN_N(WT, TC, COL, NRM, POS, false) } }

struct WiiUSkinFamily {
	int wt, tc, col, nrm, pos;
	WiiUVtxDecFunc funcs[2][8];
};

static const WiiUSkinFamily g_wiiuSkinFamilies[] = {
	WIIU_SKIN_FAMILY(2, 3, 0, 2, 2),  // u16 weights, float UV, s16 normal and position (Ippo)
	WIIU_SKIN_FAMILY(2, 3, 7, 2, 2),  // the same with an 8888 color (Ippo)
	WIIU_SKIN_FAMILY(3, 3, 7, 3, 3),  // all float, 8888 color (Ippo)
	WIIU_SKIN_FAMILY(3, 3, 0, 3, 3),  // all float, no color
	WIIU_SKIN_FAMILY(1, 2, 6, 0, 2),  // u8 weights, u16 UV, 4444 color, s16 position, no normal (Dissidia)
	WIIU_SKIN_FAMILY(1, 1, 0, 1, 2),  // u8 weights, u8 UV, s8 normal, s16 position
};

WiiUVtxDecFunc WiiUSkinDecoderFor(int wt, int nw, int tc, int col, int nrm, int pos, bool prescale) {
	if (nw < 1 || nw > 8)
		return nullptr;
	for (const auto &f : g_wiiuSkinFamilies) {
		if (f.wt == wt && f.tc == tc && f.col == col && f.nrm == nrm && f.pos == pos)
			return f.funcs[prescale ? 0 : 1][nw - 1];
	}
	return nullptr;
}


// Unskinned formats. Like the skinned ones: the fields of a chunk of vertices unpacked with integer instructions first,
// then converted, so no integer to float conversion waits on a store just made.
WiiUPlainLayout WiiUPlainLayoutFor(int tc, int col, int nrm, int pos) {
	static const int kSize[4] = { 0, 1, 2, 4 };
	WiiUPlainLayout l{};
	const int nsizeIn = nrm == 4 ? 1 : kSize[nrm];
	const int tsize = kSize[tc];
	int off = 0;
	int biggest = tsize;
	l.tcoff = off;
	off += tsize * 2;
	if (col) {
		const int csize = col == 7 ? 4 : 2;
		off = WiiUAlignUp(off, csize);
		l.coloff = off;
		off += csize;
		biggest = std::max(biggest, csize);
	}
	if (nrm) {
		off = WiiUAlignUp(off, nsizeIn);
		l.nrmoff = off;
		off += nsizeIn * 3;
		biggest = std::max(biggest, nsizeIn);
	}
	const int psize = kSize[pos];
	off = WiiUAlignUp(off, psize);
	l.posoff = off;
	off += psize * 3;
	biggest = std::max(biggest, psize);
	l.size = WiiUAlignUp(off, biggest);
	int d = 8;
	l.decC0off = col ? d : 0;
	if (col)
		d += 4;
	l.decNrmoff = nrm ? d : 0;
	l.decNrmFmt = 0;
	if (nrm == 1) {
		l.decNrmFmt = DEC_S8_3;
		d += 4;
	} else if (nrm == 2) {
		l.decNrmFmt = DEC_S16_3;
		d += 8;
	} else if (nrm == 3 || nrm == 4) {
		l.decNrmFmt = DEC_FLOAT_3;
		d += 12;
	}
	l.decPosoff = d;
	d += 12;
	l.decStride = d;
	return l;
}

// The float bits of v, or 0 for a NaN or an infinity (as CleanNaNInfs()).
static inline u32 WiiUCleanFloatBits(u32 v) {
	return (v & 0x7F800000) == 0x7F800000 ? 0 : v;
}

template <int TC, int COL, int NRM, int POS, bool prescale>
static void DecodeWiiU_Plain(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset) {
	static const WiiUPlainLayout L = WiiUPlainLayoutFor(TC, COL, NRM, POS);
	const UVScale uv = *uvScaleOffset;
	const float tcScale = TC == 1 ? (1.0f / 128.0f) : (g_DoubleTextureCoordinates ? (1.0f / 16384.0f) : (1.0f / 32768.0f));
	const float pScale = POS == 1 ? (1.0f / 128.0f) : (1.0f / 32768.0f);
	// Per vertex: 2 UV, 3 normal (only for s8 expanded to float), 3 position.
	enum { CHUNK = 16, FIELDS = 8 };
	u32 fbits[CHUNK * FIELDS];
	u64 dbits[CHUNK * FIELDS];
	bool fullAlpha = true;

	for (int base = 0; base < count; base += CHUNK) {
		const int n = std::min((int)CHUNK, count - base);
		for (int k = 0; k < n; k++) {
			const u8 *src = srcp + (base + k) * L.size;
			u8 *dst = dstp + (base + k) * L.decStride;
			u32 *fb = &fbits[k * FIELDS];
			u64 *db = &dbits[k * FIELDS];
			WiiUReadField<TC, false>(src + L.tcoff, 0, &fb[0], &db[0]);
			WiiUReadField<TC, false>(src + L.tcoff, 1, &fb[1], &db[1]);
			if (COL == 7) {
				const u8 *c = src + L.coloff;
				if (c[3] != 255)
					fullAlpha = false;
				memcpy(dst + L.decC0off, c, 4);
			} else if (COL != 0) {
				const u16 c = *(const u16_le *)(src + L.coloff);
				u32 rgba;
				if (COL == 4) {
					rgba = RGB565ToRGBA8888(c);
				} else if (COL == 5) {
					if (!(c >> 15))
						fullAlpha = false;
					rgba = RGBA5551ToRGBA8888(c);
				} else {
					if ((c >> 12) != 0xF)
						fullAlpha = false;
					rgba = RGBA4444ToRGBA8888(c);
				}
				*(u32_le *)(dst + L.decC0off) = rgba;
			}
			if (NRM == 1) {
				const s8 *sv = (const s8 *)(src + L.nrmoff);
				s8 *out = (s8 *)(dst + L.decNrmoff);
				out[0] = sv[0];
				out[1] = sv[1];
				out[2] = sv[2];
				out[3] = 0;
			} else if (NRM == 2) {
				const s16_le *sv = (const s16_le *)(src + L.nrmoff);
				s16 *out = (s16 *)(dst + L.decNrmoff);
				out[0] = sv[0];
				out[1] = sv[1];
				out[2] = sv[2];
				out[3] = 0;
			} else if (NRM == 3) {
				const u32_le *fv = (const u32_le *)(src + L.nrmoff);
				u32 *out = (u32 *)(dst + L.decNrmoff);
				out[0] = fv[0];
				out[1] = fv[1];
				out[2] = fv[2];
			} else if (NRM == 4) {
				for (int c = 0; c < 3; c++)
					WiiUReadField<1, true>(src + L.nrmoff, c, &fb[2 + c], &db[2 + c]);
			}
			if (POS == 3) {
				const u32_le *pv = (const u32_le *)(src + L.posoff);
				u32 *out = (u32 *)(dst + L.decPosoff);
				out[0] = WiiUCleanFloatBits(pv[0]);
				out[1] = WiiUCleanFloatBits(pv[1]);
				out[2] = WiiUCleanFloatBits(pv[2]);
			} else {
				for (int c = 0; c < 3; c++)
					WiiUReadField<POS, true>(src + L.posoff, c, &fb[5 + c], &db[5 + c]);
			}
		}
		for (int k = 0; k < n; k++) {
			u8 *dst = dstp + (base + k) * L.decStride;
			const u32 *fb = &fbits[k * FIELDS];
			const u64 *db = &dbits[k * FIELDS];
			float *uvOut = (float *)dst;
			const float u = WiiUFieldValue<TC>(fb[0], db[0], tcScale);
			const float v = WiiUFieldValue<TC>(fb[1], db[1], tcScale);
			uvOut[0] = prescale ? PrescaleUV(u, uv.uScale, uv.uOff) : u;
			uvOut[1] = prescale ? PrescaleUV(v, uv.vScale, uv.vOff) : v;
			if (NRM == 4) {
				float *out = (float *)(dst + L.decNrmoff);
				for (int c = 0; c < 3; c++)
					out[c] = WiiUFieldValue<1>(fb[2 + c], db[2 + c], 1.0f / 128.0f);
			}
			if (POS != 3) {
				float *out = (float *)(dst + L.decPosoff);
				for (int c = 0; c < 3; c++)
					out[c] = WiiUFieldValue<POS>(fb[5 + c], db[5 + c], pScale);
			}
		}
	}
	if (!fullAlpha)
		gstate_c.vertexFullAlpha = false;
}

struct WiiUPlainEntry {
	int tc, col, nrm, pos;
	WiiUVtxDecFunc funcs[2];
};

static const WiiUPlainEntry g_wiiuPlain[] = {
	{ 1, 0, 0, 1, &DecodeWiiU_Plain<1, 0, 0, 1, true>, &DecodeWiiU_Plain<1, 0, 0, 1, false> },
	{ 1, 0, 0, 2, &DecodeWiiU_Plain<1, 0, 0, 2, true>, &DecodeWiiU_Plain<1, 0, 0, 2, false> },
	{ 1, 0, 0, 3, &DecodeWiiU_Plain<1, 0, 0, 3, true>, &DecodeWiiU_Plain<1, 0, 0, 3, false> },
	{ 1, 0, 1, 1, &DecodeWiiU_Plain<1, 0, 1, 1, true>, &DecodeWiiU_Plain<1, 0, 1, 1, false> },
	{ 1, 0, 1, 2, &DecodeWiiU_Plain<1, 0, 1, 2, true>, &DecodeWiiU_Plain<1, 0, 1, 2, false> },
	{ 1, 0, 1, 3, &DecodeWiiU_Plain<1, 0, 1, 3, true>, &DecodeWiiU_Plain<1, 0, 1, 3, false> },
	{ 1, 0, 2, 1, &DecodeWiiU_Plain<1, 0, 2, 1, true>, &DecodeWiiU_Plain<1, 0, 2, 1, false> },
	{ 1, 0, 2, 2, &DecodeWiiU_Plain<1, 0, 2, 2, true>, &DecodeWiiU_Plain<1, 0, 2, 2, false> },
	{ 1, 0, 2, 3, &DecodeWiiU_Plain<1, 0, 2, 3, true>, &DecodeWiiU_Plain<1, 0, 2, 3, false> },
	{ 1, 0, 3, 1, &DecodeWiiU_Plain<1, 0, 3, 1, true>, &DecodeWiiU_Plain<1, 0, 3, 1, false> },
	{ 1, 0, 3, 2, &DecodeWiiU_Plain<1, 0, 3, 2, true>, &DecodeWiiU_Plain<1, 0, 3, 2, false> },
	{ 1, 0, 3, 3, &DecodeWiiU_Plain<1, 0, 3, 3, true>, &DecodeWiiU_Plain<1, 0, 3, 3, false> },
	{ 1, 0, 4, 1, &DecodeWiiU_Plain<1, 0, 4, 1, true>, &DecodeWiiU_Plain<1, 0, 4, 1, false> },
	{ 1, 0, 4, 2, &DecodeWiiU_Plain<1, 0, 4, 2, true>, &DecodeWiiU_Plain<1, 0, 4, 2, false> },
	{ 1, 0, 4, 3, &DecodeWiiU_Plain<1, 0, 4, 3, true>, &DecodeWiiU_Plain<1, 0, 4, 3, false> },
	{ 1, 4, 0, 1, &DecodeWiiU_Plain<1, 4, 0, 1, true>, &DecodeWiiU_Plain<1, 4, 0, 1, false> },
	{ 1, 4, 0, 2, &DecodeWiiU_Plain<1, 4, 0, 2, true>, &DecodeWiiU_Plain<1, 4, 0, 2, false> },
	{ 1, 4, 0, 3, &DecodeWiiU_Plain<1, 4, 0, 3, true>, &DecodeWiiU_Plain<1, 4, 0, 3, false> },
	{ 1, 4, 1, 1, &DecodeWiiU_Plain<1, 4, 1, 1, true>, &DecodeWiiU_Plain<1, 4, 1, 1, false> },
	{ 1, 4, 1, 2, &DecodeWiiU_Plain<1, 4, 1, 2, true>, &DecodeWiiU_Plain<1, 4, 1, 2, false> },
	{ 1, 4, 1, 3, &DecodeWiiU_Plain<1, 4, 1, 3, true>, &DecodeWiiU_Plain<1, 4, 1, 3, false> },
	{ 1, 4, 2, 1, &DecodeWiiU_Plain<1, 4, 2, 1, true>, &DecodeWiiU_Plain<1, 4, 2, 1, false> },
	{ 1, 4, 2, 2, &DecodeWiiU_Plain<1, 4, 2, 2, true>, &DecodeWiiU_Plain<1, 4, 2, 2, false> },
	{ 1, 4, 2, 3, &DecodeWiiU_Plain<1, 4, 2, 3, true>, &DecodeWiiU_Plain<1, 4, 2, 3, false> },
	{ 1, 4, 3, 1, &DecodeWiiU_Plain<1, 4, 3, 1, true>, &DecodeWiiU_Plain<1, 4, 3, 1, false> },
	{ 1, 4, 3, 2, &DecodeWiiU_Plain<1, 4, 3, 2, true>, &DecodeWiiU_Plain<1, 4, 3, 2, false> },
	{ 1, 4, 3, 3, &DecodeWiiU_Plain<1, 4, 3, 3, true>, &DecodeWiiU_Plain<1, 4, 3, 3, false> },
	{ 1, 4, 4, 1, &DecodeWiiU_Plain<1, 4, 4, 1, true>, &DecodeWiiU_Plain<1, 4, 4, 1, false> },
	{ 1, 4, 4, 2, &DecodeWiiU_Plain<1, 4, 4, 2, true>, &DecodeWiiU_Plain<1, 4, 4, 2, false> },
	{ 1, 4, 4, 3, &DecodeWiiU_Plain<1, 4, 4, 3, true>, &DecodeWiiU_Plain<1, 4, 4, 3, false> },
	{ 1, 5, 0, 1, &DecodeWiiU_Plain<1, 5, 0, 1, true>, &DecodeWiiU_Plain<1, 5, 0, 1, false> },
	{ 1, 5, 0, 2, &DecodeWiiU_Plain<1, 5, 0, 2, true>, &DecodeWiiU_Plain<1, 5, 0, 2, false> },
	{ 1, 5, 0, 3, &DecodeWiiU_Plain<1, 5, 0, 3, true>, &DecodeWiiU_Plain<1, 5, 0, 3, false> },
	{ 1, 5, 1, 1, &DecodeWiiU_Plain<1, 5, 1, 1, true>, &DecodeWiiU_Plain<1, 5, 1, 1, false> },
	{ 1, 5, 1, 2, &DecodeWiiU_Plain<1, 5, 1, 2, true>, &DecodeWiiU_Plain<1, 5, 1, 2, false> },
	{ 1, 5, 1, 3, &DecodeWiiU_Plain<1, 5, 1, 3, true>, &DecodeWiiU_Plain<1, 5, 1, 3, false> },
	{ 1, 5, 2, 1, &DecodeWiiU_Plain<1, 5, 2, 1, true>, &DecodeWiiU_Plain<1, 5, 2, 1, false> },
	{ 1, 5, 2, 2, &DecodeWiiU_Plain<1, 5, 2, 2, true>, &DecodeWiiU_Plain<1, 5, 2, 2, false> },
	{ 1, 5, 2, 3, &DecodeWiiU_Plain<1, 5, 2, 3, true>, &DecodeWiiU_Plain<1, 5, 2, 3, false> },
	{ 1, 5, 3, 1, &DecodeWiiU_Plain<1, 5, 3, 1, true>, &DecodeWiiU_Plain<1, 5, 3, 1, false> },
	{ 1, 5, 3, 2, &DecodeWiiU_Plain<1, 5, 3, 2, true>, &DecodeWiiU_Plain<1, 5, 3, 2, false> },
	{ 1, 5, 3, 3, &DecodeWiiU_Plain<1, 5, 3, 3, true>, &DecodeWiiU_Plain<1, 5, 3, 3, false> },
	{ 1, 5, 4, 1, &DecodeWiiU_Plain<1, 5, 4, 1, true>, &DecodeWiiU_Plain<1, 5, 4, 1, false> },
	{ 1, 5, 4, 2, &DecodeWiiU_Plain<1, 5, 4, 2, true>, &DecodeWiiU_Plain<1, 5, 4, 2, false> },
	{ 1, 5, 4, 3, &DecodeWiiU_Plain<1, 5, 4, 3, true>, &DecodeWiiU_Plain<1, 5, 4, 3, false> },
	{ 1, 6, 0, 1, &DecodeWiiU_Plain<1, 6, 0, 1, true>, &DecodeWiiU_Plain<1, 6, 0, 1, false> },
	{ 1, 6, 0, 2, &DecodeWiiU_Plain<1, 6, 0, 2, true>, &DecodeWiiU_Plain<1, 6, 0, 2, false> },
	{ 1, 6, 0, 3, &DecodeWiiU_Plain<1, 6, 0, 3, true>, &DecodeWiiU_Plain<1, 6, 0, 3, false> },
	{ 1, 6, 1, 1, &DecodeWiiU_Plain<1, 6, 1, 1, true>, &DecodeWiiU_Plain<1, 6, 1, 1, false> },
	{ 1, 6, 1, 2, &DecodeWiiU_Plain<1, 6, 1, 2, true>, &DecodeWiiU_Plain<1, 6, 1, 2, false> },
	{ 1, 6, 1, 3, &DecodeWiiU_Plain<1, 6, 1, 3, true>, &DecodeWiiU_Plain<1, 6, 1, 3, false> },
	{ 1, 6, 2, 1, &DecodeWiiU_Plain<1, 6, 2, 1, true>, &DecodeWiiU_Plain<1, 6, 2, 1, false> },
	{ 1, 6, 2, 2, &DecodeWiiU_Plain<1, 6, 2, 2, true>, &DecodeWiiU_Plain<1, 6, 2, 2, false> },
	{ 1, 6, 2, 3, &DecodeWiiU_Plain<1, 6, 2, 3, true>, &DecodeWiiU_Plain<1, 6, 2, 3, false> },
	{ 1, 6, 3, 1, &DecodeWiiU_Plain<1, 6, 3, 1, true>, &DecodeWiiU_Plain<1, 6, 3, 1, false> },
	{ 1, 6, 3, 2, &DecodeWiiU_Plain<1, 6, 3, 2, true>, &DecodeWiiU_Plain<1, 6, 3, 2, false> },
	{ 1, 6, 3, 3, &DecodeWiiU_Plain<1, 6, 3, 3, true>, &DecodeWiiU_Plain<1, 6, 3, 3, false> },
	{ 1, 6, 4, 1, &DecodeWiiU_Plain<1, 6, 4, 1, true>, &DecodeWiiU_Plain<1, 6, 4, 1, false> },
	{ 1, 6, 4, 2, &DecodeWiiU_Plain<1, 6, 4, 2, true>, &DecodeWiiU_Plain<1, 6, 4, 2, false> },
	{ 1, 6, 4, 3, &DecodeWiiU_Plain<1, 6, 4, 3, true>, &DecodeWiiU_Plain<1, 6, 4, 3, false> },
	{ 1, 7, 0, 1, &DecodeWiiU_Plain<1, 7, 0, 1, true>, &DecodeWiiU_Plain<1, 7, 0, 1, false> },
	{ 1, 7, 0, 2, &DecodeWiiU_Plain<1, 7, 0, 2, true>, &DecodeWiiU_Plain<1, 7, 0, 2, false> },
	{ 1, 7, 0, 3, &DecodeWiiU_Plain<1, 7, 0, 3, true>, &DecodeWiiU_Plain<1, 7, 0, 3, false> },
	{ 1, 7, 1, 1, &DecodeWiiU_Plain<1, 7, 1, 1, true>, &DecodeWiiU_Plain<1, 7, 1, 1, false> },
	{ 1, 7, 1, 2, &DecodeWiiU_Plain<1, 7, 1, 2, true>, &DecodeWiiU_Plain<1, 7, 1, 2, false> },
	{ 1, 7, 1, 3, &DecodeWiiU_Plain<1, 7, 1, 3, true>, &DecodeWiiU_Plain<1, 7, 1, 3, false> },
	{ 1, 7, 2, 1, &DecodeWiiU_Plain<1, 7, 2, 1, true>, &DecodeWiiU_Plain<1, 7, 2, 1, false> },
	{ 1, 7, 2, 2, &DecodeWiiU_Plain<1, 7, 2, 2, true>, &DecodeWiiU_Plain<1, 7, 2, 2, false> },
	{ 1, 7, 2, 3, &DecodeWiiU_Plain<1, 7, 2, 3, true>, &DecodeWiiU_Plain<1, 7, 2, 3, false> },
	{ 1, 7, 3, 1, &DecodeWiiU_Plain<1, 7, 3, 1, true>, &DecodeWiiU_Plain<1, 7, 3, 1, false> },
	{ 1, 7, 3, 2, &DecodeWiiU_Plain<1, 7, 3, 2, true>, &DecodeWiiU_Plain<1, 7, 3, 2, false> },
	{ 1, 7, 3, 3, &DecodeWiiU_Plain<1, 7, 3, 3, true>, &DecodeWiiU_Plain<1, 7, 3, 3, false> },
	{ 1, 7, 4, 1, &DecodeWiiU_Plain<1, 7, 4, 1, true>, &DecodeWiiU_Plain<1, 7, 4, 1, false> },
	{ 1, 7, 4, 2, &DecodeWiiU_Plain<1, 7, 4, 2, true>, &DecodeWiiU_Plain<1, 7, 4, 2, false> },
	{ 1, 7, 4, 3, &DecodeWiiU_Plain<1, 7, 4, 3, true>, &DecodeWiiU_Plain<1, 7, 4, 3, false> },
	{ 2, 0, 0, 1, &DecodeWiiU_Plain<2, 0, 0, 1, true>, &DecodeWiiU_Plain<2, 0, 0, 1, false> },
	{ 2, 0, 0, 2, &DecodeWiiU_Plain<2, 0, 0, 2, true>, &DecodeWiiU_Plain<2, 0, 0, 2, false> },
	{ 2, 0, 0, 3, &DecodeWiiU_Plain<2, 0, 0, 3, true>, &DecodeWiiU_Plain<2, 0, 0, 3, false> },
	{ 2, 0, 1, 1, &DecodeWiiU_Plain<2, 0, 1, 1, true>, &DecodeWiiU_Plain<2, 0, 1, 1, false> },
	{ 2, 0, 1, 2, &DecodeWiiU_Plain<2, 0, 1, 2, true>, &DecodeWiiU_Plain<2, 0, 1, 2, false> },
	{ 2, 0, 1, 3, &DecodeWiiU_Plain<2, 0, 1, 3, true>, &DecodeWiiU_Plain<2, 0, 1, 3, false> },
	{ 2, 0, 2, 1, &DecodeWiiU_Plain<2, 0, 2, 1, true>, &DecodeWiiU_Plain<2, 0, 2, 1, false> },
	{ 2, 0, 2, 2, &DecodeWiiU_Plain<2, 0, 2, 2, true>, &DecodeWiiU_Plain<2, 0, 2, 2, false> },
	{ 2, 0, 2, 3, &DecodeWiiU_Plain<2, 0, 2, 3, true>, &DecodeWiiU_Plain<2, 0, 2, 3, false> },
	{ 2, 0, 3, 1, &DecodeWiiU_Plain<2, 0, 3, 1, true>, &DecodeWiiU_Plain<2, 0, 3, 1, false> },
	{ 2, 0, 3, 2, &DecodeWiiU_Plain<2, 0, 3, 2, true>, &DecodeWiiU_Plain<2, 0, 3, 2, false> },
	{ 2, 0, 3, 3, &DecodeWiiU_Plain<2, 0, 3, 3, true>, &DecodeWiiU_Plain<2, 0, 3, 3, false> },
	{ 2, 0, 4, 1, &DecodeWiiU_Plain<2, 0, 4, 1, true>, &DecodeWiiU_Plain<2, 0, 4, 1, false> },
	{ 2, 0, 4, 2, &DecodeWiiU_Plain<2, 0, 4, 2, true>, &DecodeWiiU_Plain<2, 0, 4, 2, false> },
	{ 2, 0, 4, 3, &DecodeWiiU_Plain<2, 0, 4, 3, true>, &DecodeWiiU_Plain<2, 0, 4, 3, false> },
	{ 2, 4, 0, 1, &DecodeWiiU_Plain<2, 4, 0, 1, true>, &DecodeWiiU_Plain<2, 4, 0, 1, false> },
	{ 2, 4, 0, 2, &DecodeWiiU_Plain<2, 4, 0, 2, true>, &DecodeWiiU_Plain<2, 4, 0, 2, false> },
	{ 2, 4, 0, 3, &DecodeWiiU_Plain<2, 4, 0, 3, true>, &DecodeWiiU_Plain<2, 4, 0, 3, false> },
	{ 2, 4, 1, 1, &DecodeWiiU_Plain<2, 4, 1, 1, true>, &DecodeWiiU_Plain<2, 4, 1, 1, false> },
	{ 2, 4, 1, 2, &DecodeWiiU_Plain<2, 4, 1, 2, true>, &DecodeWiiU_Plain<2, 4, 1, 2, false> },
	{ 2, 4, 1, 3, &DecodeWiiU_Plain<2, 4, 1, 3, true>, &DecodeWiiU_Plain<2, 4, 1, 3, false> },
	{ 2, 4, 2, 1, &DecodeWiiU_Plain<2, 4, 2, 1, true>, &DecodeWiiU_Plain<2, 4, 2, 1, false> },
	{ 2, 4, 2, 2, &DecodeWiiU_Plain<2, 4, 2, 2, true>, &DecodeWiiU_Plain<2, 4, 2, 2, false> },
	{ 2, 4, 2, 3, &DecodeWiiU_Plain<2, 4, 2, 3, true>, &DecodeWiiU_Plain<2, 4, 2, 3, false> },
	{ 2, 4, 3, 1, &DecodeWiiU_Plain<2, 4, 3, 1, true>, &DecodeWiiU_Plain<2, 4, 3, 1, false> },
	{ 2, 4, 3, 2, &DecodeWiiU_Plain<2, 4, 3, 2, true>, &DecodeWiiU_Plain<2, 4, 3, 2, false> },
	{ 2, 4, 3, 3, &DecodeWiiU_Plain<2, 4, 3, 3, true>, &DecodeWiiU_Plain<2, 4, 3, 3, false> },
	{ 2, 4, 4, 1, &DecodeWiiU_Plain<2, 4, 4, 1, true>, &DecodeWiiU_Plain<2, 4, 4, 1, false> },
	{ 2, 4, 4, 2, &DecodeWiiU_Plain<2, 4, 4, 2, true>, &DecodeWiiU_Plain<2, 4, 4, 2, false> },
	{ 2, 4, 4, 3, &DecodeWiiU_Plain<2, 4, 4, 3, true>, &DecodeWiiU_Plain<2, 4, 4, 3, false> },
	{ 2, 5, 0, 1, &DecodeWiiU_Plain<2, 5, 0, 1, true>, &DecodeWiiU_Plain<2, 5, 0, 1, false> },
	{ 2, 5, 0, 2, &DecodeWiiU_Plain<2, 5, 0, 2, true>, &DecodeWiiU_Plain<2, 5, 0, 2, false> },
	{ 2, 5, 0, 3, &DecodeWiiU_Plain<2, 5, 0, 3, true>, &DecodeWiiU_Plain<2, 5, 0, 3, false> },
	{ 2, 5, 1, 1, &DecodeWiiU_Plain<2, 5, 1, 1, true>, &DecodeWiiU_Plain<2, 5, 1, 1, false> },
	{ 2, 5, 1, 2, &DecodeWiiU_Plain<2, 5, 1, 2, true>, &DecodeWiiU_Plain<2, 5, 1, 2, false> },
	{ 2, 5, 1, 3, &DecodeWiiU_Plain<2, 5, 1, 3, true>, &DecodeWiiU_Plain<2, 5, 1, 3, false> },
	{ 2, 5, 2, 1, &DecodeWiiU_Plain<2, 5, 2, 1, true>, &DecodeWiiU_Plain<2, 5, 2, 1, false> },
	{ 2, 5, 2, 2, &DecodeWiiU_Plain<2, 5, 2, 2, true>, &DecodeWiiU_Plain<2, 5, 2, 2, false> },
	{ 2, 5, 2, 3, &DecodeWiiU_Plain<2, 5, 2, 3, true>, &DecodeWiiU_Plain<2, 5, 2, 3, false> },
	{ 2, 5, 3, 1, &DecodeWiiU_Plain<2, 5, 3, 1, true>, &DecodeWiiU_Plain<2, 5, 3, 1, false> },
	{ 2, 5, 3, 2, &DecodeWiiU_Plain<2, 5, 3, 2, true>, &DecodeWiiU_Plain<2, 5, 3, 2, false> },
	{ 2, 5, 3, 3, &DecodeWiiU_Plain<2, 5, 3, 3, true>, &DecodeWiiU_Plain<2, 5, 3, 3, false> },
	{ 2, 5, 4, 1, &DecodeWiiU_Plain<2, 5, 4, 1, true>, &DecodeWiiU_Plain<2, 5, 4, 1, false> },
	{ 2, 5, 4, 2, &DecodeWiiU_Plain<2, 5, 4, 2, true>, &DecodeWiiU_Plain<2, 5, 4, 2, false> },
	{ 2, 5, 4, 3, &DecodeWiiU_Plain<2, 5, 4, 3, true>, &DecodeWiiU_Plain<2, 5, 4, 3, false> },
	{ 2, 6, 0, 1, &DecodeWiiU_Plain<2, 6, 0, 1, true>, &DecodeWiiU_Plain<2, 6, 0, 1, false> },
	{ 2, 6, 0, 2, &DecodeWiiU_Plain<2, 6, 0, 2, true>, &DecodeWiiU_Plain<2, 6, 0, 2, false> },
	{ 2, 6, 0, 3, &DecodeWiiU_Plain<2, 6, 0, 3, true>, &DecodeWiiU_Plain<2, 6, 0, 3, false> },
	{ 2, 6, 1, 1, &DecodeWiiU_Plain<2, 6, 1, 1, true>, &DecodeWiiU_Plain<2, 6, 1, 1, false> },
	{ 2, 6, 1, 2, &DecodeWiiU_Plain<2, 6, 1, 2, true>, &DecodeWiiU_Plain<2, 6, 1, 2, false> },
	{ 2, 6, 1, 3, &DecodeWiiU_Plain<2, 6, 1, 3, true>, &DecodeWiiU_Plain<2, 6, 1, 3, false> },
	{ 2, 6, 2, 1, &DecodeWiiU_Plain<2, 6, 2, 1, true>, &DecodeWiiU_Plain<2, 6, 2, 1, false> },
	{ 2, 6, 2, 2, &DecodeWiiU_Plain<2, 6, 2, 2, true>, &DecodeWiiU_Plain<2, 6, 2, 2, false> },
	{ 2, 6, 2, 3, &DecodeWiiU_Plain<2, 6, 2, 3, true>, &DecodeWiiU_Plain<2, 6, 2, 3, false> },
	{ 2, 6, 3, 1, &DecodeWiiU_Plain<2, 6, 3, 1, true>, &DecodeWiiU_Plain<2, 6, 3, 1, false> },
	{ 2, 6, 3, 2, &DecodeWiiU_Plain<2, 6, 3, 2, true>, &DecodeWiiU_Plain<2, 6, 3, 2, false> },
	{ 2, 6, 3, 3, &DecodeWiiU_Plain<2, 6, 3, 3, true>, &DecodeWiiU_Plain<2, 6, 3, 3, false> },
	{ 2, 6, 4, 1, &DecodeWiiU_Plain<2, 6, 4, 1, true>, &DecodeWiiU_Plain<2, 6, 4, 1, false> },
	{ 2, 6, 4, 2, &DecodeWiiU_Plain<2, 6, 4, 2, true>, &DecodeWiiU_Plain<2, 6, 4, 2, false> },
	{ 2, 6, 4, 3, &DecodeWiiU_Plain<2, 6, 4, 3, true>, &DecodeWiiU_Plain<2, 6, 4, 3, false> },
	{ 2, 7, 0, 1, &DecodeWiiU_Plain<2, 7, 0, 1, true>, &DecodeWiiU_Plain<2, 7, 0, 1, false> },
	{ 2, 7, 0, 2, &DecodeWiiU_Plain<2, 7, 0, 2, true>, &DecodeWiiU_Plain<2, 7, 0, 2, false> },
	{ 2, 7, 0, 3, &DecodeWiiU_Plain<2, 7, 0, 3, true>, &DecodeWiiU_Plain<2, 7, 0, 3, false> },
	{ 2, 7, 1, 1, &DecodeWiiU_Plain<2, 7, 1, 1, true>, &DecodeWiiU_Plain<2, 7, 1, 1, false> },
	{ 2, 7, 1, 2, &DecodeWiiU_Plain<2, 7, 1, 2, true>, &DecodeWiiU_Plain<2, 7, 1, 2, false> },
	{ 2, 7, 1, 3, &DecodeWiiU_Plain<2, 7, 1, 3, true>, &DecodeWiiU_Plain<2, 7, 1, 3, false> },
	{ 2, 7, 2, 1, &DecodeWiiU_Plain<2, 7, 2, 1, true>, &DecodeWiiU_Plain<2, 7, 2, 1, false> },
	{ 2, 7, 2, 2, &DecodeWiiU_Plain<2, 7, 2, 2, true>, &DecodeWiiU_Plain<2, 7, 2, 2, false> },
	{ 2, 7, 2, 3, &DecodeWiiU_Plain<2, 7, 2, 3, true>, &DecodeWiiU_Plain<2, 7, 2, 3, false> },
	{ 2, 7, 3, 1, &DecodeWiiU_Plain<2, 7, 3, 1, true>, &DecodeWiiU_Plain<2, 7, 3, 1, false> },
	{ 2, 7, 3, 2, &DecodeWiiU_Plain<2, 7, 3, 2, true>, &DecodeWiiU_Plain<2, 7, 3, 2, false> },
	{ 2, 7, 3, 3, &DecodeWiiU_Plain<2, 7, 3, 3, true>, &DecodeWiiU_Plain<2, 7, 3, 3, false> },
	{ 2, 7, 4, 1, &DecodeWiiU_Plain<2, 7, 4, 1, true>, &DecodeWiiU_Plain<2, 7, 4, 1, false> },
	{ 2, 7, 4, 2, &DecodeWiiU_Plain<2, 7, 4, 2, true>, &DecodeWiiU_Plain<2, 7, 4, 2, false> },
	{ 2, 7, 4, 3, &DecodeWiiU_Plain<2, 7, 4, 3, true>, &DecodeWiiU_Plain<2, 7, 4, 3, false> },
	{ 3, 0, 0, 1, &DecodeWiiU_Plain<3, 0, 0, 1, true>, &DecodeWiiU_Plain<3, 0, 0, 1, false> },
	{ 3, 0, 0, 2, &DecodeWiiU_Plain<3, 0, 0, 2, true>, &DecodeWiiU_Plain<3, 0, 0, 2, false> },
	{ 3, 0, 0, 3, &DecodeWiiU_Plain<3, 0, 0, 3, true>, &DecodeWiiU_Plain<3, 0, 0, 3, false> },
	{ 3, 0, 1, 1, &DecodeWiiU_Plain<3, 0, 1, 1, true>, &DecodeWiiU_Plain<3, 0, 1, 1, false> },
	{ 3, 0, 1, 2, &DecodeWiiU_Plain<3, 0, 1, 2, true>, &DecodeWiiU_Plain<3, 0, 1, 2, false> },
	{ 3, 0, 1, 3, &DecodeWiiU_Plain<3, 0, 1, 3, true>, &DecodeWiiU_Plain<3, 0, 1, 3, false> },
	{ 3, 0, 2, 1, &DecodeWiiU_Plain<3, 0, 2, 1, true>, &DecodeWiiU_Plain<3, 0, 2, 1, false> },
	{ 3, 0, 2, 2, &DecodeWiiU_Plain<3, 0, 2, 2, true>, &DecodeWiiU_Plain<3, 0, 2, 2, false> },
	{ 3, 0, 2, 3, &DecodeWiiU_Plain<3, 0, 2, 3, true>, &DecodeWiiU_Plain<3, 0, 2, 3, false> },
	{ 3, 0, 3, 1, &DecodeWiiU_Plain<3, 0, 3, 1, true>, &DecodeWiiU_Plain<3, 0, 3, 1, false> },
	{ 3, 0, 3, 2, &DecodeWiiU_Plain<3, 0, 3, 2, true>, &DecodeWiiU_Plain<3, 0, 3, 2, false> },
	{ 3, 0, 3, 3, &DecodeWiiU_Plain<3, 0, 3, 3, true>, &DecodeWiiU_Plain<3, 0, 3, 3, false> },
	{ 3, 0, 4, 1, &DecodeWiiU_Plain<3, 0, 4, 1, true>, &DecodeWiiU_Plain<3, 0, 4, 1, false> },
	{ 3, 0, 4, 2, &DecodeWiiU_Plain<3, 0, 4, 2, true>, &DecodeWiiU_Plain<3, 0, 4, 2, false> },
	{ 3, 0, 4, 3, &DecodeWiiU_Plain<3, 0, 4, 3, true>, &DecodeWiiU_Plain<3, 0, 4, 3, false> },
	{ 3, 4, 0, 1, &DecodeWiiU_Plain<3, 4, 0, 1, true>, &DecodeWiiU_Plain<3, 4, 0, 1, false> },
	{ 3, 4, 0, 2, &DecodeWiiU_Plain<3, 4, 0, 2, true>, &DecodeWiiU_Plain<3, 4, 0, 2, false> },
	{ 3, 4, 0, 3, &DecodeWiiU_Plain<3, 4, 0, 3, true>, &DecodeWiiU_Plain<3, 4, 0, 3, false> },
	{ 3, 4, 1, 1, &DecodeWiiU_Plain<3, 4, 1, 1, true>, &DecodeWiiU_Plain<3, 4, 1, 1, false> },
	{ 3, 4, 1, 2, &DecodeWiiU_Plain<3, 4, 1, 2, true>, &DecodeWiiU_Plain<3, 4, 1, 2, false> },
	{ 3, 4, 1, 3, &DecodeWiiU_Plain<3, 4, 1, 3, true>, &DecodeWiiU_Plain<3, 4, 1, 3, false> },
	{ 3, 4, 2, 1, &DecodeWiiU_Plain<3, 4, 2, 1, true>, &DecodeWiiU_Plain<3, 4, 2, 1, false> },
	{ 3, 4, 2, 2, &DecodeWiiU_Plain<3, 4, 2, 2, true>, &DecodeWiiU_Plain<3, 4, 2, 2, false> },
	{ 3, 4, 2, 3, &DecodeWiiU_Plain<3, 4, 2, 3, true>, &DecodeWiiU_Plain<3, 4, 2, 3, false> },
	{ 3, 4, 3, 1, &DecodeWiiU_Plain<3, 4, 3, 1, true>, &DecodeWiiU_Plain<3, 4, 3, 1, false> },
	{ 3, 4, 3, 2, &DecodeWiiU_Plain<3, 4, 3, 2, true>, &DecodeWiiU_Plain<3, 4, 3, 2, false> },
	{ 3, 4, 3, 3, &DecodeWiiU_Plain<3, 4, 3, 3, true>, &DecodeWiiU_Plain<3, 4, 3, 3, false> },
	{ 3, 4, 4, 1, &DecodeWiiU_Plain<3, 4, 4, 1, true>, &DecodeWiiU_Plain<3, 4, 4, 1, false> },
	{ 3, 4, 4, 2, &DecodeWiiU_Plain<3, 4, 4, 2, true>, &DecodeWiiU_Plain<3, 4, 4, 2, false> },
	{ 3, 4, 4, 3, &DecodeWiiU_Plain<3, 4, 4, 3, true>, &DecodeWiiU_Plain<3, 4, 4, 3, false> },
	{ 3, 5, 0, 1, &DecodeWiiU_Plain<3, 5, 0, 1, true>, &DecodeWiiU_Plain<3, 5, 0, 1, false> },
	{ 3, 5, 0, 2, &DecodeWiiU_Plain<3, 5, 0, 2, true>, &DecodeWiiU_Plain<3, 5, 0, 2, false> },
	{ 3, 5, 0, 3, &DecodeWiiU_Plain<3, 5, 0, 3, true>, &DecodeWiiU_Plain<3, 5, 0, 3, false> },
	{ 3, 5, 1, 1, &DecodeWiiU_Plain<3, 5, 1, 1, true>, &DecodeWiiU_Plain<3, 5, 1, 1, false> },
	{ 3, 5, 1, 2, &DecodeWiiU_Plain<3, 5, 1, 2, true>, &DecodeWiiU_Plain<3, 5, 1, 2, false> },
	{ 3, 5, 1, 3, &DecodeWiiU_Plain<3, 5, 1, 3, true>, &DecodeWiiU_Plain<3, 5, 1, 3, false> },
	{ 3, 5, 2, 1, &DecodeWiiU_Plain<3, 5, 2, 1, true>, &DecodeWiiU_Plain<3, 5, 2, 1, false> },
	{ 3, 5, 2, 2, &DecodeWiiU_Plain<3, 5, 2, 2, true>, &DecodeWiiU_Plain<3, 5, 2, 2, false> },
	{ 3, 5, 2, 3, &DecodeWiiU_Plain<3, 5, 2, 3, true>, &DecodeWiiU_Plain<3, 5, 2, 3, false> },
	{ 3, 5, 3, 1, &DecodeWiiU_Plain<3, 5, 3, 1, true>, &DecodeWiiU_Plain<3, 5, 3, 1, false> },
	{ 3, 5, 3, 2, &DecodeWiiU_Plain<3, 5, 3, 2, true>, &DecodeWiiU_Plain<3, 5, 3, 2, false> },
	{ 3, 5, 3, 3, &DecodeWiiU_Plain<3, 5, 3, 3, true>, &DecodeWiiU_Plain<3, 5, 3, 3, false> },
	{ 3, 5, 4, 1, &DecodeWiiU_Plain<3, 5, 4, 1, true>, &DecodeWiiU_Plain<3, 5, 4, 1, false> },
	{ 3, 5, 4, 2, &DecodeWiiU_Plain<3, 5, 4, 2, true>, &DecodeWiiU_Plain<3, 5, 4, 2, false> },
	{ 3, 5, 4, 3, &DecodeWiiU_Plain<3, 5, 4, 3, true>, &DecodeWiiU_Plain<3, 5, 4, 3, false> },
	{ 3, 6, 0, 1, &DecodeWiiU_Plain<3, 6, 0, 1, true>, &DecodeWiiU_Plain<3, 6, 0, 1, false> },
	{ 3, 6, 0, 2, &DecodeWiiU_Plain<3, 6, 0, 2, true>, &DecodeWiiU_Plain<3, 6, 0, 2, false> },
	{ 3, 6, 0, 3, &DecodeWiiU_Plain<3, 6, 0, 3, true>, &DecodeWiiU_Plain<3, 6, 0, 3, false> },
	{ 3, 6, 1, 1, &DecodeWiiU_Plain<3, 6, 1, 1, true>, &DecodeWiiU_Plain<3, 6, 1, 1, false> },
	{ 3, 6, 1, 2, &DecodeWiiU_Plain<3, 6, 1, 2, true>, &DecodeWiiU_Plain<3, 6, 1, 2, false> },
	{ 3, 6, 1, 3, &DecodeWiiU_Plain<3, 6, 1, 3, true>, &DecodeWiiU_Plain<3, 6, 1, 3, false> },
	{ 3, 6, 2, 1, &DecodeWiiU_Plain<3, 6, 2, 1, true>, &DecodeWiiU_Plain<3, 6, 2, 1, false> },
	{ 3, 6, 2, 2, &DecodeWiiU_Plain<3, 6, 2, 2, true>, &DecodeWiiU_Plain<3, 6, 2, 2, false> },
	{ 3, 6, 2, 3, &DecodeWiiU_Plain<3, 6, 2, 3, true>, &DecodeWiiU_Plain<3, 6, 2, 3, false> },
	{ 3, 6, 3, 1, &DecodeWiiU_Plain<3, 6, 3, 1, true>, &DecodeWiiU_Plain<3, 6, 3, 1, false> },
	{ 3, 6, 3, 2, &DecodeWiiU_Plain<3, 6, 3, 2, true>, &DecodeWiiU_Plain<3, 6, 3, 2, false> },
	{ 3, 6, 3, 3, &DecodeWiiU_Plain<3, 6, 3, 3, true>, &DecodeWiiU_Plain<3, 6, 3, 3, false> },
	{ 3, 6, 4, 1, &DecodeWiiU_Plain<3, 6, 4, 1, true>, &DecodeWiiU_Plain<3, 6, 4, 1, false> },
	{ 3, 6, 4, 2, &DecodeWiiU_Plain<3, 6, 4, 2, true>, &DecodeWiiU_Plain<3, 6, 4, 2, false> },
	{ 3, 6, 4, 3, &DecodeWiiU_Plain<3, 6, 4, 3, true>, &DecodeWiiU_Plain<3, 6, 4, 3, false> },
	{ 3, 7, 0, 1, &DecodeWiiU_Plain<3, 7, 0, 1, true>, &DecodeWiiU_Plain<3, 7, 0, 1, false> },
	{ 3, 7, 0, 2, &DecodeWiiU_Plain<3, 7, 0, 2, true>, &DecodeWiiU_Plain<3, 7, 0, 2, false> },
	{ 3, 7, 0, 3, &DecodeWiiU_Plain<3, 7, 0, 3, true>, &DecodeWiiU_Plain<3, 7, 0, 3, false> },
	{ 3, 7, 1, 1, &DecodeWiiU_Plain<3, 7, 1, 1, true>, &DecodeWiiU_Plain<3, 7, 1, 1, false> },
	{ 3, 7, 1, 2, &DecodeWiiU_Plain<3, 7, 1, 2, true>, &DecodeWiiU_Plain<3, 7, 1, 2, false> },
	{ 3, 7, 1, 3, &DecodeWiiU_Plain<3, 7, 1, 3, true>, &DecodeWiiU_Plain<3, 7, 1, 3, false> },
	{ 3, 7, 2, 1, &DecodeWiiU_Plain<3, 7, 2, 1, true>, &DecodeWiiU_Plain<3, 7, 2, 1, false> },
	{ 3, 7, 2, 2, &DecodeWiiU_Plain<3, 7, 2, 2, true>, &DecodeWiiU_Plain<3, 7, 2, 2, false> },
	{ 3, 7, 2, 3, &DecodeWiiU_Plain<3, 7, 2, 3, true>, &DecodeWiiU_Plain<3, 7, 2, 3, false> },
	{ 3, 7, 3, 1, &DecodeWiiU_Plain<3, 7, 3, 1, true>, &DecodeWiiU_Plain<3, 7, 3, 1, false> },
	{ 3, 7, 3, 2, &DecodeWiiU_Plain<3, 7, 3, 2, true>, &DecodeWiiU_Plain<3, 7, 3, 2, false> },
	{ 3, 7, 3, 3, &DecodeWiiU_Plain<3, 7, 3, 3, true>, &DecodeWiiU_Plain<3, 7, 3, 3, false> },
	{ 3, 7, 4, 1, &DecodeWiiU_Plain<3, 7, 4, 1, true>, &DecodeWiiU_Plain<3, 7, 4, 1, false> },
	{ 3, 7, 4, 2, &DecodeWiiU_Plain<3, 7, 4, 2, true>, &DecodeWiiU_Plain<3, 7, 4, 2, false> },
	{ 3, 7, 4, 3, &DecodeWiiU_Plain<3, 7, 4, 3, true>, &DecodeWiiU_Plain<3, 7, 4, 3, false> },
};

WiiUVtxDecFunc WiiUPlainDecoderFor(int tc, int col, int nrm, int pos, bool prescale) {
	for (const auto &e : g_wiiuPlain) {
		if (e.tc == tc && e.col == col && e.nrm == nrm && e.pos == pos)
			return e.funcs[prescale ? 0 : 1];
	}
	return nullptr;
}

#endif
