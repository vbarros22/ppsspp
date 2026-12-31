#pragma once

// These are useful on JIT-less platforms - they don't beat the jitted vertex decoders by much, but they
// will beat the function-call-stitched ones by a lot.

void VtxDec_Tu16_C8888_Pfloat(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
void VtxDec_Tu8_C5551_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);

// For the UV generation modes that don't prescale.
void VtxDec_Tu16_C8888_Pfloat_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
void VtxDec_Tu8_C5551_Ps16_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);

// Each with a version for the UV generation modes that don't prescale.
void VtxDec_Tu8_C565_Ns16_Pfloat(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
void VtxDec_Tu8_C565_Ns16_Pfloat_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
void VtxDec_Tfloat_C8888_Ns8_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
void VtxDec_Tfloat_C8888_Ns8_Ps16_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
void VtxDec_Tu16_C4444_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
void VtxDec_Tu16_C4444_Ps16_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
// Skins in the decoder, so not for callerSkins.
void VtxDec_W1float_Tu8_C4444_Ns8_Pfloat(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
void VtxDec_W1float_Tu8_C4444_Ns8_Pfloat_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);

#if PPSSPP_PLATFORM(WIIU) || defined(WIIU_VTXDEC_TEST)
// Scalar versions for the Wii U. The decoded layout is u, v (float), color (RGBA bytes), x, y, z (float).
void VtxDecWiiU_Tu8_C5551_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
void VtxDecWiiU_Tu8_C5551_Ps16_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
void VtxDecWiiU_Tu16_C4444_Ps16(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
void VtxDecWiiU_Tu16_C4444_Ps16_NoPrescale(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);

// Skinned formats with float UV. wt: 2 = u16 weights, 3 = float. col: 0 none, 4 = 565, 7 = 8888. nrm, pos: 2 = s16, 3 = float.
struct WiiUSkinLayout {
	int weightoff, tcoff, coloff, nrmoff, posoff, size;
	int decC0off, decNrmoff, decPosoff, decStride;
};
typedef void (*WiiUVtxDecFunc)(const u8 *srcp, u8 *dstp, int count, const UVScale *uvScaleOffset);
WiiUSkinLayout WiiUSkinLayoutFor(int wt, int nw, int tc, int col, int nrm, int pos);
WiiUVtxDecFunc WiiUSkinDecoderFor(int wt, int nw, int tc, int col, int nrm, int pos, bool prescale);

// Unskinned, not through mode, no morph, with UV: any tc (1-3), col (0, 4-7), nrm (0-3, or 4 for s8 normals expanded to
// float) and pos (1-3). The same results as the steps.
struct WiiUPlainLayout {
	int tcoff, coloff, nrmoff, posoff, size;
	int decC0off, decNrmoff, decNrmFmt, decPosoff, decStride;
};
WiiUPlainLayout WiiUPlainLayoutFor(int tc, int col, int nrm, int pos);
WiiUVtxDecFunc WiiUPlainDecoderFor(int tc, int col, int nrm, int pos, bool prescale);
#endif
