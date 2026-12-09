#pragma once

// Wii U only: exclusive time spent in the main parts of GE processing, logged with the per-flip perf line.

#include "ppsspp_config.h"

#if PPSSPP_PLATFORM(WIIU)

#include <cstdint>
#include <coreinit/time.h>
#include <coreinit/systeminfo.h>

enum WiiUPerfStage {
	WPS_OUTSIDE,
	WPS_GE,       // display list interpretation, not counted below
	WPS_PRIM,     // Execute_Prim setup
	WPS_FBO,      // SetRenderFrameBuffer
	WPS_BBOX,     // CPU bounding box tests
	WPS_SUBMIT,   // SubmitPrim
	WPS_FLUSH,    // Flush, not counted below
	WPS_DECODE,   // vertex decoding (and CPU clip/cull)
	WPS_INDS,     // index generation
	WPS_TEX,      // ApplyTexture
	WPS_STATE,    // ApplyDrawState(Late)
	WPS_SHADER,   // GetShaders + UpdateUniforms
	WPS_SOFT,     // software transform
	WPS_DRAW,     // GX2 submission
	WPS_SPLINE,   // bezier/spline tessellation
	WPS_COPY,     // copying vertices/indices into GPU memory (inside draw)
	WPS_UNIF,     // uniform upload and binding (inside draw)
	WPS_COUNT,
};

extern int64_t g_wiiuPerf[WPS_COUNT];
extern int g_wiiuPerfCount[WPS_COUNT];
extern int g_wiiuPerfCur;
extern int64_t g_wiiuPerfMark;
extern int g_wiiuPerfVerts;
// Vertices decoded, bounding-box tested and software transformed.
extern int g_wiiuPerfDecVerts, g_wiiuPerfBboxVerts, g_wiiuPerfSoftVerts;
#define WIIU_PERF_ADD(var, n) (var += (n))

struct WiiUPerfScope {
	int prev;
	explicit WiiUPerfScope(int s) {
		const int64_t now = OSGetSystemTime();
		g_wiiuPerf[g_wiiuPerfCur] += now - g_wiiuPerfMark;
		g_wiiuPerfMark = now;
		prev = g_wiiuPerfCur;
		g_wiiuPerfCur = s;
		g_wiiuPerfCount[s]++;
	}
	~WiiUPerfScope() {
		const int64_t now = OSGetSystemTime();
		g_wiiuPerf[g_wiiuPerfCur] += now - g_wiiuPerfMark;
		g_wiiuPerfMark = now;
		g_wiiuPerfCur = prev;
	}
};

#define WIIU_PERF_CAT2(a, b) a##b
#define WIIU_PERF_CAT(a, b) WIIU_PERF_CAT2(a, b)
#define WIIU_PERF(s) WiiUPerfScope WIIU_PERF_CAT(wiiuPerfScope_, __LINE__)(s)

// Logs the stages as ms per flip and resets them.
void WiiUPerfLog(int flips);

#else

#define WIIU_PERF(s)
#define WIIU_PERF_ADD(var, n)

#endif
