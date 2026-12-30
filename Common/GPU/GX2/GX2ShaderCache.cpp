// Shader cache on the SD card for the Wii U's GX2 backend.
//
// CafeGLSL takes tenths of a second per shader on the console, and PPSSPP makes a new shader for each new
// combination of GE state, so the first time an effect shows up the game stutters, every session. Every shader
// compiled is kept in PSP/SYSTEM/CACHE/GX2SHADERS/ in a file named after a hash of its source, the compiler's
// version and the format below; the next time the same source comes up, the file is read instead.
//
// The file format and (de)serialization come from gx2gl's shader cache (MIT license,
// Copyright (c) 2026 Josiah Walker, cache by vbarros22): https://github.com/vbarros22/gx2gl

#include "ppsspp_config.h"

#if PPSSPP_API(GX2)

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>
#include <sys/stat.h>

#include <coreinit/cache.h>
#include <coreinit/time.h>
#include <gx2/shaders.h>
#include <cafeglsl/CafeGLSLCompiler.h>

#include "Common/GPU/GX2/GX2Native.h"
#include "Common/Log.h"

namespace {

// Bump when the file layout, or what's done to a compiled shader before it's stored, changes.
constexpr uint32_t kFormatVersion = 1;
constexpr uint32_t kMagic = 0x47585343;  // 'GXSC'
enum : uint32_t { KIND_VERTEX = 1, KIND_PIXEL = 2, KIND_PAIR = 4 };

std::mutex g_lock;
std::string g_dir = "fs:/vol/external01/ppsspp/PSP/SYSTEM/CACHE/GX2SHADERS";
bool g_dirMade = false;
std::string g_compilerVersion;
bool g_versionKnown = false;
uint32_t g_hits = 0, g_misses = 0, g_stores = 0, g_failures = 0;
uint64_t g_readUs = 0, g_compileUs = 0;

struct Timer {
	OSTime start = OSGetSystemTime();
	void Add(uint64_t *total) const { *total += OSTicksToMicroseconds(OSGetSystemTime() - start); }
};
std::unordered_set<const void *> g_owned;

struct Key {
	uint64_t hash;
	uint32_t check;
};

void Fnv(uint64_t *h, uint32_t *c, const void *data, size_t size) {
	const uint8_t *p = (const uint8_t *)data;
	for (size_t i = 0; i < size; ++i) {
		*h = (*h ^ p[i]) * 1099511628211ull;
		*c = (*c * 33u) ^ p[i];
	}
}

const char *CompilerVersion() {
	if (!g_versionKnown) {
		g_versionKnown = true;
		const char *v = GetGLSLCompilerVersion();
		g_compilerVersion = v ? v : "unknown";
	}
	return g_compilerVersion.c_str();
}

Key MakeKey(uint32_t kind, uint32_t flags, const char *source0, const char *source1) {
	uint64_t h = 1469598103934665603ull;
	uint32_t c = 5381u;
	uint32_t header[3] = { kFormatVersion, kind, flags };
	Fnv(&h, &c, header, sizeof(header));
	const char *parts[3] = { CompilerVersion(), source0, source1 };
	uint32_t total = 0;
	for (const char *part : parts) {
		uint32_t length = part ? (uint32_t)strlen(part) : 0xFFFFFFFFu;
		Fnv(&h, &c, &length, sizeof(length));
		if (part) {
			Fnv(&h, &c, part, length);
			total += length;
		}
	}
	return Key{ h, c ^ total };
}

std::string EntryPath(const Key &key) {
	char name[40];
	snprintf(name, sizeof(name), "/%016llx%08lx.gxs", (unsigned long long)key.hash, (unsigned long)key.check);
	return g_dir + name;
}

void MakeDirectories(const std::string &path) {
	static const char kRoot[] = "fs:/vol/external01/";
	std::string partial = path;
	size_t start = partial.compare(0, sizeof(kRoot) - 1, kRoot) == 0 ? sizeof(kRoot) - 1 : 1;
	for (size_t i = start; i < partial.size(); ++i) {
		if (partial[i] != '/')
			continue;
		partial[i] = '\0';
		mkdir(partial.c_str(), 0777);
		partial[i] = '/';
	}
	mkdir(partial.c_str(), 0777);
}

struct Writer {
	std::vector<uint8_t> data;
	void u32(uint32_t v) { bytes(&v, sizeof(v)); }
	void bytes(const void *p, size_t n) {
		const uint8_t *b = (const uint8_t *)p;
		data.insert(data.end(), b, b + n);
	}
	void str(const char *s) {
		uint32_t n = s ? (uint32_t)strlen(s) : 0;
		u32(n);
		bytes(s ? s : "", n);
	}
};

struct Reader {
	const uint8_t *p = nullptr, *end = nullptr;
	bool ok = true;
	bool take(void *out, size_t n) {
		if (!ok || (size_t)(end - p) < n)
			return ok = false;
		memcpy(out, p, n);
		p += n;
		return true;
	}
	uint32_t u32() {
		uint32_t v = 0;
		take(&v, sizeof(v));
		return v;
	}
	char *str() {
		uint32_t n = u32();
		if (!ok || (size_t)(end - p) < n) {
			ok = false;
			return nullptr;
		}
		char *s = (char *)malloc(n + 1);
		if (!s) {
			ok = false;
			return nullptr;
		}
		memcpy(s, p, n);
		s[n] = '\0';
		p += n;
		return s;
	}
	void *program(uint32_t *sizeOut) {
		uint32_t n = u32();
		*sizeOut = n;
		if (!ok || n == 0 || (size_t)(end - p) < n) {
			ok = false;
			return nullptr;
		}
		void *program = memalign(GX2_SHADER_PROGRAM_ALIGNMENT, n);
		if (!program) {
			ok = false;
			return nullptr;
		}
		memcpy(program, p, n);
		p += n;
		DCFlushRange(program, n);
		return program;
	}
	template <typename T> T *array(uint32_t count) {
		if (!ok || count == 0)
			return nullptr;
		if (count > 4096) {
			ok = false;
			return nullptr;
		}
		T *a = (T *)calloc(count, sizeof(T));
		if (!a)
			ok = false;
		return a;
	}
};

template <typename S> void WriteCommon(Writer &w, const S *s) {
	w.u32((uint32_t)s->mode);
	w.u32(s->uniformBlockCount);
	for (uint32_t i = 0; i < s->uniformBlockCount; ++i) {
		w.str(s->uniformBlocks[i].name);
		w.u32(s->uniformBlocks[i].offset);
		w.u32(s->uniformBlocks[i].size);
	}
	w.u32(s->uniformVarCount);
	for (uint32_t i = 0; i < s->uniformVarCount; ++i) {
		w.str(s->uniformVars[i].name);
		w.u32((uint32_t)s->uniformVars[i].type);
		w.u32(s->uniformVars[i].count);
		w.u32(s->uniformVars[i].offset);
		w.u32((uint32_t)s->uniformVars[i].block);
	}
	w.u32(s->initialValueCount);
	if (s->initialValueCount)
		w.bytes(s->initialValues, s->initialValueCount * sizeof(GX2UniformInitialValue));
	w.u32(s->loopVarCount);
	if (s->loopVarCount)
		w.bytes(s->loopVars, s->loopVarCount * sizeof(GX2LoopVar));
	w.u32(s->samplerVarCount);
	for (uint32_t i = 0; i < s->samplerVarCount; ++i) {
		w.str(s->samplerVars[i].name);
		w.u32((uint32_t)s->samplerVars[i].type);
		w.u32(s->samplerVars[i].location);
	}
	w.u32(s->size);
	w.bytes(s->program, s->size);
}

template <typename S> void ReadCommon(Reader &r, S *s) {
	s->mode = (GX2ShaderMode)r.u32();
	s->uniformBlockCount = r.u32();
	s->uniformBlocks = r.array<GX2UniformBlock>(s->uniformBlockCount);
	for (uint32_t i = 0; r.ok && i < s->uniformBlockCount; ++i) {
		s->uniformBlocks[i].name = r.str();
		s->uniformBlocks[i].offset = r.u32();
		s->uniformBlocks[i].size = r.u32();
	}
	s->uniformVarCount = r.ok ? r.u32() : 0;
	s->uniformVars = r.array<GX2UniformVar>(s->uniformVarCount);
	for (uint32_t i = 0; r.ok && i < s->uniformVarCount; ++i) {
		s->uniformVars[i].name = r.str();
		s->uniformVars[i].type = (GX2ShaderVarType)r.u32();
		s->uniformVars[i].count = r.u32();
		s->uniformVars[i].offset = r.u32();
		s->uniformVars[i].block = (int32_t)r.u32();
	}
	s->initialValueCount = r.ok ? r.u32() : 0;
	s->initialValues = r.array<GX2UniformInitialValue>(s->initialValueCount);
	if (s->initialValues)
		r.take(s->initialValues, s->initialValueCount * sizeof(GX2UniformInitialValue));
	s->loopVarCount = r.ok ? r.u32() : 0;
	s->loopVars = r.array<GX2LoopVar>(s->loopVarCount);
	if (s->loopVars)
		r.take(s->loopVars, s->loopVarCount * sizeof(GX2LoopVar));
	s->samplerVarCount = r.ok ? r.u32() : 0;
	s->samplerVars = r.array<GX2SamplerVar>(s->samplerVarCount);
	for (uint32_t i = 0; r.ok && i < s->samplerVarCount; ++i) {
		s->samplerVars[i].name = r.str();
		s->samplerVars[i].type = (GX2SamplerVarType)r.u32();
		s->samplerVars[i].location = r.u32();
	}
	if (r.ok)
		s->program = r.program(&s->size);
}

template <typename S> void FreeCommon(S *s) {
	for (uint32_t i = 0; s->uniformBlocks && i < s->uniformBlockCount; ++i)
		free((void *)s->uniformBlocks[i].name);
	free(s->uniformBlocks);
	for (uint32_t i = 0; s->uniformVars && i < s->uniformVarCount; ++i)
		free((void *)s->uniformVars[i].name);
	free(s->uniformVars);
	for (uint32_t i = 0; s->samplerVars && i < s->samplerVarCount; ++i)
		free((void *)s->samplerVars[i].name);
	free(s->samplerVars);
	free(s->initialValues);
	free(s->loopVars);
	free(s->program);
}

void WriteVertex(Writer &w, const GX2VertexShader *s) {
	w.bytes(&s->regs, sizeof(s->regs));
	WriteCommon(w, s);
	w.u32(s->attribVarCount);
	for (uint32_t i = 0; i < s->attribVarCount; ++i) {
		w.str(s->attribVars[i].name);
		w.u32((uint32_t)s->attribVars[i].type);
		w.u32(s->attribVars[i].count);
		w.u32(s->attribVars[i].location);
	}
	w.u32(s->ringItemsize);
	w.u32((uint32_t)s->hasStreamOut);
	w.bytes(s->streamOutStride, sizeof(s->streamOutStride));
}

void FreeOwnedVertex(GX2VertexShader *s) {
	if (!s)
		return;
	FreeCommon(s);
	for (uint32_t i = 0; s->attribVars && i < s->attribVarCount; ++i)
		free((void *)s->attribVars[i].name);
	free(s->attribVars);
	free(s);
}

GX2VertexShader *ReadVertex(Reader &r) {
	GX2VertexShader *s = (GX2VertexShader *)calloc(1, sizeof(*s));
	if (!s)
		return nullptr;
	r.take(&s->regs, sizeof(s->regs));
	ReadCommon(r, s);
	s->attribVarCount = r.ok ? r.u32() : 0;
	s->attribVars = r.array<GX2AttribVar>(s->attribVarCount);
	for (uint32_t i = 0; r.ok && i < s->attribVarCount; ++i) {
		s->attribVars[i].name = r.str();
		s->attribVars[i].type = (GX2ShaderVarType)r.u32();
		s->attribVars[i].count = r.u32();
		s->attribVars[i].location = r.u32();
	}
	s->ringItemsize = r.u32();
	s->hasStreamOut = (BOOL)r.u32();
	r.take(s->streamOutStride, sizeof(s->streamOutStride));
	if (!r.ok) {
		FreeOwnedVertex(s);
		return nullptr;
	}
	return s;
}

void WritePixel(Writer &w, const GX2PixelShader *s) {
	w.bytes(&s->regs, sizeof(s->regs));
	WriteCommon(w, s);
}

void FreeOwnedPixel(GX2PixelShader *s) {
	if (!s)
		return;
	FreeCommon(s);
	free(s);
}

GX2PixelShader *ReadPixel(Reader &r) {
	GX2PixelShader *s = (GX2PixelShader *)calloc(1, sizeof(*s));
	if (!s)
		return nullptr;
	r.take(&s->regs, sizeof(s->regs));
	ReadCommon(r, s);
	if (!r.ok) {
		FreeOwnedPixel(s);
		return nullptr;
	}
	return s;
}

void BeginEntry(Writer &w, uint32_t kind, const Key &key) {
	w.u32(kMagic);
	w.u32(kFormatVersion);
	w.u32(kind);
	w.bytes(&key.hash, sizeof(key.hash));
	w.u32(key.check);
}

void Save(const Key &key, const Writer &w) {
	if (g_dir.empty())
		return;
	if (!g_dirMade) {
		MakeDirectories(g_dir);
		g_dirMade = true;
	}
	const std::string path = EntryPath(key);
	const std::string temporary = path + ".tmp";
	FILE *f = fopen(temporary.c_str(), "wb");
	if (!f) {
		g_failures++;
		return;
	}
	bool ok = fwrite(w.data.data(), 1, w.data.size(), f) == w.data.size();
	ok = (fclose(f) == 0) && ok;
	if (ok) {
		remove(path.c_str());
		ok = rename(temporary.c_str(), path.c_str()) == 0;
	}
	if (!ok) {
		remove(temporary.c_str());
		g_failures++;
		return;
	}
	g_stores++;
}

bool Load(const Key &key, uint32_t kind, std::vector<uint8_t> &data, Reader &r) {
	if (g_dir.empty())
		return false;
	const std::string path = EntryPath(key);
	FILE *f = fopen(path.c_str(), "rb");
	if (!f)
		return false;
	fseek(f, 0, SEEK_END);
	long size = ftell(f);
	fseek(f, 0, SEEK_SET);
	if (size <= 0 || size > 4 * 1024 * 1024) {
		fclose(f);
		return false;
	}
	data.resize((size_t)size);
	bool ok = fread(data.data(), 1, data.size(), f) == data.size();
	fclose(f);
	r.p = data.data();
	r.end = data.data() + data.size();
	uint64_t hash = 0;
	ok = ok && r.u32() == kMagic && r.u32() == kFormatVersion && r.u32() == kind &&
		r.take(&hash, sizeof(hash)) && hash == key.hash && r.u32() == key.check && r.ok;
	if (!ok) {
		remove(path.c_str());
		return false;
	}
	return true;
}

void Report() {
	const uint32_t lookups = g_hits + g_misses;
	if (lookups == 1 || lookups % 64 == 0)
		INFO_LOG(Log::G3D, "GX2 shader cache: %u read (%llu ms), %u compiled (%llu ms), %u stored, %u write failures", g_hits, (unsigned long long)(g_readUs / 1000), g_misses, (unsigned long long)(g_compileUs / 1000), g_stores, g_failures);
}

// Test builds: compile on every hit too and log what differs from the file.
constexpr bool kVerifyHits = false;

template <typename S> void CompareCommon(const char *what, const S *a, const S *b) {
	if (memcmp(&a->regs, &b->regs, sizeof(a->regs)) != 0) {
		const uint32_t *ra = (const uint32_t *)&a->regs, *rb = (const uint32_t *)&b->regs;
		for (size_t i = 0; i < sizeof(a->regs) / 4; i++)
			if (ra[i] != rb[i])
				WARN_LOG(Log::G3D, "GX2 shader cache verify %s: reg %d cached %08x compiled %08x", what, (int)i, ra[i], rb[i]);
	}
	if (a->mode != b->mode)
		WARN_LOG(Log::G3D, "GX2 shader cache verify %s: mode %d vs %d", what, (int)a->mode, (int)b->mode);
	if (a->size != b->size || memcmp(a->program, b->program, a->size) != 0)
		WARN_LOG(Log::G3D, "GX2 shader cache verify %s: program differs (%u vs %u bytes)", what, a->size, b->size);
	if (a->uniformBlockCount != b->uniformBlockCount || a->uniformVarCount != b->uniformVarCount || a->samplerVarCount != b->samplerVarCount || a->initialValueCount != b->initialValueCount || a->loopVarCount != b->loopVarCount)
		WARN_LOG(Log::G3D, "GX2 shader cache verify %s: counts differ", what);
	for (uint32_t i = 0; i < a->samplerVarCount && i < b->samplerVarCount; i++)
		if (a->samplerVars[i].location != b->samplerVars[i].location || a->samplerVars[i].type != b->samplerVars[i].type || strcmp(a->samplerVars[i].name, b->samplerVars[i].name))
			WARN_LOG(Log::G3D, "GX2 shader cache verify %s: sampler %d differs", what, (int)i);
	for (uint32_t i = 0; i < a->uniformBlockCount && i < b->uniformBlockCount; i++)
		if (a->uniformBlocks[i].offset != b->uniformBlocks[i].offset || a->uniformBlocks[i].size != b->uniformBlocks[i].size)
			WARN_LOG(Log::G3D, "GX2 shader cache verify %s: block %d differs", what, (int)i);
	if (memcmp(&a->gx2rBuffer, &b->gx2rBuffer, sizeof(a->gx2rBuffer)) != 0)
		WARN_LOG(Log::G3D, "GX2 shader cache verify %s: gx2rBuffer differs (compiled flags %08x)", what, (unsigned)b->gx2rBuffer.flags);
}

void VerifyVertex(const char *source, const GX2VertexShader *cached) {
	GX2VertexShader *vs = nullptr;
	char log[256];
	if (CompileVertexShader(source, GLSL_COMPILE_BLOCK, &vs, log, sizeof(log), GLSL_COMPILER_FLAG_NONE) == GLSL_SHADER_MODE_ERROR || !vs)
		return;
	CompareCommon("vs", cached, vs);
	for (uint32_t i = 0; i < cached->attribVarCount && i < vs->attribVarCount; i++)
		if (cached->attribVars[i].location != vs->attribVars[i].location)
			WARN_LOG(Log::G3D, "GX2 shader cache verify vs: attrib %d differs", (int)i);
	FreeVertexShader(vs);
}

void VerifyPixel(const char *source, const GX2PixelShader *cached) {
	GX2PixelShader *ps = nullptr;
	char log[256];
	if (CompilePixelShader(source, GLSL_COMPILE_BLOCK, &ps, log, sizeof(log), GLSL_COMPILER_FLAG_NONE) == GLSL_SHADER_MODE_ERROR || !ps)
		return;
	CompareCommon("ps", cached, ps);
	FreePixelShader(ps);
}

void VerifyPair(const char *vsSource, const char *psSource, GX2ShaderMode mode, const GX2VertexShader *cvs, const GX2PixelShader *cps) {
	GX2VertexShader *vs = nullptr;
	GX2PixelShader *ps = nullptr;
	char log[256];
	GX2ShaderMode m = CompileShaderPair(vsSource, psSource, GLSL_COMPILE_BLOCK, &vs, &ps, log, sizeof(log), GLSL_COMPILER_FLAG_NONE);
	if (m == GLSL_SHADER_MODE_ERROR || !vs || !ps)
		return;
	if (m != mode)
		WARN_LOG(Log::G3D, "GX2 shader cache verify pair: mode %d vs %d", (int)mode, (int)m);
	CompareCommon("pair vs", cvs, vs);
	CompareCommon("pair ps", cps, ps);
	FreeShaders(vs, ps);
}

}  // namespace

void GX2SetShaderCacheDirectory(const char *dir) {
	std::lock_guard<std::mutex> guard(g_lock);
	g_dir = dir ? dir : "";
	while (g_dir.size() > 1 && g_dir.back() == '/')
		g_dir.pop_back();
	g_dirMade = false;
}

GX2ShaderMode GX2CompileVertexShaderCached(const char *source, GX2VertexShader **out, char *log, int logSize) {
	std::lock_guard<std::mutex> guard(g_lock);
	Timer timer;
	const Key key = MakeKey(KIND_VERTEX, GLSL_COMPILE_BLOCK, source, nullptr);
	std::vector<uint8_t> data;
	Reader r;
	if (Load(key, KIND_VERTEX, data, r)) {
		if (GX2VertexShader *s = ReadVertex(r)) {
			if (kVerifyHits)
				VerifyVertex(source, s);
			g_owned.insert(s);
			g_hits++;
			timer.Add(&g_readUs);
			Report();
			*out = s;
			return s->mode;
		}
	}
	g_misses++;
	Timer compileTimer;
	GX2ShaderMode mode = CompileVertexShader(source, GLSL_COMPILE_BLOCK, out, log, logSize, GLSL_COMPILER_FLAG_NONE);
	compileTimer.Add(&g_compileUs);
	if (mode != GLSL_SHADER_MODE_ERROR && *out && (*out)->program) {
		Writer w;
		BeginEntry(w, KIND_VERTEX, key);
		WriteVertex(w, *out);
		Save(key, w);
	}
	Report();
	return mode;
}

GX2ShaderMode GX2CompilePixelShaderCached(const char *source, GX2PixelShader **out, char *log, int logSize) {
	std::lock_guard<std::mutex> guard(g_lock);
	Timer timer;
	const Key key = MakeKey(KIND_PIXEL, GLSL_COMPILE_BLOCK, source, nullptr);
	std::vector<uint8_t> data;
	Reader r;
	if (Load(key, KIND_PIXEL, data, r)) {
		if (GX2PixelShader *s = ReadPixel(r)) {
			if (kVerifyHits)
				VerifyPixel(source, s);
			g_owned.insert(s);
			g_hits++;
			timer.Add(&g_readUs);
			Report();
			*out = s;
			return s->mode;
		}
	}
	g_misses++;
	Timer compileTimer;
	GX2ShaderMode mode = CompilePixelShader(source, GLSL_COMPILE_BLOCK, out, log, logSize, GLSL_COMPILER_FLAG_NONE);
	compileTimer.Add(&g_compileUs);
	if (mode != GLSL_SHADER_MODE_ERROR && *out && (*out)->program) {
		Writer w;
		BeginEntry(w, KIND_PIXEL, key);
		WritePixel(w, *out);
		Save(key, w);
	}
	Report();
	return mode;
}

GX2ShaderMode GX2CompileShaderPairCached(const char *vsSource, const char *psSource, GX2VertexShader **vsOut, GX2PixelShader **psOut, char *log, int logSize) {
	std::lock_guard<std::mutex> guard(g_lock);
	Timer timer;
	const Key key = MakeKey(KIND_PAIR, GLSL_COMPILE_BLOCK, vsSource, psSource);
	std::vector<uint8_t> data;
	Reader r;
	if (Load(key, KIND_PAIR, data, r)) {
		const GX2ShaderMode mode = (GX2ShaderMode)r.u32();
		GX2VertexShader *vs = r.ok ? ReadVertex(r) : nullptr;
		GX2PixelShader *ps = vs ? ReadPixel(r) : nullptr;
		if (ps) {
			if (kVerifyHits)
				VerifyPair(vsSource, psSource, mode, vs, ps);
			g_owned.insert(vs);
			g_owned.insert(ps);
			g_hits++;
			timer.Add(&g_readUs);
			Report();
			*vsOut = vs;
			*psOut = ps;
			return mode;
		}
		FreeOwnedVertex(vs);
	}
	g_misses++;
	Timer compileTimer;
	GX2ShaderMode mode = CompileShaderPair(vsSource, psSource, GLSL_COMPILE_BLOCK, vsOut, psOut, log, logSize, GLSL_COMPILER_FLAG_NONE);
	compileTimer.Add(&g_compileUs);
	if (mode != GLSL_SHADER_MODE_ERROR && *vsOut && *psOut && (*vsOut)->program && (*psOut)->program) {
		Writer w;
		BeginEntry(w, KIND_PAIR, key);
		w.u32((uint32_t)mode);
		WriteVertex(w, *vsOut);
		WritePixel(w, *psOut);
		Save(key, w);
	}
	Report();
	return mode;
}

void GX2FreeVertexShaderCached(GX2VertexShader *s) {
	if (!s)
		return;
	{
		std::lock_guard<std::mutex> guard(g_lock);
		if (g_owned.erase(s)) {
			FreeOwnedVertex(s);
			return;
		}
	}
	FreeVertexShader(s);
}

void GX2FreePixelShaderCached(GX2PixelShader *s) {
	if (!s)
		return;
	{
		std::lock_guard<std::mutex> guard(g_lock);
		if (g_owned.erase(s)) {
			FreeOwnedPixel(s);
			return;
		}
	}
	FreePixelShader(s);
}

#endif  // PPSSPP_API(GX2)
