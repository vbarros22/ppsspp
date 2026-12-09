#pragma once

// Wii U: writing to memory that isn't in the cache first reads the whole 32-byte line from RAM (write-allocate),
// which made copying freshly decoded vertices into GPU memory crawl at about 120 MB/s. dcbz claims a line in the
// cache without reading it, so streams of new data are written at cache speed instead.

#include "ppsspp_config.h"
#include <cstddef>
#include <cstdint>
#include <cstring>

#if PPSSPP_PLATFORM(WIIU)

static constexpr uintptr_t kWiiUCacheLine = 32;

// Zeroes, without reading them from RAM, the cache lines entirely inside [p, p + size). Lines only partly inside
// are left alone, as they can hold other data.
inline void WiiUClaimLinesInside(void *p, size_t size) {
	uintptr_t start = ((uintptr_t)p + kWiiUCacheLine - 1) & ~(kWiiUCacheLine - 1);
	const uintptr_t end = ((uintptr_t)p + size) & ~(kWiiUCacheLine - 1);
	for (; start < end; start += kWiiUCacheLine)
		__asm__ volatile("dcbz 0,%0" : : "r"(start) : "memory");
}

// Copies size bytes to dst, which must start a cache line, when everything up to the end of the last line it
// touches belongs to dst (so a padded allocation): those lines are claimed, not read from RAM.
inline void WiiUCopyToFreshLines(void *dst, const void *src, size_t size) {
	uint8_t *d = (uint8_t *)dst;
	const uint8_t *s = (const uint8_t *)src;
	size_t lines = size / kWiiUCacheLine;
	if (((uintptr_t)s & 3) == 0) {
		const uint32_t *s32 = (const uint32_t *)s;
		for (size_t i = 0; i < lines; i++) {
			__asm__ volatile("dcbz 0,%0" : : "r"(d) : "memory");
			uint32_t *d32 = (uint32_t *)d;
			const uint32_t a = s32[0], b = s32[1], c = s32[2], e = s32[3];
			const uint32_t f = s32[4], g = s32[5], h = s32[6], k = s32[7];
			d32[0] = a; d32[1] = b; d32[2] = c; d32[3] = e;
			d32[4] = f; d32[5] = g; d32[6] = h; d32[7] = k;
			d += kWiiUCacheLine;
			s32 += 8;
		}
		s = (const uint8_t *)s32;
	} else {
		for (size_t i = 0; i < lines; i++) {
			__asm__ volatile("dcbz 0,%0" : : "r"(d) : "memory");
			memcpy(d, s, kWiiUCacheLine);
			d += kWiiUCacheLine;
			s += kWiiUCacheLine;
		}
	}
	const size_t rest = size - lines * kWiiUCacheLine;
	if (rest) {
		__asm__ volatile("dcbz 0,%0" : : "r"(d) : "memory");
		memcpy(d, s, rest);
	}
}

#endif
