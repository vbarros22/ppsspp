#pragma once
// Ha' gerador nativo para PowerPC de 32 bits big-endian (Wii U e, para testes, Linux/QEMU).
#if defined(__PPC__) && !defined(__powerpc64__) && defined(__BIG_ENDIAN__)
#define CAFEJIT_NATIVE 1
#else
#define CAFEJIT_NATIVE 0
#endif
