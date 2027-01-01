# 32-bit big-endian PowerPC Linux, for testing the Wii U JIT (Core/MIPS/PPC) under qemu-ppc.
# Debian/Ubuntu: apt install g++-powerpc-linux-gnu qemu-user, and a stub libGL.so
# and GL headers in the sysroot (see cmake/scripts/setup-cross.sh).
# cmake -B build-ppc -G Ninja -DCMAKE_TOOLCHAIN_FILE=cmake/Toolchains/powerpc-linux-gnu.cmake \
#   -DHEADLESS_CROSS=ON -DUNITTEST=ON -DUSE_FFMPEG=OFF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR powerpc)
set(CMAKE_C_COMPILER powerpc-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER powerpc-linux-gnu-g++)
# The Espresso is a PowerPC 750 (no AltiVec).
set(CMAKE_C_FLAGS_INIT "-mcpu=750")
set(CMAKE_CXX_FLAGS_INIT "-mcpu=750")
set(CMAKE_CROSSCOMPILING_EMULATOR qemu-ppc -cpu 750cl -L /usr/powerpc-linux-gnu)
set(CMAKE_FIND_ROOT_PATH /usr/powerpc-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
set(USING_X11_VULKAN OFF CACHE BOOL "" FORCE)
set(OpenGL_GL_PREFERENCE LEGACY CACHE STRING "" FORCE)
set(CMAKE_CXX_STANDARD_LIBRARIES_INIT "-latomic")
