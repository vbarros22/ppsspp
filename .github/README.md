# PPSSPP for Wii U (Aroma)

A port of modern [PPSSPP](https://github.com/hrydgard/ppsspp), the PSP emulator, to the Wii U as a native Aroma app (`.wuhb`).

This isn't the old 2020 Wii U port. It's built on current PPSSPP, with a GX2 graphics backend written from scratch, an IR-based PowerPC JIT, and many big-endian fixes. The Wii U's CPU is big-endian and the PSP is little-endian.

**Download:** [latest release](https://github.com/vbarros22/ppsspp/releases). Builds are work in progress and marked as pre-releases.

The port lives in the **`wiiu`** branch. The `master` branch is an untouched copy of upstream PPSSPP.

## Screenshots

Taken on a real Wii U (TV output, 2x PSP resolution), scaled down.

| | |
|---|---|
| ![PPSSPP's game list on the Wii U](images/game-list.jpg) | ![Dissidia Final Fantasy](images/dissidia.jpg) |
| ![GTA: Liberty City Stories](images/gta-lcs.jpg) | ![Ridge Racer 2](images/ridge-racer-2.jpg) |
| ![Hajime no Ippo Portable: Victorious Spirits](images/hajime-no-ippo.jpg) | |

## How it's made

Most of the code in this port was written by an AI ([Claude](https://www.anthropic.com/claude), by Anthropic), working with me ([vbarros22](https://github.com/vbarros22)). Commits that came out of that work say so in a `Co-Authored-By` line.

Every build is **tested on a real Wii U** before it's released, not only in an emulator. Each change is also checked on PC by replaying frame dumps recorded on the console. I set the goals, run the tests and decide what ships.

## Status

| Game | State |
|---|---|
| Castlevania: The Dracula X Chronicles (USA) | Plays well, also with the JIT |
| Dissidia Final Fantasy (USA) | Renders correctly, about 20 fps in battle |
| Hajime no Ippo Portable: Victorious Spirits (English fan translation) | Practically perfect, about 14-15 fps in fights |
| GTA: Liberty City Stories (USA) | Renders correctly, about 10 fps in the city |
| Persona 3 Portable (USA) | Menus and videos perfect, 3D not tested yet |
| Ridge Racer 2 (Europe) | Renders correctly (the speedometer was fixed in WIP 5) |
| Darkstalkers Chronicle: The Chaos Tower (USA) | Plays; always uses the software renderer, about 25 fps in fights |

**Working:** PPSSPP's menus and settings (with GamePad touch), sound, ISO/CSO games from the SD card, the GamePad, Pro Controller, Classic Controller and Wii Remote (sideways). Rendering is hardware-accelerated through GX2, at 2x PSP resolution by default, on both the TV and the GamePad. Frame dumps (L3+R3) can be recorded for bug reports.

**Not yet:** full speed in heavy 3D games, USB storage, the software renderer (don't use it). The JIT is experimental: if a game misbehaves, set the CPU core back to "IR interpreter".

**Next:** update to PPSSPP 2.0, a faster JIT, USB storage.

## Install

Copy the `wiiu` and `ppsspp` folders from the release zip to the root of the SD card, then launch PPSSPP from the Aroma menu.

- `sd:/wiiu/apps/ppsspp/PPSSPPWiiU.wuhb`: the app
- `sd:/wiiu/apps/ppsspp/assets/`: PPSSPP's assets
- `sd:/ppsspp/`: the memory stick (saves, settings, the log)

Put your ISO/CSO files anywhere on the SD card. No BIOS is needed.

## Reporting a bug

[Open an issue](https://github.com/vbarros22/ppsspp/issues/new/choose) with the game's name and ID. For a visual bug, press both sticks in (L3+R3) while the bug is on screen. That saves a frame dump to `sd:/ppsspp/PSP/SYSTEM/DUMP/`. Attach it along with `sd:/ppsspp/ppsspp_log.txt` and a photo of the screen.

Please report Wii U issues here, not on upstream PPSSPP.

## Building

You need devkitPro with wut and the Wii U CMake toolchain, plus [CafeGLSL](https://github.com/Exzap/CafeGLSL). CafeGLSL compiles PPSSPP's generated shaders on the console. Extract its release into `$DEVKITPRO/portlibs/wiiu`.

```
git clone -b wiiu --recursive https://github.com/vbarros22/ppsspp.git
cd ppsspp
cmake -S . -B build-wiiu -G Ninja -DCMAKE_TOOLCHAIN_FILE=$DEVKITPRO/cmake/WiiU.cmake -DCMAKE_BUILD_TYPE=Release
ninja -C build-wiiu PPSSPPWiiU_wuhb
```

The Wii U-specific code is mainly in `WiiU/` (frontend), `GPU/GX2/` and `Common/GPU/GX2/` (graphics), and `Core/MIPS/PPC/` (JIT).

## Credits and license

PPSSPP is created by Henrik Rydgård and many contributors. See the [upstream README](https://github.com/hrydgard/ppsspp#readme) and the in-app Credits screen. Thanks to Exzap for CafeGLSL, to the devkitPro and wut maintainers, and to aliaspider, whose earlier Wii U port was a useful reference.

Licensed under the GPL 2.0 or later, like PPSSPP.
