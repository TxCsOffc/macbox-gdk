# MacBox GDK on Apple Silicon macOS

MacBox GDK runs Xbox Series X|S (GDK) executables on Apple Silicon Macs under Rosetta 2 + patched x86_64 CrossOver Wine, translating D3D12.X directly to **Apple Metal** (`MACBOX_GPU=metal`) or via Apple's D3DMetal (`MACBOX_GPU=d3d12`).

## Setup

Run `./setup.sh` from the repository root on macOS 15+ (Apple Silicon):
1. Installs required build tools via Homebrew (`rustup`, `llvm`, `lld`, `mingw-w64`, `bison`, `flex`, `pkgconf`).
2. Installs the pinned Rust toolchain and `x86_64-pc-windows-gnullvm` target.
3. Builds x86_64 dependencies (`tools/macos/build-deps.sh`) and patched CrossOver Wine (`tools/macos/build-crossover-wine.sh`) with SDL2 controller support and the compatibility patches in `tools/macos/patches/` (virtual-memory fixes, `NtQueryDirectoryObject` restart-byte fix, skipping the WASAPI CoreAudio event timer for polling streams, and following the macOS default audio output device on live device switches).
4. Extracts `D3DMetal.framework` (and `libmetalirconverter.dylib`) from Apple's Game Porting Toolkit `.dmg`.
5. Signs Wine's loader (`bin/wine` and `lib/wine/x86_64-unix/wine`) ad hoc, because MetalFX temporal upscaling needs a process with a valid code signature.
6. Builds `gdk-run.exe`.

To verify the CoreAudio timer patch, run `tools/macos/tests/coreaudio-event-timer.sh`
with MinGW-w64 installed and a default audio output device available. Set
`WINE` to test a specific CrossOver executable. Pass `--expect-unpatched` to
check the original timer counts on an unpatched CrossOver 26.3.0 runtime.

## Running a GDK Executable

`tools/macos/run.sh` defaults to `MACBOX_GPU=metal`, builds `target/metal` automatically if missing or outdated, wires `MACBOX_METAL_DLL`, `MACBOX_MSC_LIB`, `WINEDLLPATH`, and `MACBOX_METAL_CACHE`, sets Apple Silicon RDNA2/D3D12.X compatibility defaults, keeps the default Wine prefix outside the repository (`~/Library/Caches/macbox-gdk/wineprefix`), and converts POSIX `/...` paths in arguments and `MACBOX_*` variables to Wine `Z:\...` paths:

```bash
# Default (Series S profile, native Metal)
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe

# Series X profile
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe --console series-x
```

To rebuild the native Metal bridge manually:

```bash
sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh
```

This builds `target/metal/x86_64-unix/macbox_metal.so` and `target/metal/x86_64-windows/macbox_metal.dll`. If you invoke `gdk-run.exe` directly under Wine without `tools/macos/run.sh`, set `MACBOX_GPU=metal`, `WINEDLLPATH=/path/to/target/metal`, `MACBOX_METAL_DLL=Z:\path\to\target\metal\x86_64-windows\macbox_metal.dll`, and `MACBOX_MSC_LIB=/path/to/libmetalirconverter.dylib`.

## Key Environment Variables

| Variable | Effect |
|---|---|
| `MACBOX_GPU=metal` | Use the native Metal backend (`tools/macos/run.sh` default; set `d3d12` for D3DMetal) |
| `MACBOX_BCPACK_TABLES=<file>` | Optional override path for BCPack constant tables (defaults to bundled format tables) |
| `MACBOX_CACHE_DIR=<dir>` | Override shader/pipeline cache directory (must be outside this repository) |
| `MACBOX_SKIP_PIPELINES=<hash,...>` | Leave out pipelines that use these shaders (16-digit hashes), e.g. to drop an effect that renders wrongly. A workaround, not a fix |
| `MACBOX_DATA_DIR=<dir>` | Override persistent save-data directory (must be outside this repository) |
| `MACBOX_FAULT_TRACKING=0\|1` | Write-watch page tracking (`tools/macos/run.sh` defaults to `1` on macOS 27+ and `0` on macOS 26.x, where Rosetta cannot resume cross-page 32-byte AVX stores) |
| `MACBOX_NMT_PAGES=<rules>` | Fewer guarded pages via staged copy tracking: `count`, `copies`, `views`, `heaps` (picture risk), or `1` = `count,copies,views`. `tools/macos/run.sh` defaults to `1` with fault tracking on (macOS 27+) and the Metal backend; `0`/`off` guards everything as before |
| `MACBOX_FIDELITYFX_SPATIAL=0` | Disable the native MetalFX stand-in and run the title's own FidelityFX binaries (`DeserializeComputePipelineStateX` currently returns `E_NOTIMPL`; use `MACBOX_FIDELITYFX_METALFX` to choose the upscaler mode) |
| `MACBOX_FIDELITYFX_METALFX=temporal\|spatial\|bilinear` | Select the MetalFX upscaler backend (`temporal` default: `MTLFXTemporalScaler` with Halton jitter; `spatial`: `MTLFXSpatialScaler`; `bilinear`: compute fallback). Temporal needs Wine's loader to have a valid code signature, which `setup.sh` gives it. Without one the bridge uses the spatial scaler and says why, but the title still jitters its frames for temporal, so the image shimmers until `./setup.sh` is run or `spatial` is set |
| `MACBOX_METALFX_SHARPNESS=<0..1>` | Optional perceptual RCAS post-upscale sharpening strength (default `0`, or title-requested sharpness when non-zero) |
| `MACBOX_METAL_STRETCH=1` | Stretch presented frame to fill the drawable instead of aspect-preserving letterboxing |
| `MACBOX_METAL_RETINA=0` | Keep the Metal layer at scale 1 instead of the window's screen scale (by default the drawable matches the window's pixels on Retina displays, so the picture is not upscaled again by the system) |
| `MACBOX_COMPUTE_BUDGET_MS=<ms>` | Live-gameplay per-frame wait budget for newly compiled compute pipelines (adaptive default: `100` ms on first use when `<= 8` pipelines are queued, dropping to `20` ms during bursts or on repeat frames; setting this fixes an exact budget) |
| `MACBOX_GRAPHICS_BUDGET_MS=<ms>` | Live-gameplay per-frame wait budget for newly compiled graphics pipelines (adaptive default: `80` ms on first use when `<= 8` pipelines are queued, dropping to `12` ms during bursts or on repeat frames; setting this fixes an exact budget) |
| `MACBOX_WINDOW_MAX=<WxH>` | Maximum initial window size (e.g. `1280x720`) |
| `MACBOX_DISPLAY_MODE=<WxH>` | The one display mode reported to the title (default `3840x2160`); a smaller one makes a title size its output to it |
| `MACBOX_PRESENT_PLANE=<n>` | Override presented swapchain plane index (Series S multi-plane defaults to plane `0`) |
| `MACBOX_PRESENT_COMPOSITE=0\|1` | Force overlay plane compositing off or on (Series S defaults to `1`) |
| `MACBOX_SCREEN_PASS_WAIT=<sec>` | Wait budget in seconds for full-screen pipelines (default `15`, `0` disables) |
| `MACBOX_BVH_BUILDER=0\|1` | Toggle ray-tracing BVH builder execution (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_BVH_SIZE_ANSWER=0` | Stop writing the builder-reported maximum into a batched BVH build's compacted-size slots when the build is called (default on with the BVH builder; the title can read those slots before the GPU's post-build store lands) |
| `MACBOX_MAP_BACK=1` | When the title maps a GPU-written texture (render target or UAV) to read it, copy that texture kind back to title memory from then on, as `MACBOX_TEXTURE_BACK` does for the kinds it names (e.g. a 1x1 exposure target read on the CPU) |
| `MACBOX_HALVES_LANE_PAIRS=0\|1` | A wave64 compute program that reads across the 32-lane halves and that no other exact form takes runs as lane pairs, two console lanes per host thread, so a host wave holds the whole console wave (no LDS, no wave operation under a per-lane branch); `tools/macos/run.sh` defaults to `1`. Exact, and taken before half-local reads (`MACBOX_HALVES_LOCAL`) |
| `MACBOX_NAN_GUARD=0\|1\|exports,images,buffers` | Floats a program writes to a colour target (`exports`), a typed image (`images`) or a typed buffer view of a float format (`buffers`) have NaN made 0 and an infinity ±65504, so one bad value does not stay in a history the title blends into every frame; colour exports guard every NaN, stores only the default quiet NaN and infinities (a typed store may move an integer's bits). `1` is all three; off by default. Not the console's behaviour: a diagnostic (whether an artefact comes from NaN or infinities), not a fix; after longroad's guard. The shader cache keys on it |
| `MACBOX_CROSS_PAGE_READS=0\|1` | A read or write of title memory whose dwords reach the next 64 KiB page takes those dwords from, or stores them into, that page's host copy (each looked up in the page table), where the console reads and writes the memory that is there. On by default; `0` sends them through the first page's copy, where they read 0 and stores are lost when another copy follows. Exact |
| `MACBOX_GPU_VALUE_WRITES=0\|1` | Bottom-of-pipe writes of a value (`WriteValueBottomOfPipe`-style `write32`/`write64`) into memory the GPU sees are stored by the GPU in their place in the command stream, after the work before them and before the work after them, as on the console. On by default; `0` stores them on the CPU once the whole submission is done (later GPU work in it reads the old value). Exact |
| `MACBOX_METAL_SHARED_EVENT=0\|1` | Command buffers signal a shared event with their serial for the CPU to see them finish, as before. Off by default: completion comes from the completed handler, because each shared-event signal makes the driver wire the process's whole residency set again, and with tens of GiB resident that evicts and re-wires GPU memory on every submission (stalls of 100-250 ms). Diagnostic |
| `MACBOX_METAL_TEX_OWN_KIB=<KiB>` | Streamed (non-target) textures of at least this many KiB get a Metal allocation of their own instead of a slot in a 32 MiB heap, so evicting one gives its memory back (a heap stays wired while any texture in it lives). Default 256; `0` keeps every texture in heaps. Memory |
| `MACBOX_METAL_TEX_HOST=host[:<low GB>[:<free GB>]]\|0` | While less than `low` GB of the Mac's memory is available (`kern.memorystatus_level`), textures nothing views go, oldest first, until `free` GB is. Default `host` (15 and 17 GB); `0` keeps only the budget from the console's memory. The stats line counts them as `host_ev`. Memory |
| `MACBOX_QUAD_MASK=0\|1` | The title's per-draw quad sample mask (`OMSetSampleMaskX`, list slot 142; partial masks in complementary 25/50/75 % pairs for dithered level-of-detail crossfades and checkerboard passes) is honoured on the native Metal backend; **on by default**, `0` ignores it, as before (both levels then draw whole: flicker, z-fighting, noise). The mask has 16 bits for each pixel of a 2x2 quad, from the low bits up the pixels at (x even, y even), (x odd, y even), (x even, y odd), (x odd, y odd) of the window; only the target's samples count (bit 0 alone for one sample), and it lasts until the title sets a pipeline. A draw under a mask that leaves pixels out runs the *quad mask variant* of its pipeline, made on first use by a pipeline worker: the pixel program translated so that it begins by killing the pixels whose bit of a host-set user-data dword is clear (not depth-tested before it runs), or a pixel stage that only kills for a depth-only pipeline; until the variant is made, or if it cannot be, the draw is drawn whole (said once). A draw with no pixel enabled whose first stage stores nothing is not recorded. A pixel with only some of its samples enabled is drawn whole (counted). The shader cache keys the variant separately, so the first run after this switch fills it. A/B with `MACBOX_QUAD_MASK=0\|1`; `MACBOX_MASK_COUNT=1` logs, at each frame line, the masks set, the draws under them and what became of them (variant, not recorded, drawn whole) |
| `MACBOX_METAL_STATS=1\|2\|3` | Hardware Metal profiler (`1`: counters, `2`: GPU pass timings, `3`: per-pipeline compute timing). At any level, a `metal frame times` line every 5 s lists each frame's present-to-present time in ms; the `metal frame summary` line always carries their p50/p95/p99, maximum and count over 100 ms |
| `MACBOX_METAL_FPS_OVERLAY=0` | Disable the Metal present FPS HUD overlay |
| `MACBOX_METAL_CACHE=<dir>` | Override sharded `MTLBinaryArchive` cache directory |
| `MACBOX_METAL_NO_CACHE=1` | Disable `MTLBinaryArchive` persistence |
| `MACBOX_METAL_SERIAL_COMPUTE=pipeline\|1\|0` | Compute encoder sync mode (default `pipeline`: concurrent within same pipeline, barrier on pipeline switch; `1`: strict serial; `0`: concurrent) |
| `MACBOX_METAL_PER_CB_RESIDENCY=0` | Attach `MTLResidencySet` to `MTLCommandQueue` instead of per command buffer via `useResidencySet:` (default per-CB) |
| `MACBOX_METAL_RT_COMPRESS=1` | Omit speculative `MTLTextureUsageShaderWrite` on pure render targets so Apple7–9 GPUs retain lossless TBDR render-target compression |
| `MACBOX_METAL_FAST_IR=0\|1\|2` | Metal Shader Converter instrumentation level (`tools/macos/run.sh` defaults to `1`: drops loop-yield / redundant bounds checks while keeping LOD clamps, position invariance, and coherent views) |
| `MACBOX_TRANSLATE_CLZERO=0\|1` | Toggle PE load-time translation of AMD `clzero` clear loops on hosts without `CLZERO` (auto-enabled on Rosetta / non-AMD hosts) |
| `MACBOX_REWRITE_TRAPS=0` | Keep emulating trapped AMD-only instructions instead of rewriting each site at its first trap (`monitorx`, `mwaitx`, `rdpru`, single `clwb`, `insertq`; default on) |
| `MACBOX_FAST_MATH=0\|1` | Toggle fast-math lowering in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_FAST_FLUSH=0\|1` | Skip redundant 32-bit denormal flushes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_SHADER_CLEAN=0\|1` | Toggle IR cleanup passes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_UAV_SIZE_LEVEL0=0\|1` | Query mip level 0 for writable image dimensions on Metal (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_AUDIO_FOLLOW_DEFAULT=0` | Pin CoreAudio render streams to the startup `AudioDeviceID` (`kAudioUnitSubType_HALOutput`) instead of following macOS default output changes (`kAudioUnitSubType_DefaultOutput`) |
| `MACBOX_TITLE_HOOKS=<file>` | Entry hooks from a list kept outside the repository (`hook <rva> <steal> <entry bytes>`, then `poke <arg 1-4> <offset> u32\|u8 <value>` lines; see `crates/gdk-loader/src/hooks.rs`): the listed values are written into the memory an argument points at before the function runs. A hook whose entry bytes differ from the image is refused |
| `MACBOX_KEYS=<spec>` | Timed key presses (`<sec>:<Key>[:<hold_sec>],...`, e.g. `16:Enter:0.4`) |
| `MACBOX_LOG=<level>` | Log verbosity (`warn`, `info`, `debug`) |
| `MACBOX_DIAGNOSTICS=1` | Build `tools/macos/run.sh` with the `diagnostics` Cargo feature |

## Controllers

Wine is built with SDL2 (`tools/macos/build-deps.sh`). Wireless Xbox controllers work out of the box. For DualShock 4 / DualSense controllers, if HID input conflicts with SDL2, disable hidraw in the Wine prefix registry (`HKLM\System\CurrentControlSet\Services\WineBus` → `DisableHidraw = 1`).

## Running Tests Under Wine

```bash
# Host-native unit tests and static asset/compliance policy
cargo test --workspace
cargo xtask policy

# Synthetic Metal GPU backend tests under Wine
tools/macos/test-metal.sh
```

The Metal test runner requires the local bridge, Wine, a shader compiler and Apple's Metal Shader Converter. It checks the full test count and reports missing hardware cases as failures. Set `WINE` for a custom Wine build; its `lib/wine/x86_64-unix/wine` loader must have a valid code signature (an ad hoc one, `codesign -f -s -`, is enough), or the runner stops. For a separately installed toolkit, set `DXC_LIB` and `MACBOX_MSC_LIB` to its compiler and converter libraries.

To check Wine's NT object-directory enumeration under Rosetta, run the synthetic probe:

```bash
tools/macos/tests/query-directory.sh
```

The probe checks continuation, end-of-directory, and restart when the Windows x64 caller leaves a nonzero padding byte next to the restart flag.

## The live settings file

While a title runs, `MACBOX_LIVE_FILE` (default `Z:\tmp\macbox-live.txt`, that is `/tmp/macbox-live.txt` on the Mac)
is read again every half second: one `key value` per line, `#` starts a comment, a missing file means no keys.

Read at any time:

| key | meaning |
|---|---|
| `skip_ps <hex hash> ...` | draws whose pixel shader hash is listed are not recorded |
| `skip_vs <hex hash> ...` | the same for the vertex (or mesh) shader hash |
| `skip_indirect 1` | indirect draws (ExecuteIndirect that is not a dispatch) are not recorded |
| `quad_mask 0\|1` | the title's quad sample mask is ignored (0) or honoured (1) |

A `MACBOX_<NAME> <value>` line is set as that environment variable when the program starts, so any switch read once
can be set from the file too (the file wins over the launch command).
This is the Windows side's environment: the `MACBOX_METAL_*` switches the Unix bridge reads with `getenv` are not
reached by it and still go on the launch command (`play.sh <name> MACBOX_METAL_CLAMP_STATS=1`).

`MACBOX_DRAW_HIST=1` logs, at each frame line, the pipelines whose draw count falls to a quarter of its peak between
frames, and writes the latest frame's pipelines (pixel hash, vertex hash, draws, indirect draws) to
`Z:\tmp\macbox-pipelines.txt`: take hashes from there for `skip_ps` and bisect which pipeline draws what.
