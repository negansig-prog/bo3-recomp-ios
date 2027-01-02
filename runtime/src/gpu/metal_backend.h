// metal-full-v1: direct native Apple Metal backend - public surface.
//
// This header is NEW (ppc/ never includes it, and no existing header changes): editing it cannot
// trigger a ppc_recomp rebuild. It declares exactly what renderer.cpp / vk.cpp call; the
// implementation lives in metal_backend.mm (device, command queue, CAMetalLayer, MTLBinaryArchive,
// pipeline mirror, compute untile, writer thread) and metal_shaders.mm (SPIRV-Cross -> MSL 2.4 +
// the 4-thread parallel MTLLibrary pool).
//
// Every entry point is feature-detected and additive on top of the Vulkan/MoltenVK path: before
// Init(), or on a device without Metal, they are no-ops / return false - renderer.cpp and
// texture_cache.cpp keep their contract untouched.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace MetalBackend
{
    // True once Init() has a device + command queue (false before / on failure).
    bool Ready();
    // The id<MTLDevice> as void* (nullptr before Init()). metal_shaders.mm casts it back.
    void* DeviceObj();
    // Idempotent, any thread: MTLCreateSystemDefaultDevice + command queue, the CAMetalLayer
    // properties (maximumDrawableCount 3, presentsWithTransaction NO, pixelFormat BGRA8Unorm) and
    // the 3-drawable dispatch semaphore for locked 120 Hz ProMotion presentation, the
    // MTLBinaryArchive (Documents/shadercache/bo3_a20.metallib), the shader worker pool and the
    // coalescing archive writer. Logs once; never fails the game.
    bool Init();
    // SPIRV-Cross -> MSL 2.4 (platform iOS). isPixel only names diagnostics; the stage comes from
    // the SPIR-V itself. Returns false (errOut set) on a translate error - the caller keeps the
    // Vulkan module either way.
    bool TranslateSpvToMsl(const std::vector<uint32_t>& spv, bool isPixel, std::string& mslOut, std::string& errOut);
    // Queue `msl` for the 4-thread parallel MTLLibrary pool under `key` (QoS: USER_INITIATED until
    // SetGameplayMode(true), then UTILITY). A key already queued / compiled is dropped (same shader).
    void CompileLibrary(const std::string& key, const std::string& msl);
    // id<MTLLibrary> for `key`, nullptr while compiling / on failure. Kept alive process-wide.
    void* Library(const std::string& key);
    // Mirror a (vs, ps) shader pair into an MTLRenderPipelineState (binaryArchives:
    // Documents/shadercache/bo3_a20.metallib) from a builder thread. Feature-detected; called after
    // the Vulkan pipeline exists so the archive fills in parallel with gameplay - boot #2 then
    // loads raw A20 Pro machine code instead of recompiling.
    void BuildPipelineMirror(uint64_t vs, uint64_t ps);
    // Guest upload / resolve sync: copy w*h RGBA pixels src->dst through an
    // MTLComputeCommandEncoder (the native untile path; BC1-BC5 decompression rides the same
    // encoder). No-op without a device.
    void ComputeUntile(void* dst, const void* src, uint32_t w, uint32_t h);
    // false during load / prewarm (USER_INITIATED), true during gameplay (UTILITY).
    void SetGameplayMode(bool gameplay);
    // Post a coalescing request to the dedicated QOS_CLASS_UTILITY writer thread: the Metal binary
    // archive is serialized atomically (tmp + rename) off any game thread - zero disk I/O on t0.
    // Safe to call from any thread, any rate. (spv_cache.bin / shader_manifest_*.bin already have
    // their own off-thread writers in renderer.cpp.)
    void SaveCaches();
    // Triple-buffered present sync: block until a drawable slot is free, signal after present.
    // (The direct CAMetalLayer path; MoltenVK keeps managing the actual present until the direct
    // swapchain takes over.)
    void WaitDrawableSlot();
    void SignalDrawableSlot();
    // Start the 4 shader-pool threads (called from Init(); idempotent).
    void StartShaderPool();
}
