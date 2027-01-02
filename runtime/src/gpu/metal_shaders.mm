// metal-full-v1: SPIRV-Cross -> MSL 2.4 translation + the 4-thread parallel MTLLibrary pool.
//
// Objective-C++ (-fobjc-arc), built into bo3_mp / bo3_zm on iOS only (CMakeLists.txt). The Xenos
// SPIR-V shader_translator.cpp produces is turned into iOS Metal Shading Language here (MSL 2.4,
// platform iOS) and compiled into MTLLibraries on a dedicated worker pool - in parallel with
// MoltenVK's own compilation, so the A20's machine code is warm before the first draw and
// metal_backend.mm's MTLBinaryArchive can cache it across boots.
//
// Every path is additive: a translate / compile failure logs a few times and the Vulkan module
// stays authoritative. Nothing here is load-bearing for the game.
#include "metal_backend.h"
#include "../log.h"

#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#import <Metal/Metal.h>
#endif

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#include "spirv_msl.hpp"

namespace MetalBackend
{
namespace
{
    struct LibJob { std::string key, msl; };

    std::mutex s_lock;
    std::condition_variable s_cv;
    std::deque<LibJob> s_queue;
    std::unordered_set<std::string> s_pending;                   // keys queued or compiling (a re-key is dropped)
    std::unordered_map<std::string, void*> s_libs;               // key -> id<MTLLibrary>, CFBridgingRetain'd (process lifetime)
    std::atomic<bool> s_gameplay{ false };                       // false: USER_INITIATED (load / prewarm); true: UTILITY
    std::atomic<bool> s_poolStarted{ false };
    std::atomic<uint64_t> s_okCount{ 0 }, s_failCount{ 0 };

    void PoolThread(int idx)
    {
        char name[32];
        snprintf(name, sizeof(name), "metal-shader%d", idx);
        pthread_setname_np(pthread_self(), name);
        for (;;)
        {
            LibJob j;
            {
                std::unique_lock<std::mutex> lk(s_lock);
                s_cv.wait(lk, [] { return !s_queue.empty(); });
                j = std::move(s_queue.front());
                s_queue.pop_front();
            }
            // QoS follows the game phase: full speed while loading / prewarming, utility during
            // gameplay - the same step-down renderer.cpp's pipeline builders use.
#ifdef __APPLE__
            pthread_set_qos_class_self_np(s_gameplay.load(std::memory_order_relaxed) ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INITIATED, 0);
#endif
            void* lib = nullptr;
#if TARGET_OS_IPHONE
            @autoreleasepool {
                id<MTLDevice> dev = (__bridge id<MTLDevice>)DeviceObj();
                NSString* src = [NSString stringWithUTF8String:j.msl.c_str()];
                if (dev && src)
                {
                    NSError* err = nil;
                    id<MTLLibrary> l = [dev newLibraryWithSource:src options:nil error:&err];
                    if (l) lib = (void*)CFBridgingRetain(l);   // (kept for the process lifetime - the archive story needs it)
                    else
                    {
                        s_failCount++;
                        static std::atomic<int> warned{ 0 };
                        if (warned++ < 3)
                            LogWarn("metal: MTLLibrary compile failed for %s: %s", j.key.c_str(),
                                    err.localizedDescription.UTF8String ? err.localizedDescription.UTF8String : "?");
                    }
                }
            }
#endif
            {
                std::lock_guard<std::mutex> lk(s_lock);
                if (lib) s_libs[j.key] = lib;
                s_pending.erase(j.key);
            }
            if (lib) s_okCount++;
        }
    }
}   // namespace

bool TranslateSpvToMsl(const std::vector<uint32_t>& spv, bool isPixel, std::string& mslOut, std::string& errOut)
{
    (void)isPixel;   // (the stage comes from the SPIR-V itself; the flag only names diagnostics upstream)
    if (spv.size() < 8 || spv[0] != 0x07230203u) { errOut = "not SPIR-V"; return false; }
    try
    {
        spirv_cross::CompilerMSL comp(spv.data(), spv.size());
        auto opts = comp.get_msl_options();
        opts.platform = spirv_cross::CompilerMSL::Options::Platform::iOS;
        // MSL 2.4 lives in Options::msl_version; set_msl_version() is an MSLOptions member, not on CompilerMSL
        opts.msl_version = spirv_cross::CompilerMSL::Options::make_msl_version(2, 4);
        comp.set_msl_options(opts);
        // push constants / storage buffers / samplers keep SPIRV-Cross's default MSL naming: the
        // Vulkan path stays authoritative, and the MTLBinaryArchive caches machine code per function.
        mslOut = comp.compile();
        return !mslOut.empty();
    }
    catch (const std::exception& e) { errOut = e.what(); return false; }
    catch (...) { errOut = "SPIRV-Cross threw"; return false; }
}

void CompileLibrary(const std::string& key, const std::string& msl)
{
    {
        std::lock_guard<std::mutex> lk(s_lock);
        if (s_pending.count(key) || s_libs.count(key)) return;   // (queued / compiled: first one wins - same shader)
        s_pending.insert(key);
        s_queue.push_back({ key, msl });
    }
    s_cv.notify_all();
}

void* Library(const std::string& key)
{
    std::lock_guard<std::mutex> lk(s_lock);
    auto it = s_libs.find(key);
    return it == s_libs.end() ? nullptr : it->second;
}

void SetGameplayMode(bool gameplay) { s_gameplay.store(gameplay, std::memory_order_relaxed); }

void StartShaderPool()
{
    if (!s_poolStarted.exchange(true))
        for (int i = 0; i < 4; i++)   // the 4-thread parallel worker pool
            std::thread(PoolThread, i).detach();
}

}   // namespace MetalBackend
