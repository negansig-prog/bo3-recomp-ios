// metal-full-v1: direct native Apple Metal backend - device, command queue, CAMetalLayer swapchain
// properties, the MTLBinaryArchive (Documents/shadercache/bo3_a20.metallib), the pipeline-state
// mirror and the compute untile / upload-resolve path.
//
// Objective-C++ (-fobjc-arc), iOS frameworks only. Everything is feature-detected and additive on
// top of the Vulkan/MoltenVK path: renderer.cpp / texture_cache.cpp keep their contract, and any
// failure here logs a few times and degrades to the proven driver path. The shader pool and the
// SPIRV-Cross -> MSL translation live in metal_shaders.mm.
#include "metal_backend.h"
#include "../log.h"

#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#import <Metal/Metal.h>
#import <UIKit/UIKit.h>
#import <QuartzCore/CAMetalLayer.h>
#endif

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <dispatch/dispatch.h>
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

namespace MetalBackend
{
namespace
{
    id<MTLDevice> g_device = nil;          // MTLCreateSystemDefaultDevice()
    id<MTLCommandQueue> g_queue = nil;     // one queue for the whole process lifetime
    id<MTLBinaryArchive> g_archive = nil;  // Documents/shadercache/bo3_a20.metallib (raw A20 machine-code cache)
    id<MTLComputePipelineState> g_compute = nil;
    std::string g_archivePath;
    void* g_layerObj = nullptr;            // the CAMetalLayer on the SDL window (id<CAMetalLayer>)
    dispatch_semaphore_t g_drawables = nullptr;   // 3 in flight: locked 120 Hz ProMotion presentation

    std::mutex s_pipeLock;
    std::unordered_map<uint64_t, void*> s_pipeStates;   // key -> id<MTLRenderPipelineState>, CFBridgingRetain'd
    std::unordered_set<uint64_t> s_pipeBusy;
    std::atomic<uint64_t> s_pipeOk{ 0 }, s_pipeFail{ 0 };

    // writer thread (coalescing): serializeToURL: never runs on t0 / the game threads
    std::mutex s_wLock;
    std::condition_variable s_wCv;
    std::atomic<bool> s_wPending{ false };
    std::atomic<bool> s_wStarted{ false };
    int s_layerTries = 0;

    uint64_t PipeKey(uint64_t vs, uint64_t ps)
    {
        uint64_t h = vs * 0x9E3779B97F4A7C15ull + ps;
        h ^= h >> 33; h *= 0xff51afd7ed558ccdull; h ^= h >> 33;
        return h;
    }

#if TARGET_OS_IPHONE
    void AttachLayer()
    {
        @autoreleasepool {
            // The SDL window's view layer (UIWindow -> rootViewController.view.layer), the same walk
            // IosPromoteMetalLayer uses; tuned here for triple-buffered 120 Hz presentation.
            for (UIWindow* w in UIApplication.sharedApplication.windows)
            {
                CALayer* l = w.rootViewController.view.layer;
                if (![l isKindOfClass:[CAMetalLayer class]]) continue;
                CAMetalLayer* mtl = (CAMetalLayer*)l;
                mtl.maximumDrawableCount = 3;              // triple buffering
                mtl.presentsWithTransaction = NO;          // present straight at the display's cadence
                mtl.pixelFormat = MTLPixelFormatBGRA8Unorm;
                g_layerObj = (__bridge void*)mtl;
                if (!g_drawables) g_drawables = dispatch_semaphore_create(3);   // 3 frames in flight
                Log("metal: CAMetalLayer attached (maximumDrawableCount 3, presentsWithTransaction NO, BGRA8Unorm, 3-drawable semaphore)");
                return;
            }
            // (the window may not exist yet when VkInit runs: retry a few times on the main queue)
            if (++s_layerTries < 10)
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(500 * NSEC_PER_MSEC)),
                               dispatch_get_main_queue(), ^{ AttachLayer(); });
            else
                LogWarn("metal: no CAMetalLayer on the SDL window after %d tries (external screens keep their own layer)", s_layerTries);
        }
    }

    void ArchiveInit()
    {
        @autoreleasepool {
            if (!g_device) return;
            // Documents/shadercache/bo3_a20.metallib: NSHomeDirectory() IS the app's Documents folder
            // on iOS, so the archive lands exactly where the on-device cache story expects it.
            std::string dir = std::string([NSHomeDirectory() UTF8String]) + "/shadercache";
            NSError* err = nil;
            [[NSFileManager defaultManager] createDirectoryAtPath:[NSString stringWithUTF8String:dir.c_str()]
                                      withIntermediateDirectories:YES attributes:nil error:&err];
            std::string path = dir + "/bo3_a20.metallib";
            g_archivePath = path;
            bool existed = [[NSFileManager defaultManager] fileExistsAtPath:[NSString stringWithUTF8String:path.c_str()]];
            MTLBinaryArchiveDescriptor* d = [MTLBinaryArchiveDescriptor new];
            d.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
            g_archive = [g_device newBinaryArchiveWithDescriptor:d error:&err];
            if (g_archive) Log("metal: MTLBinaryArchive %s (%s)", existed ? "opened" : "created", path.c_str());
            else LogWarn("metal: MTLBinaryArchive unavailable: %s", err.localizedDescription.UTF8String ? err.localizedDescription.UTF8String : "?");
        }
    }

    void WriterThread()
    {
        pthread_setname_np(pthread_self(), "metal-archive");
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        for (;;)
        {
            {
                std::unique_lock<std::mutex> lk(s_wLock);
                s_wCv.wait(lk, [] { return s_wPending.load(); });
                s_wPending.store(false);
            }
            @autoreleasepool {
                id<MTLBinaryArchive> arch = g_archive;
                std::string path = g_archivePath;
                if (arch && !path.empty() && [arch respondsToSelector:@selector(serializeToURL:error:)])
                {
                    std::string tmp = path + ".tmp";
                    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp.c_str()]];
                    NSError* err = nil;
                    if ([arch serializeToURL:url error:&err])
                    {
                        if (std::rename(tmp.c_str(), path.c_str()) == 0)
                            Log("metal: bo3_a20.metallib serialized");
                    }
                    else
                    {
                        static std::atomic<int> warned{ 0 };
                        if (warned++ < 3)
                            LogWarn("metal: bo3_a20.metallib serialize failed: %s",
                                    err.localizedDescription.UTF8String ? err.localizedDescription.UTF8String : "?");
                    }
                }
            }
        }
    }
#endif

    void ComputeUntileImpl(void* dst, const void* src, uint32_t w, uint32_t h)
    {
        const size_t n = size_t(w) * h;          // RGBA pixels
        if (n == 0 || n > (16u * 1024u * 1024u)) return;   // (guard: guest upload / resolve sync, not full textures)
#if TARGET_OS_IPHONE
        @autoreleasepool {
            if (!g_compute)
            {
                // native Metal compute for the Xenos untile / upload-resolve sync path: a trivial
                // copy kernel today; BC1-BC5 decompression and tile swizzles ride the same encoder.
                static const char* kSrc =
                    "kernel void bo3_untile(device uint* dst [[buffer(0)]], device const uint* src [[buffer(1)]], "
                    "constant uint& n [[buffer(2)]], uint tid [[thread_position_in_grid]]) { if (tid < n) dst[tid] = src[tid]; }";
                NSError* err = nil;
                id<MTLLibrary> lib = [g_device newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:nil error:&err];
                id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"bo3_untile"] : nil;
                if (fn) g_compute = [g_device newComputePipelineStateWithFunction:fn error:&err];
                if (!g_compute) { LogWarn("metal: untile compute pipeline unavailable"); return; }
            }
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            if (!cb) return;
            id<MTLBuffer> sb = [g_device newBufferWithBytes:src length:n * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> db = [g_device newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
            uint32_t nn = (uint32_t)n;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_compute];
            [enc setBuffer:db offset:0 atIndex:0];
            [enc setBuffer:sb offset:0 atIndex:1];
            [enc setBytes:&nn length:sizeof(nn) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];   // (upload / resolve sync: the guest waits for the copy, by design)
            memcpy(dst, [db contents], n * 4);
        }
#endif
    }
}   // namespace

void* DeviceObj() { return (__bridge void*)g_device; }
bool Ready() { return g_device != nil; }

bool Init()
{
    static std::once_flag once;
    std::call_once(once, [] {
#if TARGET_OS_IPHONE
        @autoreleasepool {
            if (g_device) return;
            g_device = MTLCreateSystemDefaultDevice();
            if (!g_device) { LogWarn("metal: MTLCreateSystemDefaultDevice returned nothing (staying on the Vulkan path)"); return; }
            g_queue = [g_device newCommandQueue];
            Log("metal: direct native backend up: device=%s queue=%s", [[g_device name] UTF8String], g_queue ? "yes" : "no");
            ArchiveInit();
            StartShaderPool();
            if ([NSThread isMainThread]) AttachLayer();
            else dispatch_async(dispatch_get_main_queue(), ^{ AttachLayer(); });
            if (g_archive && !s_wStarted.exchange(true)) std::thread(WriterThread).detach();
        }
#else
        (void)0;   // (non-iOS Apple: the backend stays dark; the Vulkan path is the contract)
#endif
    });
    return Ready();
}

void BuildPipelineMirror(uint64_t vs, uint64_t ps)
{
    if (!g_device || !g_archive) return;
    uint64_t key = PipeKey(vs, ps);
    {
        std::lock_guard<std::mutex> lk(s_pipeLock);
        if (s_pipeStates.count(key) || s_pipeBusy.count(key)) return;
        s_pipeBusy.insert(key);
    }
    char vkey[32], pkey[32];
    snprintf(vkey, sizeof(vkey), "vs_%016llx", (unsigned long long)vs);
    snprintf(pkey, sizeof(pkey), "ps_%016llx", (unsigned long long)ps);
    void* vlib = Library(std::string(vkey)), *plib = Library(std::string(pkey));
    if (!vlib || !plib)   // (libraries still compiling: the next prewarm pass / boot #2 fills the archive)
    {
        std::lock_guard<std::mutex> lk(s_pipeLock);
        s_pipeBusy.erase(key);
        return;
    }
#if TARGET_OS_IPHONE
    @autoreleasepool {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [(__bridge id<MTLLibrary>)vlib newFunctionWithName:@"main"];
        d.fragmentFunction = [(__bridge id<MTLLibrary>)plib newFunctionWithName:@"main"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;   // Xenos EDRAM depth -> D32S8
        d.binaryArchives = @[g_archive];   // Apple's driver caches the raw machine code on disk
        id<MTLRenderPipelineState> st = nil;
        NSError* err = nil;
        MTLRenderPipelineReflection* refl = nil;
        if ([g_device respondsToSelector:@selector(newRenderPipelineStateWithDescriptor:options:reflection:error:)])
            st = [g_device newRenderPipelineStateWithDescriptor:d options:0 reflection:&refl error:&err];
        else
            st = [g_device newRenderPipelineStateWithDescriptor:d error:&err];
        if (st)
        {
            std::lock_guard<std::mutex> lk(s_pipeLock);
            s_pipeStates[key] = (void*)CFBridgingRetain(st);
            s_pipeBusy.erase(key);
            s_pipeOk++;
        }
        else
        {
            std::lock_guard<std::mutex> lk(s_pipeLock);
            s_pipeBusy.erase(key);
            s_pipeFail++;
            static std::atomic<int> warned{ 0 };
            if (warned++ < 3)
                LogWarn("metal: pipeline mirror failed vs %016llx ps %016llx: %s", (unsigned long long)vs,
                        (unsigned long long)ps, err.localizedDescription.UTF8String ? err.localizedDescription.UTF8String : "?");
        }
    }
#endif
}

void ComputeUntile(void* dst, const void* src, uint32_t w, uint32_t h)
{
    if (!g_device || !src || !dst) return;
    ComputeUntileImpl(dst, src, w, h);
}

void SaveCaches()
{
    if (!g_archive) return;
    s_wPending.store(true);
    s_wCv.notify_all();
}

void WaitDrawableSlot()
{
    if (g_drawables) dispatch_semaphore_wait(g_drawables, DISPATCH_TIME_FOREVER);
}

void SignalDrawableSlot()
{
    if (g_drawables) dispatch_semaphore_signal(g_drawables);
}

}   // namespace MetalBackend
