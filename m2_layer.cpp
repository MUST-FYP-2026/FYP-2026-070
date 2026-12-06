// m2_layer.cpp — M4a：帧序控制验证（双 swap + 拼接中间帧）
//
// 一个游戏帧周期送显两帧：拼接中间帧（上半前帧、下半后帧）+ 原帧，帧率翻倍。
// 用拼接假算法验证双 swap 帧序控制机制；真光流 warp 就绪后替换 splice.comp 即可。
//
// 复用 M3a 的经验：双 swap hook、pthread_mutex 防多线程竞态、按尺寸过滤多 surface。

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>

#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include <dlfcn.h>
#include <atomic>

#include <android/log.h>

#include "pass.h"
#include "resource_mgr.h"
#include "pipeline.h"

#define LOG_TAG "FrameInterposer"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

using namespace fi;

// ---------------------------------------------------------------------------
// 函数指针类型与全局状态
// ---------------------------------------------------------------------------
typedef void* (*PFN_GETNEXT)(void*, const char*);
typedef EGLBoolean (*PFN_SWAPBUFFERS)(EGLDisplay, EGLSurface);
typedef EGLBoolean (*PFN_SWAPBUFFERSWITHDAMAGE)(EGLDisplay, EGLSurface, EGLint*, EGLint);
typedef EGLBoolean (*PFN_QUERYSURFACE)(EGLDisplay, EGLSurface, EGLint, EGLint*);
typedef EGLBoolean (*PFN_PRESENTTIME)(EGLDisplay, EGLSurface, EGLnsecsANDROID);
typedef EGLBoolean (*PFN_SWAPINTERVAL)(EGLDisplay, EGLint);

static void* g_layer_id = nullptr;
static PFN_GETNEXT g_getNext = nullptr;

static PFN_SWAPBUFFERS           real_eglSwapBuffers = nullptr;
static PFN_SWAPBUFFERSWITHDAMAGE real_eglSwapBuffersWithDamage = nullptr;
static PFN_QUERYSURFACE          real_eglQuerySurface = nullptr;
static PFN_PRESENTTIME           real_eglPresentationTimeANDROID = nullptr;
static PFN_SWAPINTERVAL          real_eglSwapInterval = nullptr;

static Pipeline g_pipeline;
static GLuint   g_captureFbo = 0;   // 抓帧/送显复用 FBO
static int      g_w = 0, g_h = 0;   // 当前 surface 尺寸
static int      g_frame = 0;        // 游戏帧计数（每次 hook 加 1）
static int      g_hasPrev = 0;      // 是否有上一帧（首帧无 prev，降级只送原帧）

// 帧周期测量（动态测得游戏实际帧间隔，用于计算两帧时间戳）
static EGLnsecsANDROID g_lastTime = 0;
static EGLnsecsANDROID g_frameInterval = 16666667;   // 默认 60fps = 16.6ms

// swap 阻塞返回时刻（若游戏用 eglSwapInterval(1)，返回时刻 = vsync 相位）
static EGLnsecsANDROID g_lastSwapReturn = 0;
static int g_swapReturnCount = 0;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static const char* SHADER_PATH = "/data/local/debug/gles/splice.comp";

// ---------------------------------------------------------------------------
// Choreographer vsync 获取：dlopen libandroid.so，注册 AChoreographer 回调，
// 拿 SurfaceFlinger 的真实 vsync 时间戳（替换 clock_gettime 预测的关键）。
// ---------------------------------------------------------------------------
typedef void* (*PFN_ChoreoGetInstance)();
typedef void  (*PFN_ChoreoPostVsync)(void*, void (*)(long, void*), void*);

static void* g_choreographer = nullptr;
static PFN_ChoreoPostVsync g_postFrame = nullptr;
static std::atomic<long> g_lastVsyncNanos{0};   // 最近一个 vsync 时间戳（原子，跨线程读）
static long g_vsyncCount = 0;

static void vsync_callback(long frameTimeNanos, void* data) {
    (void)data;
    long prev = g_lastVsyncNanos.exchange(frameTimeNanos);
    g_vsyncCount++;
    if (g_vsyncCount % 60 == 0) {
        LOGI("M4a vsync #%ld time=%lld delta=%lld",
             g_vsyncCount, (long long)frameTimeNanos,
             (long long)(frameTimeNanos - prev));
    }
    // 回调是一次性的，重新注册接收下一个 vsync
    if (g_postFrame && g_choreographer)
        g_postFrame(g_choreographer, vsync_callback, nullptr);
}

static void init_choreographer_vsync() {
    void* lib = dlopen("libandroid.so", RTLD_NOW);
    if (!lib) { LOGE("M4a dlopen libandroid.so failed"); return; }
    PFN_ChoreoGetInstance getInstance =
        (PFN_ChoreoGetInstance)dlsym(lib, "AChoreographer_getInstance");
    g_postFrame = (PFN_ChoreoPostVsync)dlsym(lib, "AChoreographer_postFrameCallback");
    if (!getInstance || !g_postFrame) {
        LOGE("M4a dlsym choreographer failed: getInstance=%p postFrame=%p",
             (void*)getInstance, (void*)g_postFrame);
        return;
    }
    g_choreographer = getInstance();
    g_postFrame(g_choreographer, vsync_callback, nullptr);
    LOGI("M4a choreographer frameCallback registered");
}

// ---------------------------------------------------------------------------
static void* lookup(const char* name) {
    if (g_getNext) {
        void* p = g_getNext(g_layer_id, name);
        if (p) return p;
    }
    return (void*)eglGetProcAddress(name);
}

// ---------------------------------------------------------------------------
// 抓帧：back buffer(0) → tex
// ---------------------------------------------------------------------------
static void capture_frame(GLuint tex, int w, int h) {
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g_captureFbo);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, tex, 0);
    glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
}

// ---------------------------------------------------------------------------
// 送显：tex → back buffer(0)
// ---------------------------------------------------------------------------
static void present_frame(GLuint tex, int w, int h) {
    glBindFramebuffer(GL_READ_FRAMEBUFFER, g_captureFbo);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, tex, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
}

// ---------------------------------------------------------------------------
// 重建 pipeline：prevFrame/currFrame/outTex 三纹理 + 拼接 ComputePass
// ---------------------------------------------------------------------------
static void rebuild_pipeline(int w, int h) {
    g_pipeline.clear();
    g_pipeline.resources.clear();

    g_pipeline.resources.getTexture("prevFrame", w, h, GL_RGBA8, 1);
    g_pipeline.resources.getTexture("currFrame", w, h, GL_RGBA8, 1);
    g_pipeline.resources.getTexture("outTex",    w, h, GL_RGBA8, 1);

    auto* cp = new ComputePass("Splice", SHADER_PATH);
    cp->imageBindings.push_back({0, "prevFrame", GL_READ_ONLY,  GL_RGBA8});
    cp->imageBindings.push_back({1, "currFrame", GL_READ_ONLY,  GL_RGBA8});
    cp->imageBindings.push_back({2, "outTex",    GL_WRITE_ONLY, GL_RGBA8});
    cp->groupX = (w + 15) / 16;
    cp->groupY = (h + 15) / 16;
    cp->groupZ = 1;

    g_pipeline.addPass(std::unique_ptr<Pass>(cp));
    g_pipeline.init();

    g_hasPrev = 0;   // 尺寸变了，上一帧失效
    LOGI("M4a pipeline rebuilt: %dx%d, groups %dx%d", w, h, cp->groupX, cp->groupY);
}

// ---------------------------------------------------------------------------
// 每帧处理：抓帧 → 拼接中间帧 → 双 swap（中间帧 + 原帧）→ 交换 prev/curr
// ---------------------------------------------------------------------------
static void process_frame(EGLDisplay dpy, EGLSurface surface) {
    pthread_mutex_lock(&g_lock);

    EGLint w = 0, h = 0;
    if (real_eglQuerySurface) {
        real_eglQuerySurface(dpy, surface, EGL_WIDTH, &w);
        real_eglQuerySurface(dpy, surface, EGL_HEIGHT, &h);
    }
    if (w <= 0 || h <= 0) {
        pthread_mutex_unlock(&g_lock);
        real_eglSwapBuffers(dpy, surface);   // 异常降级：正常单 swap 放行
        return;
    }

    // 只处理主渲染 surface，跳过全屏 UI 层（M3a 踩过的坑）
    if (w >= 2000 || h >= 2000) {
        pthread_mutex_unlock(&g_lock);
        real_eglSwapBuffers(dpy, surface);
        return;
    }

    if (w != g_w || h != g_h) {
        g_w = w; g_h = h;
        rebuild_pipeline(w, h);
    }

    if (g_captureFbo == 0) {
        glGenFramebuffers(1, &g_captureFbo);   // 首次执行（已有 context）才创建
    }

    GLint prevRead = 0, prevDraw = 0;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prevRead);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevDraw);

    // ① 抓帧：back buffer → currFrame
    GLuint currFrame = g_pipeline.resources.findTexture("currFrame");
    capture_frame(currFrame, w, h);

    // 时间戳：用 Choreographer 拿到的真实 vsync（替换 clock_gettime 预测）
    long vsync = g_lastVsyncNanos.load();
    long vsyncPeriod = 8333333;   // 120Hz vsync 周期（8.33ms）

    // ② 生成中间帧 + 第一次 swap（显示拼接中间帧 → 下一个 vsync）
    if (g_hasPrev) {
        g_pipeline.run();   // splice: prevFrame + currFrame → outTex
        GLuint outTex = g_pipeline.resources.findTexture("outTex");
        present_frame(outTex, w, h);
        if (real_eglPresentationTimeANDROID)
            real_eglPresentationTimeANDROID(dpy, surface, vsync + vsyncPeriod);
        real_eglSwapBuffers(dpy, surface);   // 显示周期 A：中间帧
    }

    // ③ 送显原帧 + 第二次 swap（显示当前帧 → 再下一个 vsync）
    present_frame(currFrame, w, h);
    if (real_eglPresentationTimeANDROID)
        real_eglPresentationTimeANDROID(dpy, surface, vsync + vsyncPeriod * 2);
    real_eglSwapBuffers(dpy, surface);       // 显示周期 B：原帧

    // 诊断：测 swap 返回时刻（若 swap 阻塞等 vsync，返回时刻 = vsync 相位）
    {
        struct timespec rts;
        clock_gettime(CLOCK_MONOTONIC, &rts);
        EGLnsecsANDROID rt = (EGLnsecsANDROID)rts.tv_sec * 1000000000LL + rts.tv_nsec;
        g_swapReturnCount++;
        if (g_swapReturnCount % 120 == 0) {
            LOGI("M4a swapReturn #%d t=%lld delta=%lld",
                 g_swapReturnCount, (long long)rt,
                 (long long)(rt - g_lastSwapReturn));
        }
        g_lastSwapReturn = rt;
    }

    // ④ 交换 prev/curr（当前帧变成下一轮的上一帧）
    g_pipeline.resources.swapTextures("prevFrame", "currFrame");
    g_hasPrev = 1;

    // 恢复绑定
    glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)prevRead);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)prevDraw);

    g_frame++;
    if (g_frame % 60 == 0) LOGI("M4a frame %d (%dx%d), 2x swap ok", g_frame, w, h);

    pthread_mutex_unlock(&g_lock);
}

// ---------------------------------------------------------------------------
// hook：process_frame 内部已完成 swap，这里直接返回成功
// ---------------------------------------------------------------------------
static EGLBoolean hook_eglSwapBuffers(EGLDisplay dpy, EGLSurface surface) {
    process_frame(dpy, surface);
    return EGL_TRUE;
}

static EGLBoolean hook_eglSwapBuffersWithDamage(EGLDisplay dpy, EGLSurface surface,
                                                EGLint* rects, EGLint n_rects) {
    (void)rects; (void)n_rects;   // 忽略损坏区域，全屏双 swap
    process_frame(dpy, surface);
    return EGL_TRUE;
}

// ---------------------------------------------------------------------------
// hook eglPresentationTimeANDROID：拦截游戏设置的显示时间（= 游戏的 vsync 相位意图）
// ---------------------------------------------------------------------------
static int g_gamePresentCount = 0;
static EGLnsecsANDROID g_lastGamePresent = 0;

static EGLBoolean hook_eglPresentationTimeANDROID(EGLDisplay dpy, EGLSurface surface,
                                                  EGLnsecsANDROID time) {
    g_gamePresentCount++;
    if (g_gamePresentCount % 120 == 0) {
        LOGI("M4a game presentTime #%d time=%lld delta=%lld",
             g_gamePresentCount, (long long)time,
             (long long)(time - g_lastGamePresent));
    }
    g_lastGamePresent = time;
    if (real_eglPresentationTimeANDROID)
        return real_eglPresentationTimeANDROID(dpy, surface, time);
    return EGL_TRUE;
}

// ---------------------------------------------------------------------------
// hook eglSwapInterval：拦截游戏设置的 swap 间隔（帧率档位）
// ---------------------------------------------------------------------------
static EGLBoolean hook_eglSwapInterval(EGLDisplay dpy, EGLint interval) {
    LOGI("M4a game eglSwapInterval(%d)", interval);
    if (real_eglSwapInterval)
        return real_eglSwapInterval(dpy, interval);
    return EGL_TRUE;
}

// ---------------------------------------------------------------------------
// GLES Layer 入口（extern "C"）
// ---------------------------------------------------------------------------
extern "C" void* AndroidGLESLayer_Initialize(void* layer_id, PFN_GETNEXT next) {
    g_layer_id = layer_id;
    g_getNext = next;
    real_eglQuerySurface = (PFN_QUERYSURFACE)lookup("eglQuerySurface");
    real_eglPresentationTimeANDROID = (PFN_PRESENTTIME)lookup("eglPresentationTimeANDROID");
    real_eglSwapInterval = (PFN_SWAPINTERVAL)lookup("eglSwapInterval");
    // 注意：此处尚无 GLES context，不能调用任何 GL 函数。
    // dlopen/dlsym 不是 GL 函数，可安全调用（Choreographer 不依赖 GL context）。
    init_choreographer_vsync();
    LOGI("M4a layer initialized, querySurface=%p, presentTime=%p, swapInterval=%p",
         real_eglQuerySurface, real_eglPresentationTimeANDROID, real_eglSwapInterval);
    return nullptr;
}

extern "C" void* AndroidGLESLayer_GetProcAddress(const char* name, void* next) {
    if (strcmp(name, "eglSwapBuffers") == 0) {
        real_eglSwapBuffers = (PFN_SWAPBUFFERS)next;
        return (void*)hook_eglSwapBuffers;
    }
    if (strcmp(name, "eglSwapBuffersWithDamageKHR") == 0) {
        real_eglSwapBuffersWithDamage = (PFN_SWAPBUFFERSWITHDAMAGE)next;
        return (void*)hook_eglSwapBuffersWithDamage;
    }
    if (strcmp(name, "eglPresentationTimeANDROID") == 0) {
        real_eglPresentationTimeANDROID = (PFN_PRESENTTIME)next;
        return (void*)hook_eglPresentationTimeANDROID;
    }
    if (strcmp(name, "eglSwapInterval") == 0) {
        real_eglSwapInterval = (PFN_SWAPINTERVAL)next;
        return (void*)hook_eglSwapInterval;
    }
    return next;
}
