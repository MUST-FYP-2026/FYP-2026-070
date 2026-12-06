// pass.cpp — Pass 实现
//
// MipmapPass（Pass0）：完整实现，硬件 mip 金字塔。
// ComputePass（Pass1~4）：骨架，M3 接入算法时填充。

#include "pass.h"
#include "resource_mgr.h"

#include <android/log.h>

#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <cmath>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "FrameInterposer", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "FrameInterposer", __VA_ARGS__)

namespace fi {

// ===========================================================================
// MipmapPass（Pass0）
// ===========================================================================

MipmapPass::~MipmapPass() {
    if (fboRead_) glDeleteFramebuffers(1, &fboRead_);
    if (fboDraw_) glDeleteFramebuffers(1, &fboDraw_);
}

void MipmapPass::init(ResourceManager& res) {
    // mip 级数：从全分辨率一路缩到 1x1（或最小边为 1）
    maxLevel = (int)std::floor(std::log2((double)std::max(width, height))) + 1;

    // 创建带完整 mip 链的目标纹理（glTexStorage2D 一次性分配所有 level 的存储）
    GLuint tex = res.getTexture(outputTex, width, height, GL_RGBA8, maxLevel);
    glBindTexture(GL_TEXTURE_2D, tex);
    // mip 金字塔必须用 mipmap 过滤器，否则显示/采样时不会走 mip
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glBindTexture(GL_TEXTURE_2D, 0);

    // blit 需要 READ/DRAW 两个 FBO，各挂一个纹理 attachment
    glGenFramebuffers(1, &fboRead_);
    glGenFramebuffers(1, &fboDraw_);
}

void MipmapPass::execute(ResourceManager& res) {
    GLuint src = res.findTexture(inputTex);
    GLuint dst = res.findTexture(outputTex);
    if (!src || !dst) return;

    // 保存当前绑定，事后恢复，避免污染调用方状态
    GLint prevRead = 0, prevDraw = 0;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prevRead);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevDraw);

    // ① 源纹理挂到 READ FBO
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fboRead_);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, src, 0);

    // ② 目标纹理的 level 0 挂到 DRAW FBO
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fboDraw_);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, dst, 0);

    // ③ 硬件 blit：src 全分辨率 → dst level0
    glBlitFramebuffer(0, 0, width, height,
                      0, 0, width, height,
                      GL_COLOR_BUFFER_BIT, GL_NEAREST);

    // ④ 硬件 box filter 生成 level 1..maxLevel-1
    glBindTexture(GL_TEXTURE_2D, dst);
    glGenerateMipmap(GL_TEXTURE_2D);

    // 恢复绑定
    glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)prevRead);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)prevDraw);
    glBindTexture(GL_TEXTURE_2D, 0);
}

// ===========================================================================
// ComputePass（Pass1~4）骨架
// ===========================================================================

GLuint ComputePass::compileShader(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);

    // 编译错误直接打日志（真机运行时排查 .comp 问题的关键）
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
        LOGE("[Pass %s] shader compile failed: %s", name.c_str(), log);
    }
    return sh;
}

void ComputePass::init(ResourceManager& res) {
    (void)res;   // 资源在 execute 时通过 ResourceManager 按名解析

    // ① 读 .comp 源码
    FILE* f = fopen(shaderPath.c_str(), "rb");
    if (!f) {
        LOGE("[Pass %s] cannot open shader: %s", name.c_str(), shaderPath.c_str());
        return;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* src = (char*)malloc((size_t)len + 1);
    fread(src, 1, (size_t)len, f);
    src[len] = '\0';
    fclose(f);

    // ② 编译 compute shader + link program
    GLuint cs = compileShader(GL_COMPUTE_SHADER, src);
    free(src);

    program = glCreateProgram();
    glAttachShader(program, cs);
    glLinkProgram(program);
    glDeleteShader(cs);

    GLint ok = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        LOGE("[Pass %s] link failed: %s", name.c_str(), log);
        return;
    }
    LOGI("[Pass %s] program linked ok", name.c_str());
}

void ComputePass::execute(ResourceManager& res) {
    if (!program) return;

    glUseProgram(program);

    // ① 绑定 image 纹理（glBindImageTexture）
    for (const auto& b : imageBindings) {
        GLuint tex = res.findTexture(b.resource);
        if (!tex) {
            LOGE("[Pass %s] image resource not found: %s", name.c_str(), b.resource.c_str());
            continue;
        }
        glBindImageTexture(b.unit, tex, 0, GL_FALSE, 0, b.access, b.format);
    }

    // ② 绑定 SSBO（glBindBufferBase）
    for (const auto& b : ssboBindings) {
        GLuint buf = res.findSSBO(b.resource);
        if (!buf) {
            LOGE("[Pass %s] ssbo resource not found: %s", name.c_str(), b.resource.c_str());
            continue;
        }
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b.unit, buf);
    }

    // ③ dispatch
    glDispatchCompute(groupX, groupY, groupZ);

    // ④ 内存屏障：保证 image/SSBO 写入对后续可见
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
}

} // namespace fi
