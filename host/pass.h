// pass.h — Pass 抽象接口
//
// 每个 Pass 是管线中一个可替换的步骤，封装「启动时初始化 + 每帧执行」两件事。
// 这样改算法 = 替换某个 Pass 的 .comp 或实现，框架（Pipeline / ResourceManager）不动。
//
// 两种 Pass 形态：
//   - MipmapPass  : Pass0，硬件下采样（glGenerateMipmap），无 shader
//   - ComputePass : Pass1~4，有 .comp compute shader（M3 接入算法时填充实现）
//
// Pass 通过 init/execute 的 ResourceManager& 参数访问命名资源，自己不持有资源引用，
// 保证「资源名 → GL 对象」的解析始终由 ResourceManager 统一完成。

#pragma once

#include <GLES3/gl31.h>
#include <string>
#include <vector>

namespace fi {  // frame interpolation

class ResourceManager;  // 前向声明，实现在 resource_mgr.h

// ---------------------------------------------------------------------------
// Binding：把「资源名」绑到 shader 的某个 binding 点 / image unit。
// access / format 用于 glBindImageTexture（shader 里的 layout 要与之一致）。
// ---------------------------------------------------------------------------
struct Binding {
    int         unit = 0;               // binding point（SSBO 用 glBindBufferBase）或 image unit
    std::string resource;               // ResourceManager 中注册的资源名
    GLenum      access = GL_READ_WRITE; // 访问权限：GL_READ_ONLY / GL_WRITE_ONLY / GL_READ_WRITE
    GLenum      format = GL_RGBA8;      // image 格式，须与 shader layout(rgba8) 一致
};

// ---------------------------------------------------------------------------
// Pass 抽象基类
// ---------------------------------------------------------------------------
class Pass {
public:
    std::string name;

    explicit Pass(std::string n) : name(std::move(n)) {}
    virtual ~Pass() = default;

    // 启动时调用一次：编译 shader、创建/注册资源、准备绑定关系
    virtual void init(ResourceManager& res) = 0;

    // 每帧调用：bind → set uniform → dispatch（或 Blit）→ memory barrier
    virtual void execute(ResourceManager& res) = 0;
};

// ---------------------------------------------------------------------------
// ComputePass：有 .comp 的算法 Pass（Pass1~4）
// 本阶段只搭骨架，具体 shader 接入在 M3 完成。
// ---------------------------------------------------------------------------
class ComputePass : public Pass {
public:
    std::string shaderPath;                    // .comp 文件路径（运行时读源码编译）
    GLuint      program = 0;                   // 编译链接后的 program

    std::vector<Binding> imageBindings;        // glBindImageTexture 绑定（读写纹理）
    std::vector<Binding> ssboBindings;         // glBindBufferBase 绑定（SSBO）

    // dispatch 尺寸（由 grid 参数计算，见设计文档 §5.4）
    int groupX = 1, groupY = 1, groupZ = 1;

    ComputePass(std::string n, std::string path)
        : Pass(std::move(n)), shaderPath(std::move(path)) {}

    void init(ResourceManager& res) override;      // 读源码 → 编译 → link
    void execute(ResourceManager& res) override;   // 绑定 → dispatch → barrier

protected:
    GLuint compileShader(GLenum type, const char* src);
};

// ---------------------------------------------------------------------------
// MipmapPass（Pass0）：硬件生成 mip 金字塔
//
// 输入一张全分辨率纹理，输出一张带完整 mip 链的纹理：
//   1. 把输入 blit 到输出纹理的 level 0
//   2. glGenerateMipmap 用 GPU 硬件 box filter 生成 level 1..N
//
// 这是「先粗后细」金字塔的第一环，为 Pass1 的块级运动估计备料。
// ---------------------------------------------------------------------------
class MipmapPass : public Pass {
public:
    std::string inputTex;       // 资源名：全分辨率帧（单 level）
    std::string outputTex;      // 资源名：带 mip 链的纹理
    int         width  = 0;     // 输入宽
    int         height = 0;     // 输入高
    int         maxLevel = 1;   // mip 级数（log2(max(w,h))+1）

    MipmapPass(std::string n, std::string in, std::string out, int w, int h)
        : Pass(std::move(n)), inputTex(std::move(in)), outputTex(std::move(out)),
          width(w), height(h) {}

    ~MipmapPass() override;     // 释放 FBO

    void init(ResourceManager& res) override;       // 创建带 mip 的目标纹理 + FBO
    void execute(ResourceManager& res) override;    // blit level0 + glGenerateMipmap

private:
    GLuint fboRead_ = 0;        // 挂输入纹理（读源）
    GLuint fboDraw_ = 0;        // 挂输出纹理 level0（写目标）
};

} // namespace fi
