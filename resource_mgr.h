// resource_mgr.h — ResourceManager 资源管理器
//
// 按「名字」统一分配 / 复用纹理与 SSBO。Pass 之间靠这些命名资源交接数据：
// Pass 声明「我要读/写哪个名字的资源」，ResourceManager 保证同名拿到同一个 GL 对象，
// 尺寸变了就重建。这样 Pass 的 binding 声明与实际的 GL 对象解耦。

#pragma once

#include <GLES3/gl31.h>
#include <cstddef>
#include <string>
#include <unordered_map>

namespace fi {

class ResourceManager {
public:
    // 纹理描述
    struct Tex {
        GLuint id      = 0;
        int    w       = 0;
        int    h       = 0;
        GLenum format  = GL_RGBA8;
        int    levels  = 1;       // mip 级数，1 = 单 level
    };

    // 获取或创建纹理。同名且尺寸/格式/级数一致则复用，否则重建。
    GLuint getTexture(const std::string& name, int w, int h,
                      GLenum format = GL_RGBA8, int levels = 1);

    // 获取或创建 SSBO（size_t 字节）。同名同大小复用。
    GLuint getSSBO(const std::string& name, size_t bytes);

    // 按名查纹理 id（不存在返回 0）
    GLuint findTexture(const std::string& name) const;

    // 按名查 SSBO id（不存在返回 0）
    GLuint findSSBO(const std::string& name) const;

    // 交换两个名字对应的纹理（prev/curr 双缓冲零拷贝交换用，只换引用不拷贝数据）
    void swapTextures(const std::string& a, const std::string& b);

    // 释放所有资源（退出时用）
    void clear();

private:
    std::unordered_map<std::string, Tex>   textures_;
    std::unordered_map<std::string, GLuint> ssbos_;
};

} // namespace fi
