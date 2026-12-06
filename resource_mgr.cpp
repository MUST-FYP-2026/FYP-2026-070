// resource_mgr.cpp — ResourceManager 实现

#include "resource_mgr.h"

#include <utility>

namespace fi {

GLuint ResourceManager::getTexture(const std::string& name, int w, int h,
                                   GLenum format, int levels) {
    auto it = textures_.find(name);
    // 同名且尺寸/格式/级数完全一致 → 复用
    if (it != textures_.end() &&
        it->second.w == w && it->second.h == h &&
        it->second.format == format && it->second.levels == levels) {
        return it->second.id;
    }

    // 尺寸变了 → 删旧建新
    if (it != textures_.end()) {
        glDeleteTextures(1, &it->second.id);
    }

    GLuint id = 0;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    // glTexStorage2D 一次性分配所有 mip level 的存储（不可变存储，GLES3 标准）
    glTexStorage2D(GL_TEXTURE_2D, levels, format, w, h);
    // 关键：必须设置过滤参数。默认 min filter 是 GL_NEAREST_MIPMAP_LINEAR（需要 mip），
    // 单 level 纹理（levels==1）会导致 mipmap-incomplete → FBO incomplete → blit 静默失败。
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER,
                    levels > 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glBindTexture(GL_TEXTURE_2D, 0);

    textures_[name] = Tex{id, w, h, format, levels};
    return id;
}

GLuint ResourceManager::getSSBO(const std::string& name, size_t bytes) {
    auto it = ssbos_.find(name);
    if (it != ssbos_.end()) {
        return it->second;   // 复用（假设同名 SSBO 大小不变，大小会变时由调用方处理）
    }

    GLuint id = 0;
    glGenBuffers(1, &id);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, id);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, nullptr, GL_DYNAMIC_COPY);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    ssbos_[name] = id;
    return id;
}

GLuint ResourceManager::findTexture(const std::string& name) const {
    auto it = textures_.find(name);
    return it == textures_.end() ? 0 : it->second.id;
}

GLuint ResourceManager::findSSBO(const std::string& name) const {
    auto it = ssbos_.find(name);
    return it == ssbos_.end() ? 0 : it->second;
}

void ResourceManager::swapTextures(const std::string& a, const std::string& b) {
    auto ia = textures_.find(a);
    auto ib = textures_.find(b);
    if (ia == textures_.end() || ib == textures_.end()) return;
    std::swap(ia->second, ib->second);
}

void ResourceManager::clear() {
    for (auto& kv : textures_) {
        glDeleteTextures(1, &kv.second.id);
    }
    for (auto& kv : ssbos_) {
        glDeleteBuffers(1, &kv.second);
    }
    textures_.clear();
    ssbos_.clear();
}

} // namespace fi
