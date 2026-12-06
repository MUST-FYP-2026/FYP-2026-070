#pragma once

#include "dispatch_forward_comp.h"
#include <array>

namespace pass1_dis_scene {

struct Layout {
    GLuint width, height;
    GLuint columns(GLuint level) const { return ((width >> level)-5)/4+1; }
    GLuint rows(GLuint level) const { return ((height >> level)-5)/4+1; }
    GLsizeiptr patchBytes() const {
        return 16*(columns(0)*rows(0)+columns(1)*rows(1));
    }
    GLsizeiptr texelBytes() const { return 16*width*height; }
};

// Compile DIS_STAGE 0 (patch search), 1 (gray-texel validation), and 2 (local support).
// baseline is the fixed A output. Bind distinct buffers and a linear clamp sampler.
// MIP4 frames are at LOD 0; dimensions must also fit an 8x8 patch at half size.
inline void dispatch(const Layout& layout, const std::array<GLuint,3>& programs,
                     GLuint previous, GLuint current, GLuint linearSampler, GLuint params,
                     GLuint baseline, GLuint patches, GLuint candidates, GLuint scene, bool seedWithG) {
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D,previous);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D,current);
    glBindSampler(0,linearSampler);
    glBindSampler(1,linearSampler);
    glBindBufferBase(GL_UNIFORM_BUFFER,0,params);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,baseline);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,patches);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,candidates);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,scene);

    const auto launch = [](GLuint width, GLuint height) {
        glDispatchCompute((width+7)/8,(height+7)/8,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    };
    glUseProgram(programs[0]);
    glUniform1i(1,seedWithG);
    for (GLint level=1; level>=0; --level) {
        glUniform1i(0,level);
        launch(layout.columns(level),layout.rows(level));
    }
    for (GLuint stage=1; stage<=2; ++stage) {
        glUseProgram(programs[stage]);
        launch(layout.width,layout.height);
    }
}

} // namespace pass1_dis_scene
