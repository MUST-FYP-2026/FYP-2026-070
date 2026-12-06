#pragma once

#include <GLES3/gl31.h>
#include <cstdint>

namespace pass1_forward_mip4 {

struct Params {
    std::int32_t width, height, hasGlobal, unused;
    float transformX[4], transformY[4];
};
static_assert(sizeof(Params) == 48, "Pass 1 forward std140 params");

struct Texel {
    float flowX, flowY, confidence;
    std::uint32_t flags;

    bool matched() const { return (flags & 4u) != 0; }
    bool neighborSupported() const { return (flags & 8u) != 0; }
    bool boundaryConflict() const { return (flags & 16u) != 0; }
    // 0 unknown, 1 G-compatible, 2 original-position-compatible, 3 local candidate.
    std::uint32_t mode() const { return flags & 3u; }
};
static_assert(sizeof(Texel) == 16, "Pass 1 forward std430 texel");

// Input textures contain MIP4 at LOD 0, uploaded in top-first row order.
// Transform and flow both use that same grid (+y down), with integer texel centers.
// Bind an output buffer of width*height*sizeof(Texel) bytes for Pass 2 to read.
inline void dispatch(GLuint program, GLuint previous, GLuint current, GLuint params,
                     GLuint output, GLuint width, GLuint height) {
    glUseProgram(program);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, previous);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, current);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, params);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, output);
    glDispatchCompute((width+7)/8, (height+7)/8, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

// initial and output are distinct width*height*sizeof(Texel) buffers.
// boundaryProgram is compiled from pass1_forward_boundary_gles.comp.
inline void dispatchWithBoundary(GLuint program, GLuint boundaryProgram, GLuint previous,
                                 GLuint current, GLuint params, GLuint initial, GLuint output,
                                 GLuint width, GLuint height) {
    dispatch(program, previous, current, params, initial, width, height);
    glUseProgram(boundaryProgram);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, output);
    glDispatchCompute((width+7)/8, (height+7)/8, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

} // namespace pass1_forward_mip4
