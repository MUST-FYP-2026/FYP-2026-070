#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FourierNccStream FourierNccStream;

// One context per video stream. The context owns two full mip4 gray frames.
FourierNccStream* fourier_ncc_create(void);
void fourier_ncc_destroy(FourierNccStream* stream);
void fourier_ncc_reset(FourierNccStream* stream);

// Submit only the newest frame. Row stride is in bytes; pixels are [0,1] floats
// or unsigned 8-bit gray. The input may be reused after the call returns.
// Return: 0 = first frame stored (no matrix yet), 1 = matrix written,
//        -1 = invalid arguments/size change, -2 = computation or allocation error.
// On success, out_matrix is row-major prev -> curr in mip4 pixel coordinates.
// Pass a non-null out_matrix on every call. A size change requires reset().
int fourier_ncc_push_f32(FourierNccStream* stream, const float* gray,
                         size_t stride_bytes, int width, int height,
                         double out_matrix[6]);
int fourier_ncc_push_u8(FourierNccStream* stream, const unsigned char* gray,
                        size_t stride_bytes, int width, int height,
                        double out_matrix[6]);

#ifdef __cplusplus
}
#endif
