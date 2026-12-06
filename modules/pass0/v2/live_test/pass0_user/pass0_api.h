#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
// Implement these exports in libpass0_user.so (Android arm64-v8a).
// This ABI is compatible with the existing libfourier_ncc.so.
// Input: complete mip4, top-down gray8, row stride in bytes.
// Return 0: first frame primed, 1: row-major prev->curr affine matrix written,
// negative: error. Translation is in mip4 pixels. Do not retain input pointer.
typedef struct FourierNccStream FourierNccStream;
FourierNccStream* fourier_ncc_create(void);
void fourier_ncc_destroy(FourierNccStream*);
void fourier_ncc_reset(FourierNccStream*);
int fourier_ncc_push_u8(FourierNccStream*,const unsigned char*,size_t,int,int,double[6]);
#ifdef __cplusplus
}
#endif
