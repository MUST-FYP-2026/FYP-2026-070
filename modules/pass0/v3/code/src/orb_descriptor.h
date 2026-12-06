#pragma once
#include <opencv2/core.hpp>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
// ORB WTA_K=2: four rotated sampling coordinates at a time. No orientation
// quantization or changed BRIEF pattern. The scalar path is the same contract.
static inline void g_orb_descriptor4(const unsigned char* center,int step,const cv::Point* pattern,float a,float b,unsigned char* desc,int dsize){
    for(int i=0;i<dsize;++i,pattern+=16){
        unsigned char samples[16];
#if defined(__aarch64__)
        const auto va=vdupq_n_f32(a),vb=vdupq_n_f32(b);const auto vs=vdupq_n_s32(step);
        for(int k=0;k<16;k+=4){
            auto p=vld2q_s32(reinterpret_cast<const int32_t*>(pattern+k));auto px=vcvtq_f32_s32(p.val[0]),py=vcvtq_f32_s32(p.val[1]);
            // Match this NDK's scalar ORB expression: rounded py*b / py*a,
            // then one fused px*a - py*b / px*b + py*a operation.
            auto x=vfmaq_f32(vnegq_f32(vmulq_f32(py,vb)),px,va);auto y=vfmaq_f32(vmulq_f32(py,va),px,vb);
            auto ix=vcvtnq_s32_f32(x),iy=vcvtnq_s32_f32(y);alignas(16) int32_t offset[4];vst1q_s32(offset,vaddq_s32(ix,vmulq_s32(iy,vs)));
            for(int j=0;j<4;++j)samples[k+j]=center[offset[j]];
        }
#else
        for(int k=0;k<16;++k){float x=pattern[k].x*a-pattern[k].y*b,y=pattern[k].x*b+pattern[k].y*a;samples[k]=center[cvRound(y)*step+cvRound(x)];}
#endif
        unsigned val=0;for(int bit=0;bit<8;++bit)val|=unsigned(samples[bit*2]<samples[bit*2+1])<<bit;desc[i]=static_cast<unsigned char>(val);
    }
}
