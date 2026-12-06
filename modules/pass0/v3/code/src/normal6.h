#pragma once
#include <opencv2/core.hpp>
#if defined(__aarch64__)
#include <arm_neon.h>
// Two dot products share the left row. Preserve OpenCV 4.13 ARM64's four
// accumulators, FMA order, horizontal reduction and double scalar remainder.
static inline void g_dot_pair(const float* a,const float* b,const float* c,int n,double& ab,double& ac){
    float32x4_t s[4]={},t[4]={};int i=0,end=n&-4;
    for(;i+16<=end;i+=16)for(int q=0;q<4;++q){auto x=vld1q_f32(a+i+4*q);s[q]=vfmaq_f32(s[q],x,vld1q_f32(b+i+4*q));t[q]=vfmaq_f32(t[q],x,vld1q_f32(c+i+4*q));}
    auto bs=vaddq_f32(s[0],vaddq_f32(vaddq_f32(s[1],s[2]),s[3]));
    auto cs=vaddq_f32(t[0],vaddq_f32(vaddq_f32(t[1],t[2]),t[3]));
    for(;i+4<=end;i+=4){auto x=vld1q_f32(a+i);bs=vfmaq_f32(bs,x,vld1q_f32(b+i));cs=vfmaq_f32(cs,x,vld1q_f32(c+i));}
    double tb=0,tc=0;for(;i<n;++i){tb+=double(a[i])*b[i];tc+=double(a[i])*c[i];}
    ab=double(vaddvq_f32(bs))+tb;ac=double(vaddvq_f32(cs))+tc;
}
#endif
static inline void g_normal6(const cv::Mat& jac,const cv::Mat& error,cv::Matx<double,6,6>& h,cv::Vec<double,6>& rhs){
#if defined(__aarch64__)
    if(jac.cols<=8192){
        const float* row[7];for(int i=0;i<6;++i)row[i]=jac.ptr<float>(i);row[6]=error.ptr<float>();
        for(int r=0;r<6;++r)for(int c=r;c<7;c+=2){
            double v0,v1;g_dot_pair(row[r],row[c],row[std::min(c+1,6)],jac.cols,v0,v1);
            if(c==6)rhs[r]=v0;else h(r,c)=h(c,r)=v0;
            if(c+1==6)rhs[r]=v1;else if(c+1<6)h(r,c+1)=h(c+1,r)=v1;
        }return;
    }
#endif
    for(int r=0;r<6;++r){rhs[r]=jac.row(r).dot(error);for(int c=r;c<6;++c)h(r,c)=h(c,r)=jac.row(r).dot(jac.row(c));}
}
