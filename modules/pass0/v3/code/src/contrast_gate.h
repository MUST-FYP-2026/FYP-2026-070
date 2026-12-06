#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// Only a sufficient acceptance proof, never an approximate standard deviation.
// For any two values separated by d, sum((x-mean)^2) >= d*d/2.
// Thus stddev >= d/sqrt(2*N). A 2x safety margin avoids a floating-point
// threshold-boundary shortcut; uncertain/flat cases use the original routine.
inline bool g_has_contrast(const cv::Mat& a,double threshold,const cv::Mat& mask=cv::Mat(),const std::vector<cv::Point>* points=nullptr){
    size_t n=points?points->size():a.total();
    if(n&&(mask.empty()||points)){
        double margin=2*threshold*std::sqrt(2.*n),lo=INFINITY,hi=-INFINITY;
        size_t count=std::min(size_t(32),n);
        for(size_t k=0;k<count;++k){size_t index=k*n/count;auto p=points?(*points)[index]:cv::Point(int(index%a.cols),int(index/a.cols));
            double v=a.at<float>(p);lo=std::min(lo,v);hi=std::max(hi,v);
            if(hi-lo>margin)return true;
        }
    }
    cv::Scalar mean,sd;cv::meanStdDev(a,mean,sd,mask);return sd[0]>=threshold;
}

inline bool g_valid_float_input(const cv::Mat& a){
    for(int y=0;y<a.rows;++y){const float* row=a.ptr<float>(y);int x=0;
#if defined(__aarch64__)
        for(;x+4<=a.cols;x+=4){auto v=vld1q_f32(row+x);auto ok=vandq_u32(vcgeq_f32(v,vdupq_n_f32(-1e-6f)),vcleq_f32(v,vdupq_n_f32(1.000001f)));
            if(vminvq_u32(ok)!=UINT32_MAX)return false;
        }
#endif
        for(;x<a.cols;++x){float v=row[x];if(!std::isfinite(v)||v<-1e-6||v>1+1e-6)return false;}
    }return true;
}
