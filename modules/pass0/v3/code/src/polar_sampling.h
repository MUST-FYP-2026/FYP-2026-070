#pragma once
#include <opencv2/core.hpp>
#include <array>
#include <vector>

// Direct sampling of the conjugate-symmetric real FFT magnitude. The plan is
// geometry-only: no frame pixels or estimated motion are cached. This avoids
// rebuilding a shifted full square spectrum before a small polar remap.
struct HalfSpectrumSampler {
    struct Sample { std::array<int,4> index; std::array<float,4> weight; };
    cv::Size shape;
    std::vector<Sample> samples;
    HalfSpectrumSampler()=default;
    HalfSpectrumSampler(int side,const cv::Mat& x,const cv::Mat& y):shape(x.size()){
        auto index=[&](int row,int col){
            if(row<0||col<0||row>=side||col>=side)return -1;
            int yy=(row+(side+1)/2)%side,xx=(col+(side+1)/2)%side;
            if(xx>side/2){xx=side-xx;yy=(side-yy)%side;}
            return yy*(side/2+1)+xx;
        };
        samples.reserve(x.total());
        for(int row=0;row<x.rows;++row)for(int col=0;col<x.cols;++col){
            int qx=cvRound(x.at<float>(row,col)*32),qy=cvRound(y.at<float>(row,col)*32);
            int ix=qx>>5,iy=qy>>5;float fx=(qx&31)*(1.f/32),fy=(qy&31)*(1.f/32);
            samples.push_back({{index(iy,ix),index(iy,ix+1),index(iy+1,ix),index(iy+1,ix+1)},
                {(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy}});
        }
    }
    void sample(const cv::Mat& half,cv::Mat& out)const{
        CV_Assert(half.type()==CV_32F&&half.isContinuous());out.create(shape,CV_32F);
        const float* input=half.ptr<float>();float* output=out.ptr<float>();
        for(size_t i=0;i<samples.size();++i){auto& s=samples[i];
            auto v=[&](int k){return s.index[k]<0?0.f:input[s.index[k]];};
            output[i]=((v(0)*s.weight[0]+v(1)*s.weight[1])+v(2)*s.weight[2])+v(3)*s.weight[3];
        }
    }
};
