#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <vector>

// Same Shi-Tomasi response, 1% threshold, 3-pixel exclusion and deterministic
// descending (response, raster index) order as the fixed GFTT call. For at most
// 48 accepted points a direct exclusion test avoids hundreds of small grid
// vectors. Pixel-dependent data is overwritten on every find().
struct SparseFeatureWorkspace {
    cv::Mat eigen;
    std::vector<int> candidates;
    void find(const cv::Mat& image,const cv::Mat& mask,std::vector<cv::Point2f>& points){
        cv::cornerMinEigenVal(image,eigen,3,3);
        double maximum=0;cv::minMaxLoc(eigen,nullptr,&maximum,nullptr,nullptr,mask);
        const float threshold=float(maximum*.01);
        candidates.clear();points.clear();points.reserve(48);
        for(int y=1;y<image.rows-1;++y){
            const auto* row=eigen.ptr<float>(y);const auto* prev=eigen.ptr<float>(y-1);const auto* next=eigen.ptr<float>(y+1);const auto* m=mask.ptr<unsigned char>(y);
            for(int x=1;x<image.cols-1;++x){
                float v=row[x];if(!m[x]||!(v>threshold))continue;
                if(v<row[x-1]||v<row[x+1]||v<prev[x-1]||v<prev[x]||v<prev[x+1]||v<next[x-1]||v<next[x]||v<next[x+1])continue;
                candidates.push_back(y*image.cols+x);
            }
        }
        const auto* values=eigen.ptr<float>();
        std::sort(candidates.begin(),candidates.end(),[&](int a,int b){return values[a]>values[b]||(values[a]==values[b]&&a>b);});
        for(int k:candidates){
            int x=k%image.cols,y=k/image.cols;bool allowed=true;
            for(auto p:points){float dx=x-p.x,dy=y-p.y;if(dx*dx+dy*dy<9){allowed=false;break;}}
            if(allowed){points.emplace_back(float(x),float(y));if(points.size()==48)break;}
        }
    }
};
