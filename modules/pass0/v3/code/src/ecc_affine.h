#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <vector>

// Affine-only specialization of OpenCV's Enhanced Correlation Coefficient
// optimizer. Same 50 / 1e-5 stopping rule and softened two-sided masks.
// Cache frame-level preprocessing across seeds; form J only on valid pixels.
// Algorithm reference: OpenCV modules/video/src/ecc.cpp, Apache-2.0/BSD
// notices retained in licenses/OpenCV_LICENSE (see source distribution).
struct EccAffineWorkspace {
    cv::Mat image,templ,gx,gy,mask,packed;
    EccAffineWorkspace(const cv::Mat& a,const cv::Mat& b,const cv::Mat& m){
        cv::GaussianBlur(a,templ,{3,3},0,0);cv::GaussianBlur(b,image,{3,3},0,0);
        cv::Matx13f dx(-.5f,0,.5f);
        cv::filter2D(image,gx,-1,dx);cv::filter2D(image,gy,-1,dx.t());
#ifdef G_PACKED_ECC
        cv::merge(std::vector<cv::Mat>{image,gx,gy},packed);
#endif
        cv::Mat mf;cv::threshold(m,mask,0,1,cv::THRESH_BINARY);
        mask.convertTo(mf,CV_32F);cv::GaussianBlur(mf,mf,{3,3},0,0);
        mf*=.5/.95;mf.convertTo(mask,CV_8U);
    }
    double refine(cv::Mat& map)const{
        cv::Mat iw,xw,yw,mw,im,tz;
        cv::Mat h(6,6,CV_32F),ip(6,1,CV_32F),tp(6,1,CV_32F),ep(6,1,CV_32F);
        double rho=-1,last=-1e-5;
        for(int it=1;it<=50&&std::abs(rho-last)>=1e-5;++it){
#ifdef G_PACKED_ECC
            cv::Mat pw;cv::warpAffine(packed,pw,map,templ.size(),cv::INTER_LINEAR|cv::WARP_INVERSE_MAP);
            cv::extractChannel(pw,iw,0);cv::extractChannel(pw,xw,1);cv::extractChannel(pw,yw,2);
#else
            cv::warpAffine(image,iw,map,templ.size(),cv::INTER_LINEAR|cv::WARP_INVERSE_MAP);
            cv::warpAffine(gx,xw,map,templ.size(),cv::INTER_LINEAR|cv::WARP_INVERSE_MAP);
            cv::warpAffine(gy,yw,map,templ.size(),cv::INTER_LINEAR|cv::WARP_INVERSE_MAP);
#endif
            cv::warpAffine(mask,mw,map,templ.size(),cv::INTER_NEAREST|cv::WARP_INVERSE_MAP);
            cv::bitwise_and(mask,mw,mw);
            cv::Scalar am,asd,bm,bsd;
            cv::meanStdDev(templ,am,asd,mw);cv::meanStdDev(iw,bm,bsd,mw);
            int n=cv::countNonZero(mw);
            if(n==0)CV_Error(cv::Error::StsNoConv,"ECC empty support");
            cv::Mat j(6,n,CV_32F),av(1,n,CV_32F),bv(1,n,CV_32F);
            int k=0;
            for(int y=0;y<templ.rows;++y)for(int x=0;x<templ.cols;++x)if(mw.at<unsigned char>(y,x)){
                float vx=xw.at<float>(y,x),vy=yw.at<float>(y,x);
                j.at<float>(0,k)=vx*x;j.at<float>(1,k)=vy*x;
                j.at<float>(2,k)=vx*y;j.at<float>(3,k)=vy*y;
                j.at<float>(4,k)=vx;j.at<float>(5,k)=vy;
                av.at<float>(0,k)=templ.at<float>(y,x)-float(am[0]);
                bv.at<float>(0,k)=iw.at<float>(y,x)-float(bm[0]);++k;
            }
            for(int r=0;r<6;++r){
                h.at<float>(r,r)=float(std::pow(cv::norm(j.row(r)),2));
                for(int c=r+1;c<6;++c)h.at<float>(r,c)=h.at<float>(c,r)=float(j.row(r).dot(j.row(c)));
                ip.at<float>(r)=float(j.row(r).dot(bv));tp.at<float>(r)=float(j.row(r).dot(av));
            }
            cv::Mat hi=h.inv(),iph=hi*ip;
            double corr=av.dot(bv),bn=std::sqrt(n*bsd[0]*bsd[0]),an=std::sqrt(n*asd[0]*asd[0]);
            last=rho;rho=corr/(an*bn);
            if(!std::isfinite(rho))CV_Error(cv::Error::StsNoConv,"ECC non-finite correlation");
            double den=corr-tp.dot(iph);
            if(den<=0)CV_Error(cv::Error::StsNoConv,"ECC correlation decreasing");
            double lambda=(bn*bn-ip.dot(iph))/den;
            cv::Mat error=lambda*av-bv;
            for(int r=0;r<6;++r)ep.at<float>(r)=float(j.row(r).dot(error));
            cv::Mat dp=hi*ep;
            for(int r=0;r<6;++r)map.at<float>(r%2,r/2)+=dp.at<float>(r);
        }
        return rho;
    }
};
