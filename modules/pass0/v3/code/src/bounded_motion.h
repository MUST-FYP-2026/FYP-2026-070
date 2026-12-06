#pragma once
#include "contrast_gate.h"
#include "sparse_features.h"
#include "condition_certificate.h"
#include "normal6.h"
// 2026-11-16 experimental ECC-free path. No fixture IDs, labels, stored matrices,
// learned weights, or previous-pair output cache participate in inference.

static std::vector<Peak> bounded_phase(GContext& ctx,const Mat& a,const Mat& b,bool window=true,int top=2,const Mat& cached_b=Mat(),Mat* save_b=nullptr){
    G_TIMER(PhaseFFT);
    if(!g_has_contrast(a,1e-7)||(cached_b.empty()&&!g_has_contrast(b,1e-7)))return {};
    cv::Size sz(cv::getOptimalDFTSize(a.cols),cv::getOptimalDFTSize(a.rows));
    // Scratch contains no cached image/result: every used pixel is overwritten.
    // One bounded phase invocation per worker, no recursive phase calls.
    using Scratch=BoundedWorkspace::Scratch;
    auto& workspace=ctx.bounded_workspace[ctx.bounded_pool.current_slot()];
    Scratch* slot=nullptr;for(auto& s:workspace.shapes)if(s.p.size()==sz){slot=&s;break;}
    if(!slot){slot=&workspace.shapes[workspace.next];workspace.next=(workspace.next+1)%workspace.shapes.size();}
    Scratch& scratch=*slot;
    Mat win=window?ctx.window(a.rows,a.cols):Mat::ones(a.size(),CV_32F);
    Mat& fa=scratch.fa;Mat& c=scratch.c;
    auto forward=[&](const Mat& im,Mat& f){
        Mat& p=scratch.p;p.create(sz,CV_32F);p.setTo(0);float mean=float(cv::mean(im)[0]);
        for(int y=0;y<im.rows;++y)for(int x=0;x<im.cols;++x)p.at<float>(y,x)=(im.at<float>(y,x)-mean)*win.at<float>(y,x);
        f.create(sz.height,sz.width/2+1,CV_32FC2);
        pocketfft::r2c<float>({size_t(sz.height),size_t(sz.width)},
            {ptrdiff_t(p.step),sizeof(float)},{ptrdiff_t(f.step),2*sizeof(float)},pocketfft::shape_t{0,1},true,
            p.ptr<float>(),reinterpret_cast<std::complex<float>*>(f.data),1.f,1);
    };
    forward(a,fa);Mat& target=save_b?*save_b:scratch.fb;
    if(cached_b.empty())forward(b,target);const Mat& fb=cached_b.empty()?target:cached_b;cv::mulSpectrums(fb,fa,c,0,true);
    for(int y=0;y<c.rows;++y){int x=0;
#if defined(__aarch64__)
        for(;x+4<=c.cols;x+=4){auto v=vld2q_f32(c.ptr<float>(y)+2*x);auto norm=vmaxq_f32(vsqrtq_f32(vaddq_f32(vmulq_f32(v.val[0],v.val[0]),vmulq_f32(v.val[1],v.val[1]))),vdupq_n_f32(1e-12f));v.val[0]=vdivq_f32(v.val[0],norm);v.val[1]=vdivq_f32(v.val[1],norm);vst2q_f32(c.ptr<float>(y)+2*x,v);}
#endif
        for(;x<c.cols;++x){auto& v=c.at<cv::Vec2f>(y,x);v/=std::max(std::sqrt(v[0]*v[0]+v[1]*v[1]),1e-12f);}}
    Mat& corr=scratch.corr;corr.create(sz,CV_32F);pocketfft::stride_t cs={ptrdiff_t(c.step),2*sizeof(float)};auto* z=reinterpret_cast<std::complex<float>*>(c.data);
    pocketfft::c2c<float>({size_t(c.rows),size_t(c.cols)},cs,cs,{0},false,z,z,1.f/sz.height,1);
    pocketfft::c2r<float>({size_t(sz.height),size_t(sz.width)},cs,{ptrdiff_t(corr.step),sizeof(float)},size_t(1),false,z,corr.ptr<float>(),1.f/sz.width,1);Mat& work=scratch.work;corr.copyTo(work);
    auto sub=[](double l,double v,double r){double d=l-2*v+r;return std::abs(d)>1e-12?clip(.5*(l-r)/d,-.5,.5):0.;};
    std::vector<Peak> peaks;int h=sz.height,w=sz.width;
    for(int k=0;k<top;++k){cv::Point p;double peak;cv::minMaxLoc(work,nullptr,&peak,nullptr,&p);
        double dx=p.x+sub(corr.at<float>(p.y,(p.x+w-1)%w),peak,corr.at<float>(p.y,(p.x+1)%w));
        double dy=p.y+sub(corr.at<float>((p.y+h-1)%h,p.x),peak,corr.at<float>((p.y+1)%h,p.x));
        if(dx>w/2.)dx-=w;if(dy>h/2.)dy-=h;peaks.push_back({dx,dy,peak});
        for(int oy=-3;oy<=3;++oy)for(int ox=-3;ox<=3;++ox)work.at<float>((p.y+oy+h)%h,(p.x+ox+w)%w)=-INFINITY;
    }return peaks;
}

struct BoundedCorrelation{int x,y;double value;};
static Matrix bounded_translation(GContext& ctx,const Mat& a,const Mat& b,Matrix seed,std::vector<BoundedCorrelation>& cache){
    G_TIMER(NCCReduce);
    auto q=[&](int dx,int dy)->double{
        for(auto& entry:cache)if(entry.x==dx&&entry.y==dy)return entry.value;
        double sa=0,sb=0,saa=0,sbb=0,sab=0;int n=0;
#if defined(__aarch64__)
        float32x4_t as=vdupq_n_f32(0),bs=as,aa=as,bb=as,ab=as,ns=as;
        for(int y=std::max(0,-dy);y<std::min(ctx.h,ctx.h-dy);++y){
            const float *ap=a.ptr<float>(y),*bp=b.ptr<float>(y+dy),*ma=ctx.mask_float.ptr<float>(y),*mb=ctx.mask_float.ptr<float>(y+dy);
            int x=std::max(0,-dx),end=std::min(ctx.w,ctx.w-dx);
            for(;x+4<=end;x+=4){auto m=vmulq_f32(vld1q_f32(ma+x),vld1q_f32(mb+x+dx));auto av=vmulq_f32(vld1q_f32(ap+x),m),bv=vmulq_f32(vld1q_f32(bp+x+dx),m);
                as=vaddq_f32(as,av);bs=vaddq_f32(bs,bv);aa=vaddq_f32(aa,vmulq_f32(av,av));bb=vaddq_f32(bb,vmulq_f32(bv,bv));ab=vaddq_f32(ab,vmulq_f32(av,bv));ns=vaddq_f32(ns,m);}
            for(;x<end;++x)if(ma[x]&&mb[x+dx]){double av=ap[x],bv=bp[x+dx];++n;sa+=av;sb+=bv;saa+=av*av;sbb+=bv*bv;sab+=av*bv;}
        }
        sa+=vaddvq_f32(as);sb+=vaddvq_f32(bs);saa+=vaddvq_f32(aa);sbb+=vaddvq_f32(bb);sab+=vaddvq_f32(ab);n+=int(vaddvq_f32(ns));
#else
        for(auto p:ctx.mask_points){int x=p.x+dx,y=p.y+dy;if(x<0||x>=ctx.w||y<0||y>=ctx.h||!ctx.mask.at<unsigned char>(y,x))continue;
            double av=a.at<float>(p),bv=b.at<float>(y,x);++n;sa+=av;sb+=bv;saa+=av*av;sbb+=bv*bv;sab+=av*bv;}
#endif
        if(n<std::max(80.,.2*ctx.mask_count))return -INFINITY;
        double va=saa-sa*sa/n,vb=sbb-sb*sb/n;if(va/n<=.0004||vb/n<=.0004)return -INFINITY;
        double result=(sab-sa*sb/n)/std::max(std::sqrt(va*vb),1e-9);cache.push_back({dx,dy,result});return result;
    };
    int cx=int(std::round(seed(0,2))),cy=int(std::round(seed(1,2))),bx=cx,by=cy;double best=-INFINITY;
    for(int y=cy-1;y<=cy+1;++y)for(int x=cx-1;x<=cx+1;++x){double v=q(x,y);if(v>best){best=v;bx=x;by=y;}}
    if(!std::isfinite(best))return seed;
    auto sub=[&](double l,double r){double d=l-2*best+r;return std::isfinite(d)&&std::abs(d)>1e-9?clip(.5*(l-r)/d,-.5,.5):0.;};
    return Matrix(1,0,bx+sub(q(bx-1,by),q(bx+1,by)),0,1,by+sub(q(bx,by-1),q(bx,by+1)));
}

struct BoundedTracker{
    SparseFeatureWorkspace feature_workspace;
    std::vector<Mat> ap,bp;std::vector<cv::Point2f> points;Mat mask,au,bu,er;
    // Context-owned scratch, indexed by task rather than the worker that claims
    // it. Every active item is overwritten. No previous-frame motion reuse.
    struct TrackScratch{std::vector<cv::Point2f> ps,qs,bs,rq,rb;std::vector<unsigned char> os,bos,ros;std::vector<float> es;std::vector<size_t> reverse_ids;size_t reverse_count=0;};
    std::array<TrackScratch,G_BOUNDED_WORKERS> jobs;
    std::vector<cv::Point2f> q,back;std::vector<unsigned char> ok,bo;std::vector<float> err;
    size_t forward_total=0,reverse_total=0;
    std::array<double,3> preparation{};
    BoundedTracker(const Mat& a,const Mat& b,const Mat& m){reset(a,b,m);}
    void reset(const Mat& a,const Mat& b,const Mat& m){
        auto t=Clock::now();preparation.fill(0.);
        forward_total=reverse_total=0;
        mask=m;points.clear();a.convertTo(au,CV_8U,255);b.convertTo(bu,CV_8U,255);cv::erode(m,er,Mat::ones(3,3,CV_8U));
        preparation[0]=ms(t);t=Clock::now();
        feature_workspace.find(au,er,points);
        preparation[1]=ms(t);t=Clock::now();
        if(points.size()<6)return;
        cv::buildOpticalFlowPyramid(au,ap,{9,9},2,true);cv::buildOpticalFlowPyramid(bu,bp,{9,9},2,true);
        preparation[2]=ms(t);
    }
    std::vector<Matrix> run(const Matrix& seed,WorkerPool* pool=nullptr){
        if(points.size()<6)return {};
        forward_total+=points.size();
        q.clear();q.reserve(points.size());back=points;
        for(auto p:points)q.emplace_back(float(seed(0,0)*p.x+seed(0,1)*p.y+seed(0,2)),float(seed(1,0)*p.x+seed(1,1)*p.y+seed(1,2)));
        if(pool){
            ok.resize(points.size());bo.resize(points.size());
            // One batch per actual worker. In a one-worker context, four
            // sequential batches repeated LK's setup without adding parallelism.
            const size_t batches=
#ifdef G_RECOVERY_ONLY_WORKERS
                1;
#else
                std::min(pool->worker_count(),jobs.size());
#endif
            pool->run(batches,[&](size_t job){size_t lo=points.size()*job/batches,hi=points.size()*(job+1)/batches;
                auto& scratch=jobs[job];auto& ps=scratch.ps;auto& qs=scratch.qs;auto& bs=scratch.bs;auto& os=scratch.os;auto& bos=scratch.bos;auto& es=scratch.es;
                ps.assign(points.begin()+lo,points.begin()+hi);qs.assign(q.begin()+lo,q.begin()+hi);bs=ps;
                scratch.reverse_count=qs.size();
                cv::calcOpticalFlowPyrLK(ap,bp,ps,qs,os,es,{9,9},2,{cv::TermCriteria::COUNT|cv::TermCriteria::EPS,15,.01},cv::OPTFLOW_USE_INITIAL_FLOW);
#ifdef G_FILTER_REVERSE
                // These points fail the existing final eligibility predicate
                // regardless of the reverse result. Do not spend LK work on them.
                auto& ids=scratch.reverse_ids;ids.clear();
                for(size_t j=0;j<qs.size();++j){auto t=qs[j];if(os[j]&&std::isfinite(t.x)&&std::isfinite(t.y)&&t.x>=1&&t.y>=1&&t.x<mask.cols-2&&t.y<mask.rows-2&&mask.at<unsigned char>(cvRound(t.y),cvRound(t.x)))ids.push_back(j);}
                if(ids.size()!=qs.size()){
                    scratch.reverse_count=ids.size();
                    auto& rq=scratch.rq;auto& rb=scratch.rb;rq.clear();rb.clear();rq.reserve(ids.size());rb.reserve(ids.size());bos.assign(qs.size(),0);
                    for(auto j:ids){rq.push_back(qs[j]);rb.push_back(ps[j]);}
                    if(!ids.empty()){
                        cv::calcOpticalFlowPyrLK(bp,ap,rq,rb,scratch.ros,es,{9,9},2,{cv::TermCriteria::COUNT|cv::TermCriteria::EPS,12,.01},cv::OPTFLOW_USE_INITIAL_FLOW);
                        for(size_t j=0;j<ids.size();++j){bs[ids[j]]=rb[j];bos[ids[j]]=scratch.ros[j];}
                    }
                }else
#endif
                cv::calcOpticalFlowPyrLK(bp,ap,qs,bs,bos,es,{9,9},2,{cv::TermCriteria::COUNT|cv::TermCriteria::EPS,12,.01},cv::OPTFLOW_USE_INITIAL_FLOW);
                std::copy(qs.begin(),qs.end(),q.begin()+lo);std::copy(bs.begin(),bs.end(),back.begin()+lo);std::copy(os.begin(),os.end(),ok.begin()+lo);std::copy(bos.begin(),bos.end(),bo.begin()+lo);
            });
            for(size_t j=0;j<batches;++j)reverse_total+=jobs[j].reverse_count;
        }else{
            reverse_total+=points.size();
            cv::calcOpticalFlowPyrLK(ap,bp,points,q,ok,err,{9,9},2,{cv::TermCriteria::COUNT|cv::TermCriteria::EPS,15,.01},cv::OPTFLOW_USE_INITIAL_FLOW);
            cv::calcOpticalFlowPyrLK(bp,ap,q,back,bo,err,{9,9},2,{cv::TermCriteria::COUNT|cv::TermCriteria::EPS,12,.01},cv::OPTFLOW_USE_INITIAL_FLOW);
        }
        std::vector<cv::Point2f> pgood,qgood;
        for(size_t i=0;i<points.size();++i)if(ok[i]&&bo[i]&&cv::norm(back[i]-points[i])<.8){
            auto t=q[i];if(!std::isfinite(t.x)||!std::isfinite(t.y)||t.x<1||t.y<1||t.x>=mask.cols-2||t.y>=mask.rows-2)continue;
            if(!mask.at<unsigned char>(cvRound(t.y),cvRound(t.x)))continue;pgood.push_back(points[i]);qgood.push_back(t);
        }
        if(pgood.size()<6)return {};
        std::vector<Matrix> models;Mat inliers;
        for(int partial=0;partial<2;++partial){
            Mat g=partial?cv::estimateAffinePartial2D(pgood,qgood,inliers,cv::RANSAC,.7,256,.99,5):cv::estimateAffine2D(pgood,qgood,inliers,cv::RANSAC,.7,256,.99,5);
            if(!g.empty()){auto v=matrix(g);if(plausible(v))models.push_back(v);else models.push_back(Matrix::all(NAN));}
            else models.push_back(Matrix::all(NAN));
        }return models;
    }
};

struct BoundedRefiner{
    Mat a,b,gx,gy,mask,packed;std::vector<cv::Point> points;
    explicit BoundedRefiner(const Mat& src,const Mat& target,const Mat& m):mask(m){
        cv::GaussianBlur(src,a,{3,3},0);cv::GaussianBlur(target,b,{3,3},0);
        cv::Sobel(b,gx,CV_32F,1,0,3,1./8);cv::Sobel(b,gy,CV_32F,0,1,3,1./8);cv::findNonZero(m,points);
        // Distributed gradient sampling, never a global top-gradient selection:
        // every supported 2x2 tile retains its strongest source gradient.
        if(points.size()>800){
            int tile=std::max(2,int(std::ceil(std::sqrt(double(points.size())/512.))));
            Mat ax,ay;cv::Sobel(a,ax,CV_32F,1,0,3,1./8);cv::Sobel(a,ay,CV_32F,0,1,3,1./8);
            points.clear();for(int y=0;y<a.rows;y+=tile)for(int x=0;x<a.cols;x+=tile){
                float best=-1;cv::Point p(-1,-1);
                for(int yy=y;yy<std::min(y+tile,a.rows);++yy)for(int xx=x;xx<std::min(x+tile,a.cols);++xx)if(m.at<unsigned char>(yy,xx)){
                    float dx=ax.at<float>(yy,xx),dy=ay.at<float>(yy,xx),v=dx*dx+dy*dy;if(v>best){best=v;p={xx,yy};}}
                if(p.x>=0)points.push_back(p);
            }
        }
        cv::merge(std::vector<Mat>{b,gx,gy},packed);
    }
    Matrix run(Matrix g,int iterations=12,bool robust_gain=true)const{
        double cx=(a.cols-1)/2.,cy=(a.rows-1)/2.,sx=a.cols*.5,sy=a.rows*.5;
        Mat warped,wm,jac,error;std::array<Mat,6> jac_rows;int jac_columns=-1;std::vector<int> valid;valid.reserve(points.size());
        int cols=std::min(int(points.size()),4096),rows=cols?(int(points.size())+cols-1)/cols:0;
        if(!cols)return g;
        Mat mx(rows,cols,CV_32F,cv::Scalar(-1)),my(rows,cols,CV_32F,cv::Scalar(-1));
        std::vector<unsigned char> inside(points.size());
        for(int it=0;it<iterations;++it){
            for(size_t k=0;k<points.size();++k){auto p=points[k];double x=g(0,0)*p.x+g(0,1)*p.y+g(0,2),y=g(1,0)*p.x+g(1,1)*p.y+g(1,2);
                mx.ptr<float>()[k]=float(x);my.ptr<float>()[k]=float(y);inside[k]=x>=1&&x<a.cols-2&&y>=1&&y<a.rows-2;}
            // Exact bilinear coordinates avoid the 1/32-pixel remap table
            // causing alternating small updates and exhausting the iteration cap.
            warped.create(rows,cols,CV_32FC3);wm.create(rows,cols,CV_8U);
            for(size_t k=0;k<points.size();++k){
                wm.ptr<unsigned char>()[k]=0;if(!inside[k])continue;
                float x=mx.ptr<float>()[k],y=my.ptr<float>()[k];int ix=int(x),iy=int(y);float fx=x-ix,fy=y-iy;
                wm.ptr<unsigned char>()[k]=mask.at<unsigned char>(cvRound(y),cvRound(x));
                auto v00=packed.at<cv::Vec3f>(iy,ix),v10=packed.at<cv::Vec3f>(iy,ix+1),v01=packed.at<cv::Vec3f>(iy+1,ix),v11=packed.at<cv::Vec3f>(iy+1,ix+1);
                warped.ptr<cv::Vec3f>()[k]=(v00*(1-fx)+v10*fx)*(1-fy)+(v01*(1-fx)+v11*fx)*fy;
            }
            double sa=0,sb=0,sbb=0,sab=0;valid.clear();
            for(size_t k=0;k<points.size();++k){if(!inside[k]||!wm.ptr<unsigned char>()[k])continue;
                double av=a.at<float>(points[k]),bv=warped.ptr<cv::Vec3f>()[k][0];sa+=av;sb+=bv;sbb+=bv*bv;sab+=av*bv;valid.push_back(int(k));}
            int n=int(valid.size());if(n<80)break;
            double ma=sa/n,mb=sb/n,gain=clip((sab-sa*sb/n)/std::max(sbb-sb*sb/n,1e-7),.5,2.);
            if(robust_gain)for(int inner=0;inner<2;++inner){
                double sw=0,wa=0,wb=0,wbb=0,wab=0;
                for(int k:valid){double av=a.at<float>(points[k]),bv=warped.ptr<cv::Vec3f>()[k][0],e=gain*(bv-mb)-(av-ma),weight=std::abs(e)>.025?.025/std::abs(e):1.;
                    sw+=weight;wa+=weight*av;wb+=weight*bv;wbb+=weight*bv*bv;wab+=weight*av*bv;}
                ma=wa/sw;mb=wb/sw;gain=clip((wab-wa*wb/sw)/std::max(wbb-wb*wb/sw,1e-7),.5,2.);
            }
            cv::Matx<double,6,6> h;cv::Vec<double,6> rhs;jac.create(6,n,CV_32F);error.create(1,n,CV_32F);
            if(n!=jac_columns){for(int r=0;r<6;++r)jac_rows[r]=Mat(1,n,CV_32F,jac.ptr<float>(r));jac_columns=n;}
            for(int i=0;i<n;++i){int k=valid[i];auto p=points[k];auto value=warped.ptr<cv::Vec3f>()[k];
                double ex=(p.x-cx)/sx,ey=(p.y-cy)/sy,e=gain*(value[0]-mb)-(a.at<float>(p)-ma),threshold=robust_gain?.025:.04,weight=std::abs(e)>threshold?std::sqrt(threshold/std::abs(e)):1.;
                double vx=value[1]*gain*weight,vy=value[2]*gain*weight;
                jac.at<float>(0,i)=float(vx*ex);jac.at<float>(1,i)=float(vx*ey);jac.at<float>(2,i)=float(vx);
                jac.at<float>(3,i)=float(vy*ex);jac.at<float>(4,i)=float(vy*ey);jac.at<float>(5,i)=float(vy);error.at<float>(i)=float(e*weight);
            }
#ifdef G_NORMAL_PAIR
            g_normal6(jac,error,h,rhs);
#else
            for(int r=0;r<6;++r){rhs[r]=jac_rows[r].dot(error);for(int c=r;c<6;++c)h(r,c)=h(c,r)=jac_rows[r].dot(jac_rows[c]);}
#endif
#ifdef G_CONDITION_CERTIFICATE
            if(!g_condition_certified(h.val))
#endif
            {cv::SVD svd(Mat(h),cv::SVD::NO_UV);if(svd.w.at<double>(5)<=svd.w.at<double>(0)*1e-6)break;}
            for(int i=0;i<6;++i)h(i,i)+=1e-6;
            cv::Vec<double,6> dp=h.solve(rhs,cv::DECOMP_CHOLESKY);double length=cv::norm(dp,cv::NORM_INF);
            if(!std::isfinite(length)||length>8)break;dp*=std::min(1.,3/std::max(length,1e-9));
            Matrix delta(dp[0]/sx,dp[1]/sy,dp[2]-dp[0]*cx/sx-dp[1]*cy/sy,dp[3]/sx,dp[4]/sy,dp[5]-dp[3]*cx/sx-dp[4]*cy/sy);
            Matrix next=g-delta;if(!plausible(next))break;g=next;if(cv::norm(dp,cv::NORM_INF)<.02)break;
        }return g;
    }
};
// Independent geometric rescue only when the fast global hypotheses are weak.
// Binary descriptors tolerate rotation better than translation-initialized LK;
// they are proposals, never accepted without the original photometric checks.
static std::vector<Matrix> bounded_descriptor_rescue(const Mat& a,const Mat& b,const Mat& mask,WorkerPool& pool){
    Mat au(a.size(),CV_8U),bu(b.size(),CV_8U),d0,d1;
    for(int y=0;y<a.rows;++y)for(int x=0;x<a.cols;++x){au.at<unsigned char>(y,x)=static_cast<unsigned char>(clip(a.at<float>(y,x)*255,0,255));bu.at<unsigned char>(y,x)=static_cast<unsigned char>(clip(b.at<float>(y,x)*255,0,255));}
    std::vector<cv::KeyPoint> k0,k1;
    auto detect=[&](size_t side){
        auto orb=cv::ORB::create(160,1.2f,1,5,0,2,cv::ORB::HARRIS_SCORE,15,5);
        if(side)orb->detectAndCompute(bu,mask,k1,d1);else orb->detectAndCompute(au,mask,k0,d0);
    };
    pool.run(2,detect);
    if(d0.rows<6||d1.rows<6)return {};
    std::vector<std::vector<cv::DMatch>> matches;cv::BFMatcher(cv::NORM_HAMMING).knnMatch(d0,d1,matches,2);
    std::vector<cv::Point2f> p,q;for(auto& m:matches)if(m.size()==2&&m[0].distance<.8*m[1].distance){p.push_back(k0[m[0].queryIdx].pt);q.push_back(k1[m[0].trainIdx].pt);}
    if(p.size()<6)return {};
    Mat inliers,g=cv::estimateAffine2D(p,q,inliers,cv::RANSAC,1.,256,.99,5);
    if(g.empty())return {};auto model=matrix(g);return plausible(model)?std::vector<Matrix>{model}:std::vector<Matrix>{};
}
static Matrix bounded_refine(const Mat& a,const Mat& b,const Mat& m,Matrix g,bool coarse,int fine_iterations){
    if(!coarse)return BoundedRefiner(a,b,m).run(g,fine_iterations);
    cv::Size small(std::max(16,a.cols/2),std::max(16,a.rows/2));double sx=double(small.width)/a.cols,sy=double(small.height)/a.rows;
    cv::Matx33d t(sx,0,(sx-1)/2,0,sy,(sy-1)/2,0,0,1),gg(g(0,0),g(0,1),g(0,2),g(1,0),g(1,1),g(1,2),0,0,1);
    auto gc=t*gg*t.inv();Matrix seed(gc(0,0),gc(0,1),gc(0,2),gc(1,0),gc(1,1),gc(1,2));Mat ac,bc,mc;
    cv::resize(a,ac,small,0,0,cv::INTER_AREA);cv::resize(b,bc,small,0,0,cv::INTER_AREA);cv::resize(m,mc,small,0,0,cv::INTER_NEAREST);
    seed=BoundedRefiner(ac,bc,mc).run(seed,12,false);gg=cv::Matx33d(seed(0,0),seed(0,1),seed(0,2),seed(1,0),seed(1,1),seed(1,2),0,0,1);
    gg=t.inv()*gg*t;seed=Matrix(gg(0,0),gg(0,1),gg(0,2),gg(1,0),gg(1,1),gg(1,2));
    return BoundedRefiner(a,b,m).run(seed,fine_iterations);
}
static double corner_jump(const Matrix& a,const Matrix& b,int w,int h){
    double d=0;Matrix delta=a-b;for(int y:{0,h-1})for(int x:{0,w-1})d=std::max(d,std::hypot(delta(0,0)*x+delta(0,1)*y+delta(0,2),delta(1,0)*x+delta(1,1)*y+delta(1,2)));return d;
}
static double bounded_compensated_mard(GContext& ctx,const Mat& a,const Mat& b,const Matrix& g){
    std::vector<std::array<double,2>> values;
    for(auto p:ctx.mask_points){double tx=g(0,0)*p.x+g(0,1)*p.y+g(0,2),ty=g(1,0)*p.x+g(1,1)*p.y+g(1,2);
        if(tx<1||tx>=ctx.w-2||ty<1||ty>=ctx.h-2||!ctx.mask.at<unsigned char>(cvRound(ty),cvRound(tx)))continue;
        int x=int(tx),y=int(ty);double fx=tx-x,fy=ty-y;
        double bv=(b.at<float>(y,x)*(1-fx)+b.at<float>(y,x+1)*fx)*(1-fy)+(b.at<float>(y+1,x)*(1-fx)+b.at<float>(y+1,x+1)*fx)*fy;
        values.push_back({a.at<float>(p),bv});
    }if(values.size()<80)return 1.;
    double gain=1,offset=0;
    for(int i=0;i<3;++i){double sw=0,sa=0,sb=0,sbb=0,sab=0;for(auto v:values){double e=gain*v[1]+offset-v[0],weight=i?std::min(1.,.025/std::max(std::abs(e),1e-9)):1.;sw+=weight;sa+=weight*v[0];sb+=weight*v[1];sbb+=weight*v[1]*v[1];sab+=weight*v[0]*v[1];}
        gain=clip((sab-sa*sb/sw)/std::max(sbb-sb*sb/sw,1e-7),.5,2.);offset=(sa-gain*sb)/sw;
    }double sum=0;for(auto v:values)sum+=1-std::exp(-std::abs(gain*v[1]+offset-v[0])/.06);return sum/values.size();
}

extern "C" int g_bounded_stage_times(const GContext* c,double out[3]){
    if(!c||!out||!c->bounded)return -1;std::copy(c->bounded_times.begin(),c->bounded_times.end(),out);return 0;
}
extern "C" int g_bounded_detail_times(const GContext* c,double* out,size_t capacity){
    if(!c||!c->bounded)return -1;
    if(out&&capacity>=c->bounded_detail.size())std::copy(c->bounded_detail.begin(),c->bounded_detail.end(),out);
    return int(c->bounded_detail.size());
}
extern "C" int g_bounded_thread_ids(const GContext* c,int* out,size_t capacity){
    if(!c)return -1;auto ids=c->bounded_pool.thread_ids();
    if(out&&capacity>=ids.size())std::copy(ids.begin(),ids.end(),out);
    return int(ids.size());
}
extern "C" int g_estimate_bounded(GContext* c,const float* aa,size_t as,const float* bb,size_t bs,int w,int h,GResult* out){
    if(!c||!out)return -1;
    c->error.clear();c->json.clear();c->entries.clear();c->refinements.clear();c->trial_candidates.clear();c->fast_seeds.clear();c->fast_accepted=false;
    c->bounded=true;c->bounded_times.fill(0.);c->bounded_detail.fill(0.);c->compensated_mard=1.;c->selected_index=0;*out=GResult{};
    c->bounded_lk_forward=c->bounded_lk_reverse=0;
    c->preparation_ms.fill(0.);
    c->bounded_target_ready=false;
#ifdef G_PROFILE
    internal_times.fill(0.);
#endif
    if(!aa||!bb||w<16||h<16||w>8192||h>8192||as<size_t(w)*4||bs<size_t(w)*4||as%4||bs%4){c->error="Invalid dimensions, pointer or float stride";return -1;}
    auto start=Clock::now();
    auto detail_start=start;
    auto detail_end=[&](size_t stage){auto now=Clock::now();c->bounded_detail[stage]+=std::chrono::duration<double,std::milli>(now-detail_start).count();detail_start=now;};
    try{
        Mat a(h,w,CV_32F,const_cast<float*>(aa),as),b(h,w,CV_32F,const_cast<float*>(bb),bs);
        if(!g_valid_float_input(a)||!g_valid_float_input(b)){c->error="Input must be finite float32 [0,1]";return -1;}
        c->geometry(h,w);
        // Per-call exact-key reuse only. Full and screening statistics are not
        // interchangeable; this cache contains full-mask results exclusively.
        std::vector<std::pair<Matrix,GStats>> full_scores;
        auto full_score=[&](const Matrix& g){
            for(const auto& e:full_scores)if(std::equal(g.val,g.val+6,e.first.val))return e.second;
            auto s=bounded_score_direct(*c,a,b,g,true);full_scores.emplace_back(g,s);return s;
        };
        auto add=[&](const Matrix& g,const std::string& kind){c->entries.push_back({g,score(*c,a,b,g),0,1,0,0,kind});};
        add(ID,"identity");
        if(c->mask_count>=80&&g_has_contrast(a,.002,c->mask,&c->mask_points)&&g_has_contrast(b,.002,c->mask,&c->mask_points)&&cv::norm(a,b,cv::NORM_INF)>0){
            // Bound proposal work, while final scoring and refinement retain
            // original input coordinates and samples. Pixel centers matter.
            double resize_scale=std::min({1.,100./w,50./h});
            int ww=std::max(16,cvRound(w*resize_scale)),hh=std::max(16,cvRound(h*resize_scale));
            Mat wa=a,wb=b,wm=c->mask;
            if(ww!=w||hh!=h){
                cv::resize(a,wa,{ww,hh},0,0,cv::INTER_AREA);
                cv::resize(b,wb,{ww,hh},0,0,cv::INTER_AREA);cv::resize(c->mask,wm,{ww,hh},0,0,cv::INTER_NEAREST);
            }
            double xs=double(ww)/w,ys=double(hh)/h;cv::Matx33d t(xs,0,(xs-1)/2,0,ys,(ys-1)/2,0,0,1),ti=t.inv();
            auto coordinates=[&](const Matrix& g,bool to_full){cv::Matx33d q(g(0,0),g(0,1),g(0,2),g(1,0),g(1,1),g(1,2),0,0,1);q=to_full?ti*q*t:t*q*ti;return Matrix(q(0,0),q(0,1),q(0,2),q(1,0),q(1,1),q(1,2));};
            std::vector<Candidate> translations;
            const std::array<cv::Rect,2> rois={cv::Rect(0,0,ww,hh),cv::Rect(int(.12*ww),int(.12*hh),int(.88*ww)-int(.12*ww),int(.78*hh)-int(.12*hh))};
            auto tracker=std::static_pointer_cast<BoundedTracker>(c->bounded_tracker_storage);std::vector<Matrix> identity_models;std::array<std::vector<Candidate>,2> phase_models;
            detail_end(0);
            auto prepare=[&](size_t ri){
                if(ri==2){if(tracker)tracker->reset(wa,wb,wm);else tracker=std::make_shared<BoundedTracker>(wa,wb,wm);if(c->optimized)c->bounded_tracker_storage=tracker;std::copy(tracker->preparation.begin(),tracker->preparation.end(),c->preparation_ms.begin()+4);return;}
                auto r=rois[ri];auto t0=Clock::now();auto pp=bounded_phase(*c,wa(r),wb(r),true,2,Mat(),ri==0?&c->bounded_target_spectrum:nullptr);if(ri==0)c->bounded_target_ready=!pp.empty();c->preparation_ms[2*ri]=ms(t0);t0=Clock::now();
                for(auto p:pp){Matrix g=ID;g(0,2)=p.dx/xs;g(1,2)=p.dy/ys;phase_models[ri].push_back({g,score(*c,a,b,g),0,1,0,0,"phase"});}c->preparation_ms[2*ri+1]=ms(t0);
            };
#ifdef G_RECOVERY_ONLY_WORKERS
            // Do not wake secondary cores for normal-frame preparation.
            // Only the costly conditional recovery phases use the pool.
            for(size_t ri=0;ri<3;++ri)prepare(ri);
#else
            c->bounded_pool.run(3,prepare);
#endif
            for(auto& pm:phase_models)for(auto& model:pm){c->entries.push_back(model);translations.push_back(model);}
            detail_end(1);
            std::stable_sort(translations.begin(),translations.end(),[](auto& x,auto& y){return x.stats.score>y.stats.score;});
            std::vector<BoundedCorrelation> cache;for(size_t i=0;i<std::min(size_t(2),translations.size());++i)if(translations[i].stats.score>=-.1)add(bounded_translation(*c,a,b,translations[i].g,cache),"local_translation");
            detail_end(2);
            c->bounded_times[0]=ms(start);auto tm=Clock::now();
            identity_models=tracker->run(ID,&c->bounded_pool);for(auto& g:identity_models)g=coordinates(g,true);
            bool identity_strong=false;for(size_t k=0;k<identity_models.size();++k)if(plausible(identity_models[k])){add(identity_models[k],k?"similarity":"lk");auto s=c->entries.back().stats;identity_strong|=s.ncc>=.85&&s.score>=.6&&s.overlap>=.4;}
            std::vector<Matrix> seeds;if(!identity_strong&&!translations.empty()&&translations[0].stats.score>.1&&std::hypot(translations[0].g(0,2),translations[0].g(1,2))>.05)seeds.push_back(translations[0].g);
            for(auto seed:seeds){auto models=tracker->run(coordinates(seed,false),&c->bounded_pool);double best_model=-1;for(size_t k=0;k<models.size();++k)if(plausible(models[k])){add(coordinates(models[k],true),k?"similarity":"lk");best_model=std::max(best_model,c->entries.back().stats.score);}if(best_model>.85)break;}
            c->bounded_times[1]=ms(tm);tm=Clock::now();
            c->bounded_lk_forward=tracker->forward_total;c->bounded_lk_reverse=tracker->reverse_total;
            detail_end(3);
            double first_screen=-1;for(auto& e:c->entries)first_screen=std::max(first_screen,e.stats.score);
            for(auto& e:c->entries){if(e.stats.score>=first_screen-.08)e.stats=full_score(e.g);else e.stats.score=-1.;}
            double preliminary=-1;bool geometrical_seed=false;for(auto& e:c->entries){preliminary=std::max(preliminary,e.stats.score);if((e.origin=="lk"||e.origin=="similarity")&&e.stats.ncc>=.55&&e.stats.score>=.35)geometrical_seed=true;}
            detail_end(4);
            if(preliminary<.65&&!geometrical_seed){
                // Large rotation/scale can lie outside LK's capture range.
                // Recover global linear hypotheses without full-domain six-FFT NCC.
                std::array<std::pair<Mat,double>,4> polars;
                double fs=std::min({1.,100./w,50./h});int fw=std::max(16,cvRound(w*fs)),fh=std::max(16,cvRound(h*fs));Mat frequency_a=a,frequency_b=b;
                // Same proposal geometry/filter as S1; reuse this frame's
                // images, never an earlier frame or an estimated result.
                frequency_a=wa;frequency_b=wb;
                double fsx=double(fw)/w,fsy=double(fh)/h;cv::Matx33d ft(fsx,0,(fsx-1)/2,0,fsy,(fsy-1)/2,0,0,1);
                cv::Rect center(int(.12*fw),int(.12*fh),int(.88*fw)-int(.12*fw),int(.78*fh)-int(.12*fh));
                c->bounded_pool.run(4,[&](size_t i){Mat im=i%2?frequency_b:frequency_a;if(i>=2)im=im(center);polars[i]=logpolar(*c,im,true);});
                std::vector<Peak> peaks;std::vector<size_t> primary_peaks,secondary_peaks;
                for(int roi=0;roi<2;++roi){auto found=bounded_phase(*c,polars[2*roi].first,polars[2*roi+1].first,false,4);for(size_t rank=0;rank<found.size();++rank){auto p=found[rank];p.support=polars[2*roi].second;(rank<2?primary_peaks:secondary_peaks).push_back(peaks.size());peaks.push_back(p);}}
                std::array<Mat,2> target_spectra;
                auto target_fft=[&](bool window){
                    cv::Size sz(cv::getOptimalDFTSize(fw),cv::getOptimalDFTSize(fh));Mat p=Mat::zeros(sz,CV_32F),win=window?c->window(fh,fw):Mat::ones(fh,fw,CV_32F);float mean=float(cv::mean(frequency_b)[0]);
                    for(int y=0;y<fh;++y)for(int x=0;x<fw;++x)p.at<float>(y,x)=(frequency_b.at<float>(y,x)-mean)*win.at<float>(y,x);
                    Mat f(sz.height,sz.width/2+1,CV_32FC2);pocketfft::r2c<float>({size_t(sz.height),size_t(sz.width)},{ptrdiff_t(p.step),sizeof(float)},{ptrdiff_t(f.step),2*sizeof(float)},pocketfft::shape_t{0,1},true,p.ptr<float>(),reinterpret_cast<std::complex<float>*>(f.data),1.f,1);return f;
                };
                target_spectra[1]=c->bounded_target_ready?c->bounded_target_spectrum:target_fft(true);
                std::vector<std::vector<Candidate>> rescue(peaks.size());
                std::vector<Mat> rotated_images(peaks.size());std::vector<Matrix> linears(peaks.size(),ID);
                for(size_t k=0;k<peaks.size();++k){auto p=peaks[k];double angle=-2*p.dy,scale=std::exp(-p.dx*p.support);auto small=matrix(cv::getRotationMatrix2D({(fw-1)*.5f,(fh-1)*.5f},angle,scale));cv::Matx33d sm(small(0,0),small(0,1),small(0,2),small(1,0),small(1,1),small(1,2),0,0,1);sm=ft.inv()*sm*ft;linears[k]=Matrix(sm(0,0),sm(0,1),sm(0,2),sm(1,0),sm(1,1),sm(1,2));}
                auto evaluate_frequency=[&](size_t k,bool window){auto p=peaks[k];double angle=-2*p.dy,scale=std::exp(-p.dx*p.support);
                    if(std::abs(angle)>65||scale<.68||scale>1.45)return;
                    auto linear=linears[k];if(rotated_images[k].empty()){
                        auto small=matrix(cv::getRotationMatrix2D({(fw-1)*.5f,(fh-1)*.5f},angle,scale));
                        cv::warpAffine(frequency_a,rotated_images[k],mat(small),{fw,fh});
                    }
                    for(auto shift:bounded_phase(*c,rotated_images[k],frequency_b,window,2,target_spectra[window?1:0])){auto model=linear;model(0,2)+=shift.dx/fsx;model(1,2)+=shift.dy/fsy;rescue[k].push_back({model,score(*c,a,b,model),angle,scale,p.value,0,"frequency_rescue"});}
                };
                auto rescue_done=[&](){for(auto& list:rescue)for(auto& e:list)if(e.stats.score>=.65||(e.stats.ncc>=.80&&e.stats.score>=.50&&e.stats.overlap>=.35))return true;return false;};
                c->bounded_pool.run(primary_peaks.size(),[&](size_t j){evaluate_frequency(primary_peaks[j],true);});
                if(!rescue_done())c->bounded_pool.run(secondary_peaks.size(),[&](size_t j){evaluate_frequency(secondary_peaks[j],true);});
                if(!rescue_done()){target_spectra[0]=target_fft(false);c->bounded_pool.run(peaks.size(),[&](size_t k){evaluate_frequency(k,false);});}
                for(auto& list:rescue)for(auto& e:list)c->entries.push_back(e);
            }
            detail_end(5);
            // Refine/rank the shortlist against all masked samples, so a cheap
            // screening sample cannot reject a precise full-resolution model.
            double screen_best=-1;for(auto& e:c->entries)screen_best=std::max(screen_best,e.stats.score);
            for(auto& e:c->entries)if(e.origin=="frequency_rescue"){if(e.stats.score>=screen_best-.08)e.stats=full_score(e.g);else e.stats.score=-1.;}
            auto best=*std::max_element(c->entries.begin(),c->entries.end(),[](auto& x,auto& y){return x.stats.score<y.stats.score;});
            detail_end(6);
            if(best.origin!="descriptor_rescue_gn"){
                Matrix gg=bounded_refine(a,b,c->mask,best.g,(best.stats.score<.5||(best.stats.score<.75&&best.origin!="frequency_rescue"&&best.origin!="descriptor_rescue")),best.stats.score<.5?24:12);auto refined=full_score(gg);
                if(corner_jump(gg,best.g,w,h)<=.35||refined.score>best.stats.score-.005)c->entries.push_back({gg,refined,0,1,0,0,best.origin+"_gn"});
            }
            detail_end(7);
            // Do not let a coarse descriptor proposal suppress the frequency
            // search. It is only a recovery path after the normal path fails
            // its NCC gate; existing accepted outputs remain untouched.
            double current_ncc=-1;for(auto& e:c->entries)current_ncc=std::max(current_ncc,e.stats.ncc);
            if(current_ncc<.65){
                auto descriptor_models=bounded_descriptor_rescue(wa,wb,wm,c->bounded_pool);
                for(auto g:descriptor_models){
                    g=coordinates(g,true);auto s=full_score(g);
                    if(s.ncc<.55||s.score<.35)continue;
                    auto fitted=bounded_refine(a,b,c->mask,g,false,12);auto fs=full_score(fitted);
                    c->entries.push_back({g,s,0,1,0,0,"descriptor_rescue"});
                    if(corner_jump(fitted,g,w,h)<=.35||fs.score>s.score-.005)c->entries.push_back({fitted,fs,0,1,0,0,"descriptor_rescue_gn"});
                }
            }
            c->bounded_times[2]=ms(tm);
            detail_end(8);
        }else detail_end(0);
        int best=0;for(size_t i=1;i<c->entries.size();++i)if(c->entries[i].stats.score>c->entries[best].stats.score)best=int(i);
        int simple=-1;for(size_t i=0;i<c->entries.size();++i){auto& e=c->entries[i];if(e.origin=="identity"||e.origin=="local_translation")if(simple<0||e.stats.score>c->entries[simple].stats.score)simple=int(i);}
        if(simple>=0&&c->entries[simple].stats.score>=c->entries[best].stats.score-.005)best=simple;
        auto name=c->entries[best].origin;if(name!="identity"&&name!="local_translation")for(size_t i=0;i<c->entries.size();++i)if(c->entries[i].origin.find("_gn")!=std::string::npos&&c->entries[i].stats.score>=c->entries[best].stats.score-.005)best=int(i);
        c->selected_index=best;auto& selected=c->entries[best];out->stats=full_score(selected.g);std::memcpy(out->matrix,selected.g.val,sizeof(out->matrix));
        auto s=out->stats;
        if(s.mard>.6&&s.ncc>=.65)c->compensated_mard=bounded_compensated_mard(*c,a,b,selected.g);
        out->valid=s.overlap>=.2&&s.ncc>=.65&&(s.mard<=.6||c->compensated_mard<=.60)&&s.span_x>=.18*w&&s.span_y>=.18*h;
        detail_end(9);
        out->candidate_count=int(c->entries.size());out->coarse_ms=c->bounded_times[0];out->ncc_ms=c->bounded_times[1];out->total_ms=ms(start);
#ifdef G_PROFILE
        c->internal=internal_times;
#endif
        return 0;
    }catch(const std::exception& e){c->error=e.what();return -2;}
}
