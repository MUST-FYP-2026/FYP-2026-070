#include "g_cpu.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <iomanip>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "ecc_affine.h"
#include "worker_pool.h"
#include "polar_sampling.h"
#if G_NCC_BACKEND == 4 || defined(G_PHASE_NE10)
#include "ne10_fft.h"
#endif
#define POCKETFFT_CACHE_SIZE 32
#define POCKETFFT_NO_MULTITHREADING
#include "../third_party/pocketfft_hdronly.h"

using cv::Mat;
using Matrix=cv::Matx<double,2,3>;
using Clock=std::chrono::steady_clock;
static const Matrix ID(1,0,0,0,1,0);
static double ms(Clock::time_point a){return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
enum InternalStage{PhaseFFT,PhaseCross,PolarSpectrum,ScoreWarp,ScoreReduce,NCCFFT,NCCIFFT,NCCReduce,NCCPeaks,InternalCount};
static const char* stage_names[]={"phase_fft","phase_cross","polar_spectrum","score_warp","score_reduce","ncc_fft","ncc_ifft","ncc_reduce","ncc_peaks"};
#ifdef G_PROFILE
static thread_local std::array<double,InternalCount> internal_times{};
struct StageTimer{InternalStage key;Clock::time_point start;explicit StageTimer(InternalStage k):key(k),start(Clock::now()){}~StageTimer(){internal_times[key]+=ms(start);}};
#define G_TIMER(k) StageTimer timer_##k(k)
#else
#define G_TIMER(k)
#endif
static double clip(double x,double a,double b){return std::min(b,std::max(a,x));}
static Matrix matrix(const Mat& m){Mat d;m.convertTo(d,CV_64F);Matrix g;std::memcpy(g.val,d.ptr<double>(),6*sizeof(double));return g;}
static Mat mat(const Matrix& g){return Mat(g).clone();}
static double diff(const Matrix& a,const Matrix& b,bool linear=false){double d=0;for(int i=0;i<6;i++)if(!linear||i%3!=2)d=std::max(d,std::abs(a.val[i]-b.val[i]));return d;}
static double stdev(const Mat& a,const Mat& mask=Mat()){cv::Scalar mean,sd;cv::meanStdDev(a,mean,sd,mask);return sd[0];}
static float magnitude(float re,float im){
#ifdef G_DIRECT_MAGNITUDE
    // Input is finite [0,1], dimensions <=8192. Even the squared complex
    // cross-spectrum fits float32. No general hypot overflow rescaling needed.
    return std::sqrt(re*re+im*im);
#else
    return std::hypot(re,im);
#endif
}
static Mat fft(const Mat& input,cv::Size size,int depth){
    Mat p=Mat::zeros(size,depth);input.convertTo(p(cv::Rect(0,0,input.cols,input.rows)),depth);
#ifdef G_PHASE_NE10
    if(depth==CV_32F)return ne10_fft2(p);
#endif
    Mat f;cv::dft(p,f,cv::DFT_COMPLEX_OUTPUT);return f;
}
static Mat rfft64(const Mat& input,cv::Size size){
    G_TIMER(NCCFFT);
#if G_NCC_BACKEND == 4
    Mat p=Mat::zeros(size,CV_32F);input.convertTo(p(cv::Rect(0,0,input.cols,input.rows)),CV_32F);return ne10_fft2(p);
#elif G_NCC_BACKEND == 1 || G_NCC_BACKEND == 2
    constexpr int depth=G_NCC_BACKEND==1?CV_64F:CV_32F;
    Mat p=Mat::zeros(size,depth),f;
    input.convertTo(p(cv::Rect(0,0,input.cols,input.rows)),depth);
    cv::dft(p,f);
    return f;
#else
    // Packed double real FFT for NCC. No spectral bins are discarded:
    // the other half is the exact Hermitian redundancy of a real input.
    using Real=std::conditional_t<G_NCC_BACKEND==3,float,double>;
    constexpr int type=G_NCC_BACKEND==3?CV_32F:CV_64F;
    Mat p=Mat::zeros(size,type);input.convertTo(p(cv::Rect(0,0,input.cols,input.rows)),type);
    Mat f(size.height,size.width/2+1,CV_MAKETYPE(type,2));
    pocketfft::r2c<Real>({size_t(size.height),size_t(size.width)},
        {ptrdiff_t(p.step),sizeof(Real)},{ptrdiff_t(f.step),2*sizeof(Real)},pocketfft::shape_t{0,1},true,
        p.ptr<Real>(),reinterpret_cast<std::complex<Real>*>(f.data),Real(1),1);
    return f;
#endif
}
static Mat correlate(const Mat& a,const Mat& b,cv::Size shape){
    G_TIMER(NCCIFFT);
#if G_NCC_BACKEND == 4
    Mat c;cv::mulSpectrums(b,a,c,0,true);Mat full=ne10_fft2(c,true),real,out;
    cv::extractChannel(full,real,0);real.convertTo(out,CV_64F);return out;
#elif G_NCC_BACKEND == 1 || G_NCC_BACKEND == 2
    Mat c,out,result;cv::mulSpectrums(b,a,c,0,true);
    cv::dft(c,out,cv::DFT_INVERSE|cv::DFT_REAL_OUTPUT|cv::DFT_SCALE);
    out.convertTo(result,CV_64F);return result;
#else
    using Real=std::conditional_t<G_NCC_BACKEND==3,float,double>;
    using Vec=cv::Vec<Real,2>;
    constexpr int type=G_NCC_BACKEND==3?CV_32F:CV_64F;
    Mat c(a.size(),CV_MAKETYPE(type,2)),out(shape,type);
    for(int y=0;y<a.rows;y++)for(int x=0;x<a.cols;x++){
        auto av=a.at<Vec>(y,x),bv=b.at<Vec>(y,x);
        c.at<Vec>(y,x)={bv[0]*av[0]+bv[1]*av[1],bv[1]*av[0]-bv[0]*av[1]};
    }
    pocketfft::stride_t cs={ptrdiff_t(c.step),2*sizeof(Real)};auto* z=reinterpret_cast<std::complex<Real>*>(c.data);
    pocketfft::c2c<Real>({size_t(c.rows),size_t(c.cols)},cs,cs,{0},false,z,z,Real(1.)/shape.height,1);
    pocketfft::c2r<Real>({size_t(shape.height),size_t(shape.width)},cs,
        {ptrdiff_t(out.step),sizeof(Real)},size_t(1),false,z,out.ptr<Real>(),Real(1.)/shape.width,1);
    Mat result;out.convertTo(result,CV_64F);return result;
#endif
}
struct Peak{double dx,dy,value,support=0,fraction=0;};
struct Candidate{Matrix g;GStats stats{};double angle=0,scale=1,peak=0;int linear=0;std::string origin;Peak measurement{};};
struct Refine{Matrix g=ID;GStats stats{};double cc=0;bool success=false,geometry=false;std::string error;};
struct PolarMap{Mat x,y;double step;std::shared_ptr<const HalfSpectrumSampler> sampler;};
struct BoundedAxis{int grid=0,nearest=0;float fraction=0;bool valid=false;};
struct BoundedWorkspace{
    struct Scratch{Mat p,fa,fb,c,corr,work;};
    std::array<Scratch,3> shapes;size_t next=0;
    std::vector<BoundedAxis> xs,ys;
};
struct GContext{
    bool optimized;
    bool bounded=false;
    int selected_index=0;
    std::array<double,3> bounded_times{};
    std::array<double,10> bounded_detail{};
    std::array<double,7> preparation_ms{};
    Mat bounded_target_spectrum;
    bool bounded_target_ready=false;
    size_t bounded_lk_forward=0,bounded_lk_reverse=0;
    double compensated_mard=1.;
    WorkerPool bounded_pool{G_BOUNDED_WORKERS};
    std::shared_ptr<void> bounded_tracker_storage;
    std::array<BoundedWorkspace,4> bounded_workspace;
    bool fast_accepted=false;
    std::vector<Matrix> fast_seeds;
    std::vector<Candidate> trial_candidates;
    WorkerPool pool{G_WORKERS};
    std::mutex cache_mutex;
    int w=0,h=0,mask_count=0;
    Mat mask,train,held,mask_float;
    std::vector<cv::Point> mask_points,train_points,bounded_score_points;
    std::map<std::pair<int,int>,Mat> windows;
    std::map<int,PolarMap> polars;
    std::vector<Candidate> entries;
    std::vector<Refine> refinements;
    std::string error,json;
    std::array<double,InternalCount> internal{};
    explicit GContext(bool opt,int workers=G_BOUNDED_WORKERS):optimized(opt),bounded_pool(workers){}
    Mat window(int h,int w){
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto key=std::make_pair(h,w);auto it=windows.find(key);if(it!=windows.end())return it->second;
        Mat win(h,w,CV_32F);for(int y=0;y<h;y++)for(int x=0;x<w;x++)
            win.at<float>(y,x)=float((.5-.5*std::cos(2*CV_PI*y/(h-1)))*(.5-.5*std::cos(2*CV_PI*x/(w-1))));
        if(optimized)windows[key]=win;return win;
    }
    void geometry(int height,int width){
        if(optimized&&height==h&&width==w)return;
        h=height;w=width;mask=Mat::zeros(h,w,CV_8U);train=mask.clone();held=mask.clone();mask_points.clear();train_points.clear();
        constexpr double boxes[][4]={{0,0,.18,.31},{.74,0,1,.41},{0,.41,.16,.63},{.13,.60,.27,.88},{0,.80,.15,1},{.32,.50,.55,1},{.33,.79,.69,1},{.75,.58,1,1},{.88,.41,1,.66},{.475,.445,.525,.55}};
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            double xn=(x+.5)/w,yn=(y+.5)/h;bool ok=xn>.02&&xn<.98&&yn>.10&&yn<.95;
            for(auto& b:boxes)if(xn>=b[0]&&xn<=b[2]&&yn>=b[1]&&yn<=b[3])ok=false;
            if(ok){mask.at<unsigned char>(y,x)=255;mask_points.emplace_back(x,y);
                if((x/5+y/5)%2==0){train.at<unsigned char>(y,x)=255;train_points.emplace_back(x,y);}else held.at<unsigned char>(y,x)=255;}
        }mask_count=int(mask_points.size());mask.convertTo(mask_float,CV_32F,1./255);
        bounded_score_points.clear();int samples=std::min(mask_count,512);
        for(int i=0;i<samples;++i){size_t lo=size_t(i)*mask_count/samples,hi=size_t(i+1)*mask_count/samples;uint32_t key=uint32_t(i)*2654435761u;key^=key>>16;bounded_score_points.push_back(mask_points[lo+key/(UINT32_MAX/(hi-lo)+1ull)]);}
    }
};

static Mat phase_fft(GContext& ctx,const Mat& a,bool window){
    G_TIMER(PhaseFFT);
    // NumPy float32 mean/window and complex64 phase FFT are retained.
    float mean=float(cv::mean(a)[0]);Mat z(a.size(),CV_32F);Mat win;if(window)win=ctx.window(a.rows,a.cols);
    for(int y=0;y<a.rows;y++)for(int x=0;x<a.cols;x++)z.at<float>(y,x)=(a.at<float>(y,x)-mean)*(window?win.at<float>(y,x):1.f);
    return fft(z,z.size(),CV_32F);
}
static std::vector<Peak> phase(GContext& ctx,const Mat& a,const Mat& b,bool window,const Mat& bf=Mat()){
    if(stdev(a)<1e-7||stdev(b)<1e-7)return {};
    Mat fa=phase_fft(ctx,a,window),fb=bf.empty()?phase_fft(ctx,b,window):bf,c;
    G_TIMER(PhaseCross);
    cv::mulSpectrums(fb,fa,c,0,true);
    for(int y=0;y<c.rows;y++)for(int x=0;x<c.cols;x++){auto& z=c.at<cv::Vec2f>(y,x);float n=std::max(magnitude(z[0],z[1]),1e-12f);z/=n;}
    Mat corr;
#ifdef G_PHASE_NE10
    Mat full=ne10_fft2(c,true);cv::extractChannel(full,corr,0);
#else
    cv::dft(c,corr,cv::DFT_INVERSE|cv::DFT_REAL_OUTPUT|cv::DFT_SCALE);
#endif
    Mat work=corr.clone();std::vector<Peak> peaks;
    int h=a.rows,w=a.cols;
    auto delta=[](double l,double v,double r){double d=l-2*v+r;return std::abs(d)>1e-12?clip(.5*(l-r)/d,-.5,.5):0.;};
    for(int i=0;i<4;i++){
        double val;cv::Point p;cv::minMaxLoc(work,nullptr,&val,nullptr,&p);if(!std::isfinite(val))break;
        double v=corr.at<float>(p),dx=p.x+delta(corr.at<float>(p.y,(p.x+w-1)%w),v,corr.at<float>(p.y,(p.x+1)%w));
        double dy=p.y+delta(corr.at<float>((p.y+h-1)%h,p.x),v,corr.at<float>((p.y+1)%h,p.x));
        if(dx>w/2.)dx-=w;if(dy>h/2.)dy-=h;peaks.push_back({dx,dy,v});
        for(int oy=-3;oy<=3;oy++)for(int ox=-3;ox<=3;ox++)work.at<float>((p.y+oy+h)%h,(p.x+ox+w)%w)=-std::numeric_limits<float>::infinity();
    }return peaks;
}
static std::pair<Mat,double> logpolar(GContext& ctx,const Mat& a,bool fast=false){
    G_TIMER(PolarSpectrum);
    int side=cv::getOptimalDFTSize(std::max(a.rows,a.cols));Mat vals(a.size(),CV_32F),win=ctx.window(a.rows,a.cols);
    float mean=float(cv::mean(a)[0]);for(int y=0;y<a.rows;y++)for(int x=0;x<a.cols;x++)vals.at<float>(y,x)=(a.at<float>(y,x)-mean)*win.at<float>(y,x);
    Mat padded=Mat::zeros(side,side,CV_32F);vals.copyTo(padded(cv::Rect((side-a.cols)/2,(side-a.rows)/2,a.cols,a.rows)));
    Mat mag,halfmag;
    if(ctx.bounded){
        Mat f(side,side/2+1,CV_32FC2);halfmag.create(side,side/2+1,CV_32F);
        pocketfft::r2c<float>({size_t(side),size_t(side)},{ptrdiff_t(padded.step),sizeof(float)},{ptrdiff_t(f.step),2*sizeof(float)},pocketfft::shape_t{0,1},true,padded.ptr<float>(),reinterpret_cast<std::complex<float>*>(f.data),1.f,1);
        for(int y=0;y<side;++y)for(int x=0;x<f.cols;++x){auto z=f.at<cv::Vec2f>(y,x);halfmag.at<float>(y,x)=1.f+std::sqrt(z[0]*z[0]+z[1]*z[1]);}
        cv::log(halfmag,halfmag);
    }else{
        mag.create(side,side,CV_32F);
        Mat f=fft(padded,padded.size(),CV_32F);
        for(int y=0;y<side;y++)for(int x=0;x<side;x++){auto z=f.at<cv::Vec2f>((y+(side+1)/2)%side,(x+(side+1)/2)%side);mag.at<float>(y,x)=std::log1p(magnitude(z[0],z[1]));}
    }
    int angles=fast?90:180,radii=fast?(ctx.bounded?32:48):96,key=side*4+(fast?1:0)+(ctx.bounded?2:0);
    PolarMap maps;{std::lock_guard<std::mutex> lock(ctx.cache_mutex);auto found=ctx.polars.find(key);
    if(found!=ctx.polars.end())maps=found->second;else{
        maps.x=Mat(angles,radii,CV_32F);maps.y=Mat(angles,radii,CV_32F);double span=std::log((side/2.-2)/2);maps.step=span/(radii-1);
        for(int y=0;y<angles;y++)for(int x=0;x<radii;x++){double rho=2*std::exp(x*maps.step),angle=y*CV_PI/angles;maps.x.at<float>(y,x)=float(side/2+std::cos(angle)*rho);maps.y.at<float>(y,x)=float(side/2+std::sin(angle)*rho);}
        if(ctx.bounded)maps.sampler=std::make_shared<const HalfSpectrumSampler>(side,maps.x,maps.y);
        if(ctx.optimized)ctx.polars[key]=maps;
    }
    }
    Mat p;if(ctx.bounded)maps.sampler->sample(halfmag,p);else cv::remap(mag,p,maps.x,maps.y,cv::INTER_LINEAR);
    for(int x=0;x<radii;x++){float sum=0;for(int y=0;y<angles;y++)sum+=p.at<float>(y,x);float avg=sum/angles;double weight=.5-.5*std::cos(2*CV_PI*x/(radii-1));for(int y=0;y<angles;y++)p.at<float>(y,x)=float((p.at<float>(y,x)-avg)*weight);}
    return {p,maps.step};
}
static GStats bounded_score_direct(GContext& ctx,const Mat& a,const Mat& b,const Matrix& g,bool full=false){
    G_TIMER(ScoreReduce);
    static const auto lut=[](){std::array<double,2049> t{};for(int i=0;i<=2048;++i)t[i]=1-std::exp(-double(i)/(2048*.06));return t;}();
    GStats s{};s.score=-1;s.ncc=-1;s.mard=s.mae=1;
    int n=0,minx=ctx.w,miny=ctx.h,maxx=0,maxy=0;double sa=0,sb=0,saa=0,sbb=0,sab=0,err=0,robust=0;
    const auto& points=full?ctx.mask_points:ctx.bounded_score_points;
    const bool translation=g(0,0)==1&&g(0,1)==0&&g(1,0)==0&&g(1,1)==1;
    using Axis=BoundedAxis;
    auto& workspace=ctx.bounded_workspace[ctx.bounded_pool.current_slot()];auto& xs=workspace.xs;auto& ys=workspace.ys;
    if(translation){
        auto axis=[](std::vector<Axis>& out,int size,double shift){out.resize(size);for(int i=0;i<size;++i){double v=i+shift;auto& c=out[i];c.valid=v>=1&&v<size-2;if(!c.valid)continue;float f=float(v);int q=cvRound(f*32);c.grid=q>>5;c.fraction=(q&31)*(1.f/32);c.nearest=cvRound(f);}};
        axis(xs,ctx.w,g(0,2));axis(ys,ctx.h,g(1,2));
    }
    for(auto p:points){
        int ix,iy;float fx,fy;
        if(translation){const auto& x=xs[p.x];const auto& y=ys[p.y];if(!x.valid||!y.valid||!ctx.mask.at<unsigned char>(y.nearest,x.nearest))continue;ix=x.grid;iy=y.grid;fx=x.fraction;fy=y.fraction;}
        else{
            double tx=g(0,0)*p.x+g(0,1)*p.y+g(0,2),ty=g(1,0)*p.x+g(1,1)*p.y+g(1,2);
            if(tx<1||tx>=ctx.w-2||ty<1||ty>=ctx.h-2)continue;
            float x=float(tx),y=float(ty);if(!ctx.mask.at<unsigned char>(cvRound(y),cvRound(x)))continue;
            // Match OpenCV INTER_LINEAR's 5-bit interpolation table exactly.
            int qx=cvRound(x*32),qy=cvRound(y*32);ix=qx>>5;iy=qy>>5;fx=(qx&31)*(1.f/32);fy=(qy&31)*(1.f/32);
        }
        const float *p0=b.ptr<float>(iy)+ix,*p1=b.ptr<float>(iy+1)+ix;
        float bvf=(p0[0]*((1-fx)*(1-fy))+p0[1]*(fx*(1-fy)))+(p1[0]*((1-fx)*fy)+p1[1]*(fx*fy));
        double av=a.at<float>(p),bv=bvf,e=std::abs(av-bv);++n;sa+=av;sb+=bv;saa+=av*av;sbb+=bv*bv;sab+=av*bv;err+=e;
        double u=std::min(e*2048.,2048.);int k=std::min(int(u),2047);robust+=lut[k]+(u-k)*(lut[k+1]-lut[k]);
        minx=std::min(minx,p.x);maxx=std::max(maxx,p.x);miny=std::min(miny,p.y);maxy=std::max(maxy,p.y);
    }
    s.overlap=double(n)/std::max(size_t(1),points.size());if(n<80)return s;
    s.mae=err/n;s.mard=robust/n;s.span_x=maxx-minx;s.span_y=maxy-miny;
    double va=std::max(0.,saa-sa*sa/n),vb=std::max(0.,sbb-sb*sb/n);
    s.ncc=std::min(va,vb)/n>1e-8?clip((sab-sa*sb/n)/std::sqrt(va*vb),-1,1):-1;
    s.score=s.ncc-.08*(1-s.overlap)-.15*s.mard;return s;
}
static GStats score(GContext& ctx,const Mat& a,const Mat& b,const Matrix& g,bool coarse=false,bool float_g=false){
    if(ctx.bounded&&!coarse)return bounded_score_direct(ctx,a,b,g);
    // Sparse remap evaluates precisely the same source-mask pixels, no downsampling.
    const auto& pts=coarse?ctx.train_points:ctx.mask_points;int count=int(pts.size());
    GStats s{};s.score=coarse?2:-1;s.ncc=-1;s.mard=s.mae=1;
    if(!count)return s;
    // OpenCV remap requires each dimension < SHRT_MAX; tile sparse points.
    int cols=std::min(count,4096),rows=(count+cols-1)/cols;
    Mat mx(rows,cols,CV_32F,cv::Scalar(-1)),my(rows,cols,CV_32F,cv::Scalar(-1)),warped,target;std::vector<unsigned char> bounds(count);
    {G_TIMER(ScoreWarp);
    for(int i=0;i<count;i++){float x=float(pts[i].x),y=float(pts[i].y);
        // NumPy scalar promotion: float64 G in coarse/final uses float64 then casts maps.
        double tx=float_g?double((float(g(0,0))*x+float(g(0,1))*y)+float(g(0,2))):g(0,0)*x+g(0,1)*y+g(0,2);
        double ty=float_g?double((float(g(1,0))*x+float(g(1,1))*y)+float(g(1,2))):g(1,0)*x+g(1,1)*y+g(1,2);
        bounds[i]=tx>=1&&tx<ctx.w-2&&ty>=1&&ty<ctx.h-2;
        mx.ptr<float>()[i]=float(tx);my.ptr<float>()[i]=float(ty);}
    cv::remap(b,warped,mx,my,cv::INTER_LINEAR,cv::BORDER_CONSTANT);
    if(!coarse)cv::remap(ctx.mask,target,mx,my,cv::INTER_NEAREST,cv::BORDER_CONSTANT);
    }
    G_TIMER(ScoreReduce);
    int n=0,minx=ctx.w,miny=ctx.h,maxx=0,maxy=0;double sa=0,sb=0,saa=0,sbb=0,sab=0,err=0,robust=0;
    for(int i=0;i<count;i++){
        if(!bounds[i])continue;
        if(!coarse&&!target.ptr<unsigned char>()[i])continue;
        double av=a.at<float>(pts[i]),bv=warped.ptr<float>()[i],e=std::abs(av-bv);n++;sa+=av;sb+=bv;saa+=av*av;sbb+=bv*bv;sab+=av*bv;err+=e;
        robust+=1-std::exp(-e/.06);
        minx=std::min(minx,pts[i].x);maxx=std::max(maxx,pts[i].x);miny=std::min(miny,pts[i].y);maxy=std::max(maxy,pts[i].y);
    }
    s.overlap=double(n)/count;if(n<(coarse?15:80))return s;
    s.mae=err/n;s.mard=robust/n;s.span_x=maxx-minx;s.span_y=maxy-miny;
    double va=std::max(0.,saa-sa*sa/n),vb=std::max(0.,sbb-sb*sb/n);
    s.ncc=std::min(va,vb)/n>1e-8?clip((sab-sa*sb/n)/std::sqrt(va*vb),-1,1):-1;
    s.score=coarse?s.mard+.25*(1-s.overlap)+(s.overlap<.65?1:0):s.ncc-.08*(1-s.overlap)-.15*s.mard;
    return s;
}
static std::vector<Candidate> coarse_candidates(GContext& ctx,const Mat& a,const Mat& b,bool fast=false){
    if(stdev(a,ctx.mask)<.002||stdev(b,ctx.mask)<.002)return {{ID,{},0,1,0,0,"flat_reject"}};
    int h=a.rows,w=a.cols;
    std::vector<cv::Rect> rects={{0,0,w,h},{int(.12*w),int(.12*h),int(.88*w)-int(.12*w),int(.78*h)-int(.12*h)}};
    struct Lin{double angle,scale;std::string label;};std::vector<Lin> linears={{0,1,"translation"}};
    std::array<std::pair<Mat,double>,4> polar;
    ctx.pool.run(4,[&](size_t i){polar[i]=logpolar(ctx,(i%2?b:a)(rects[i/2]),fast);});
    for(int i=0;i<2;i++){
        for(auto& p:phase(ctx,polar[2*i].first,polar[2*i+1].first,false)){
            double angle=-p.dy*(fast?2:1),scale=std::exp(-p.dx*polar[2*i].second);if(std::abs(angle)>65||scale<=.68||scale>=1.45)continue;
            bool duplicate=false;for(auto& l:linears)if(std::abs(angle-l.angle)<=.5&&std::abs(scale-l.scale)<=.012)duplicate=true;
            if(!duplicate)linears.push_back({angle,scale,"FM_roi"+std::to_string(i)});
        }
    }
    std::vector<Mat> targets;for(auto r:rects)targets.push_back(ctx.optimized?phase_fft(ctx,b(r),true):Mat());
    std::vector<std::vector<Candidate>> bylinear(linears.size());
    ctx.pool.run(linears.size(),[&](size_t index){auto& l=linears[index];auto& cs=bylinear[index];
        Matrix g0=matrix(cv::getRotationMatrix2D(cv::Point2f(float((w-1)/2.),float((h-1)/2.)),l.angle,l.scale));Mat rot;
        cv::warpAffine(a,rot,mat(g0),a.size(),cv::INTER_LINEAR);std::vector<Peak> shifts={{0,0,0}};
        for(int i=0;i<2;i++){auto pp=phase(ctx,rot(rects[i]),b(rects[i]),true,targets[i]);shifts.insert(shifts.end(),pp.begin(),pp.end());}
        for(auto p:shifts){Matrix g=g0;g(0,2)+=p.dx;g(1,2)+=p.dy;bool dup=false;for(auto& c:cs)if(diff(g,c.g)<.1)dup=true;
            if(!dup)cs.push_back({g,score(ctx,a,b,g,true),l.angle,l.scale,p.value,0,l.label});}
    });
    std::vector<Candidate> cs;for(auto& list:bylinear)for(auto& item:list){bool duplicate=false;for(auto& prior:cs)if(diff(item.g,prior.g)<.1)duplicate=true;if(!duplicate)cs.push_back(item);}
    std::stable_sort(cs.begin(),cs.end(),[](auto& a,auto& b){return a.stats.score<b.stats.score;});return cs;
}
struct NCCFrame{std::array<Mat,3> f;double count=0;cv::Size shape;};
static cv::Size ncc_shape(int w,int h){
#if G_NCC_BACKEND == 4
    auto pow2=[](int n){int p=1;while(p<n)p*=2;return p;};return {pow2(2*w-1),pow2(2*h-1)};
#else
    return {cv::getOptimalDFTSize(2*w-1),cv::getOptimalDFTSize(2*h-1)};
#endif
}
static NCCFrame ncc_frame(const Mat& im,const Mat& mask,cv::Size shape){
    NCCFrame n;n.shape=shape;n.count=cv::countNonZero(mask);std::array<Mat,3> z;
    for(auto& v:z)v=Mat::zeros(im.size(),CV_64F);
    for(int y=0;y<im.rows;y++)for(int x=0;x<im.cols;x++)if(mask.at<unsigned char>(y,x)){double v=im.at<float>(y,x);z[0].at<double>(y,x)=1;z[1].at<double>(y,x)=v;z[2].at<double>(y,x)=v*v;}
    for(int i=0;i<3;i++)n.f[i]=rfft64(z[i],shape);return n;
}
#ifdef G_NCC_BATCHED
// Same six correlations and normalization; place independent moments next to
// each other so the real-axis pass can load SIMD lanes without row gathers.
static std::array<Mat,6> batched_correlations(const NCCFrame& a,const NCCFrame& b){
    G_TIMER(NCCIFFT);
    const auto size=a.shape;const int h=size.height,w=size.width,nf=w/2+1;
    Mat c(h,nf,CV_32FC(12)),out(h,w,CV_32FC(6));
    constexpr int ai[]={0,1,0,2,0,1},bi[]={0,0,1,0,2,1};
    for(int y=0;y<h;++y)for(int x=0;x<nf;++x){
        float* z=c.ptr<float>(y)+x*12;
        for(int k=0;k<6;++k){auto av=a.f[ai[k]].at<cv::Vec2f>(y,x),bv=b.f[bi[k]].at<cv::Vec2f>(y,x);
            z[k*2]=bv[0]*av[0]+bv[1]*av[1];z[k*2+1]=bv[1]*av[0]-bv[0]*av[1];}
    }
    pocketfft::stride_t cs={ptrdiff_t(c.step),12*sizeof(float),2*sizeof(float)};
    auto* z=reinterpret_cast<std::complex<float>*>(c.data);
    pocketfft::c2c<float>({size_t(h),size_t(nf),6},cs,cs,{0},false,z,z,1.f/h,1);
    pocketfft::c2r<float>({size_t(h),size_t(w),6},cs,{ptrdiff_t(out.step),6*sizeof(float),sizeof(float)},size_t(1),false,z,out.ptr<float>(),1.f/w,1);
    std::array<Mat,6> result;
    for(int k=0;k<6;++k){Mat channel;cv::extractChannel(out,channel,k);channel.convertTo(result[k],CV_64F);}
    return result;
}
#endif
static std::vector<Peak> ncc_candidates(const Mat& a,const Mat& b,const Mat& ma,const Mat& mb,const NCCFrame* target){
    if(cv::countNonZero(ma)==0||cv::countNonZero(mb)==0||stdev(a,ma)<1e-5||stdev(b,mb)<1e-5)return {};
    int h=a.rows,w=a.cols;cv::Size shape=ncc_shape(w,h);
    auto fa=ncc_frame(a,ma,shape);NCCFrame own;if(!target){own=ncc_frame(b,mb,shape);target=&own;}
    auto& fb=*target;
#ifdef G_NCC_BATCHED
    auto correlations=batched_correlations(fa,fb);
    Mat n=correlations[0],sa=correlations[1],sb=correlations[2],saa=correlations[3],sbb=correlations[4],sab=correlations[5];
#else
    Mat n=correlate(fa.f[0],fb.f[0],shape),sa=correlate(fa.f[1],fb.f[0],shape),sb=correlate(fa.f[0],fb.f[1],shape),
        saa=correlate(fa.f[2],fb.f[0],shape),sbb=correlate(fa.f[0],fb.f[2],shape),sab=correlate(fa.f[1],fb.f[1],shape);
#endif
    Mat work(shape,CV_64F);double mincount=std::min(fa.count,fb.count),threshold=std::max(80.,.20*mincount);
    {G_TIMER(NCCReduce);
    for(int y=0;y<shape.height;y++)for(int x=0;x<shape.width;x++){
        double nn=n.at<double>(y,x);int dx=x>w-1?x-shape.width:x,dy=y>h-1?y-shape.height:y;
        if(std::abs(dx)>=w||std::abs(dy)>=h||nn<threshold){work.at<double>(y,x)=-INFINITY;continue;}
        double safe=std::max(nn,1.),aa=sa.at<double>(y,x),bb=sb.at<double>(y,x);
        double va=std::max(saa.at<double>(y,x)-aa*aa/safe,0.),vb=std::max(sbb.at<double>(y,x)-bb*bb/safe,0.);
        if(va/safe<=.0004||vb/safe<=.0004){work.at<double>(y,x)=-INFINITY;continue;}
        work.at<double>(y,x)=(sab.at<double>(y,x)-aa*bb/safe)/std::max(std::sqrt(va*vb),1e-9);
    }
    }
    G_TIMER(NCCPeaks);
    std::vector<Peak> peaks;
    for(int i=0;i<6;i++){
        double best;cv::Point p;cv::minMaxLoc(work,nullptr,&best,nullptr,&p);if(!std::isfinite(best))break;
        auto delta=[&](double prev,double next){double den=prev-2*best+next;return std::isfinite(den)&&std::abs(den)>1e-9?clip(.5*(prev-next)/den,-.5,.5):0.;};
        int dx=p.x>w-1?p.x-shape.width:p.x,dy=p.y>h-1?p.y-shape.height:p.y;
        double sx=delta(work.at<double>(p.y,(p.x+shape.width-1)%shape.width),work.at<double>(p.y,(p.x+1)%shape.width));
        double sy=delta(work.at<double>((p.y+shape.height-1)%shape.height,p.x),work.at<double>((p.y+1)%shape.height,p.x));
        peaks.push_back({dx+sx,dy+sy,best,n.at<double>(p),n.at<double>(p)/mincount});
        for(int y=0;y<shape.height;y++){int yy=y>h-1?y-shape.height:y;if(std::abs(yy-dy)>4)continue;
            for(int x=0;x<shape.width;x++){int xx=x>w-1?x-shape.width:x;if(std::abs(xx-dx)<=4)work.at<double>(y,x)=-INFINITY;}}
    }return peaks;
}
static bool plausible(const Matrix& g){
    for(double v:g.val)if(!std::isfinite(v))return false;
    Mat a=(cv::Mat_<double>(2,2)<<g(0,0),g(0,1),g(1,0),g(1,1));
    cv::SVD s(a,cv::SVD::NO_UV);return s.w.at<double>(1)>.5&&s.w.at<double>(0)<1.7&&cv::determinant(a)>0;
}

#include "bounded_motion.h"

#ifdef G_FAST_ACCEPT
#include "fast_translation.h"
#include "ic_affine.h"
#endif
extern "C" GContext* g_create(int optimized){try{return new GContext(optimized!=0);}catch(...){return nullptr;}}
extern "C" GContext* g_create_bounded(int optimized,int workers){if(workers<1||workers>4)return nullptr;try{return new GContext(optimized!=0,workers);}catch(...){return nullptr;}}
extern "C" void g_destroy(GContext* c){delete c;}
extern "C" const char* g_last_error(const GContext* c){return c?c->error.c_str():"null context";}
extern "C" int g_estimate(GContext* c,const float* aa,size_t as,const float* bb,size_t bs,int w,int h,int ecc,GResult* out){
    if(!c||!out)return -1;
    c->error.clear();c->json.clear();c->entries.clear();c->refinements.clear();c->fast_seeds.clear();c->trial_candidates.clear();c->fast_accepted=false;*out=GResult{};
    c->bounded=false;c->bounded_times.fill(0.);c->bounded_detail.fill(0.);c->preparation_ms.fill(0.);c->bounded_target_ready=false;c->selected_index=0;
    if(!aa||!bb||w<16||h<16||w>8192||h>8192||as<size_t(w)*4||bs<size_t(w)*4||as%4||bs%4){c->error="Invalid dimensions, pointer or float stride";return -1;}
    auto start=Clock::now();
#ifdef G_PROFILE
    internal_times.fill(0.);
#endif
    try{
        Mat a(h,w,CV_32F,const_cast<float*>(aa),as),b(h,w,CV_32F,const_cast<float*>(bb),bs);
        for(int y=0;y<h;y++)for(int x=0;x<w;x++)for(float v:{a.at<float>(y,x),b.at<float>(y,x)})if(!std::isfinite(v)||v<-1e-6||v>1+1e-6){c->error="Input must be finite float32 [0,1]";return -1;}
        c->geometry(h,w);
#ifdef G_FAST_ACCEPT
        if(ecc&&(fast_translation(*c,a,b,*out)||(G_FAST_PROFILE>=4&&fast_affine(*c,a,b,*out)))){
            out->total_ms=ms(start);out->coarse_ms=out->total_ms-out->ecc_ms;
#ifdef G_PROFILE
            c->internal=internal_times;
#endif
            return 0;
        }
        *out=GResult{};
#endif
        auto cs=coarse_candidates(*c,a,b);out->coarse_ms=ms(start);auto ncc_start=Clock::now();
        std::vector<Matrix> linears={ID};
        if(cs[0].origin!="flat_reject")for(auto& v:cs){Matrix g=v.g;g(0,2)=g(1,2)=0;bool duplicate=false;for(auto& l:linears)if(diff(g,l,true)<.005)duplicate=true;
            if(!duplicate){double cx=(w-1)/2.,cy=(h-1)/2.;g(0,2)=cx-g(0,0)*cx-g(0,1)*cy;g(1,2)=cy-g(1,0)*cx-g(1,1)*cy;linears.push_back(g);}}
        NCCFrame target;if(c->optimized)target=ncc_frame(b,c->mask,ncc_shape(w,h));
        Mat maskf;c->mask.convertTo(maskf,CV_32F,1./255);
        std::vector<std::vector<Candidate>> bylinear(linears.size());
        c->pool.run(linears.size(),[&](size_t i){
            Mat rotated,mf,ma;cv::warpAffine(a,rotated,mat(linears[i]),a.size());cv::warpAffine(maskf,mf,mat(linears[i]),a.size());cv::compare(mf,.99,ma,cv::CMP_GT);
            for(auto& p:ncc_candidates(rotated,b,ma,c->mask,c->optimized?&target:nullptr)){
                Matrix g=linears[i];g(0,2)+=p.dx;g(1,2)+=p.dy;bylinear[i].push_back({g,score(*c,a,b,g),0,1,p.value,int(i),"masked_linear_ncc",p});}
        });
        for(auto& list:bylinear)c->entries.insert(c->entries.end(),list.begin(),list.end());
        c->entries.push_back({cs[0].g,score(*c,a,b,cs[0].g),0,1,0,-1,"frequency_candidate"});
        std::stable_sort(c->entries.begin(),c->entries.end(),[](auto& a,auto& b){return a.stats.score>b.stats.score;});
        auto best=c->entries[0];out->ncc_ms=ms(ncc_start);auto ecc_start=Clock::now();
        std::unique_ptr<EccAffineWorkspace> ecc_work;
#ifdef G_SPECIALIZED_ECC
        if(ecc)ecc_work=std::make_unique<EccAffineWorkspace>(a,b,c->mask);
#endif
        if(ecc){c->refinements.resize(std::min(size_t(3),c->entries.size()));c->pool.run(c->refinements.size(),[&](size_t i){
            Refine r;Mat init;mat(c->entries[i].g).convertTo(init,CV_32F);
            try{r.cc=ecc_work?ecc_work->refine(init):cv::findTransformECCWithMask(a,b,c->mask,c->mask,init,cv::MOTION_AFFINE,{cv::TermCriteria::COUNT|cv::TermCriteria::EPS,50,1e-5},3);
                r.g=matrix(init);r.success=true;r.stats=score(*c,a,b,r.g,false,true);r.geometry=plausible(r.g)&&r.stats.overlap>=.20&&r.stats.span_x>=.18*w&&r.stats.span_y>=.18*h;
            }catch(const cv::Exception& e){r.success=false;r.error=e.what();}
            c->refinements[i]=r;
        });
        for(auto& r:c->refinements){if(r.success)out->ecc_successes++;if(r.success&&r.geometry&&r.stats.score>best.stats.score+.005){best.g=r.g;best.stats=r.stats;}}}
        out->ecc_ms=ms(ecc_start);std::memcpy(out->matrix,best.g.val,sizeof(out->matrix));out->stats=best.stats;
        out->valid=best.stats.overlap>=.20&&best.stats.ncc>=.65&&best.stats.mard<=.60&&best.stats.span_x>=.18*w&&best.stats.span_y>=.18*h;
        out->candidate_count=int(c->entries.size());out->ecc_attempts=int(c->refinements.size());out->total_ms=ms(start);
#ifdef G_PROFILE
        c->internal=internal_times;
#endif
        return 0;
    }catch(const std::exception& e){c->error=e.what();return -2;}
}
static void write_g(std::ostream& s,const Matrix& g){s<<'[';for(int i=0;i<6;i++){if(i)s<<',';s<<g.val[i];}s<<']';}
static void write_text(std::ostream& s,const std::string& v){s<<'"';for(unsigned char c:v){if(c=='"'||c=='\\')s<<'\\'<<c;else if(c=='\n')s<<"\\n";else if(c=='\r')s<<"\\r";else if(c=='\t')s<<"\\t";else if(c>=32)s<<c;}s<<'"';}
static void write_stats(std::ostream& s,const GStats& v){s<<"{\"score\":"<<v.score<<",\"ncc\":"<<v.ncc<<",\"overlap\":"<<v.overlap<<",\"mard\":"<<v.mard<<",\"mae\":"<<v.mae<<",\"span\":["<<v.span_x<<','<<v.span_y<<"]}";}
extern "C" const char* g_diagnostics_json(GContext* c){
    if(!c)return "{}";std::ostringstream s;s<<std::setprecision(17)<<'{';
    s<<"\"algorithm\":\""<<(c->bounded?"bounded_no_ecc":"original_G")<<"\",\"selected_candidate_index\":"<<c->selected_index<<',';
    s<<"\"bounded_stage_ms\":["<<c->bounded_times[0]<<','<<c->bounded_times[1]<<','<<c->bounded_times[2]<<"],";
    s<<"\"fma_enabled\":"<<(G_FMA_ENABLED?"true":"false")<<",\"cpu_tune\":\""<<G_CPU_TUNE_NAME<<"\",\"opencv_internal_threads\":"<<cv::getNumThreads()<<',';
    s<<"\"bounded_workers\":"<<c->bounded_pool.thread_ids().size()<<",\"compensated_mard\":"<<c->compensated_mard<<',';
    s<<"\"lk_work\":{\"forward_points\":"<<c->bounded_lk_forward<<",\"reverse_points\":"<<c->bounded_lk_reverse<<"},";
    s<<"\"preparation_ms\":[";for(size_t i=0;i<c->preparation_ms.size();++i){if(i)s<<',';s<<c->preparation_ms[i];}s<<"],";
    s<<"\"experimental_fast_accepted\":"<<(c->fast_accepted?"true":"false")<<",\"build_workers\":"<<G_WORKERS<<",\"ncc_backend\":"<<G_NCC_BACKEND<<',';
#ifdef G_FAST_ACCEPT
    s<<"\"fast_profile\":"<<G_FAST_PROFILE<<',';
#else
    s<<"\"fast_profile\":0,";
#endif
#ifdef G_NCC_BATCHED
    s<<"\"batched_ncc\":true,";
#else
    s<<"\"batched_ncc\":false,";
#endif
#ifdef G_DIRECT_MAGNITUDE
    s<<"\"direct_magnitude\":true,";
#else
    s<<"\"direct_magnitude\":false,";
#endif
    s<<"\"experimental_candidates\":[";for(size_t i=0;i<c->trial_candidates.size();++i){if(i)s<<',';auto& e=c->trial_candidates[i];s<<"{\"origin\":\""<<e.origin<<"\",\"G\":";write_g(s,e.g);s<<",\"stats\":";write_stats(s,e.stats);s<<'}';}s<<"],";
#ifdef G_PROFILE
    s<<"\"internal_ms_last_call\":{";for(int i=0;i<InternalCount;i++){if(i)s<<',';s<<'"'<<stage_names[i]<<"\":"<<c->internal[i];}s<<"},";
#endif
    s<<"\"initial_candidate_index\":0,\"mask_width\":"<<c->w<<",\"mask_height\":"<<c->h<<",\"mask_count\":"<<c->mask_count<<",\"candidates\":[";
    for(size_t i=0;i<c->entries.size();i++){if(i)s<<',';auto& e=c->entries[i];s<<"{\"G\":";write_g(s,e.g);s<<",\"score\":"<<e.stats.score<<",\"stats\":";write_stats(s,e.stats);s<<",\"origin\":\""<<e.origin<<"\",\"linear\":"<<e.linear;
        if(e.linear>=0)s<<",\"peak\":{\"shift\":["<<e.measurement.dx<<','<<e.measurement.dy<<"],\"ncc\":"<<e.measurement.value<<",\"support\":"<<e.measurement.support<<",\"support_fraction\":"<<e.measurement.fraction<<'}';s<<'}';}
    s<<"],\"ecc\":[";for(size_t i=0;i<c->refinements.size();i++){if(i)s<<',';auto& e=c->refinements[i];s<<"{\"success\":"<<(e.success?"true":"false")<<",\"geometry\":"<<(e.geometry?"true":"false");if(e.success){s<<",\"G\":";write_g(s,e.g);s<<",\"cc\":"<<e.cc<<",\"stats\":";write_stats(s,e.stats);}else{s<<",\"error\":";write_text(s,e.error);}s<<'}';}s<<"]}";c->json=s.str();return c->json.c_str();
}
extern "C" int g_copy_background_mask(const GContext* c,unsigned char* dst,size_t stride){
    if(!c||!dst||c->mask.empty()||stride<size_t(c->w))return -1;
    for(int y=0;y<c->h;y++)std::memcpy(dst+y*stride,c->mask.ptr(y),c->w);return 0;
}
extern "C" int g_dense_field(const double* g,int w,int h,float* out,size_t stride){
    if(!g||!out||w<1||h<1||stride<size_t(w)*8||stride%4)return -1;for(int k=0;k<6;k++)if(!std::isfinite(g[k]))return -1;
    for(int y=0;y<h;y++){float* row=reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(out)+y*stride);for(int x=0;x<w;x++){row[2*x]=float((g[0]-1)*x+g[1]*y+g[2]);row[2*x+1]=float(g[3]*x+(g[4]-1)*y+g[5]);}}return 0;
}
