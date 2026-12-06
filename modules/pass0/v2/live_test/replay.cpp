// Independent verifier: the optimizer may change only its algorithm source.
#include "protocol.h"
#include "pass0_user/pass0_api.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <vector>
#include <array>
#include <stdexcept>
#include <algorithm>
#include <memory>
struct Frame { FrameHeader h; std::vector<unsigned char> gray; };
struct Output { int status; std::array<double,6> m; };
static double alignmentError(const Frame& previous,const Frame& current,const Output& out) {
    if(out.status!=1 || previous.h.width!=current.h.width || previous.h.height!=current.h.height) return 0;
    int w=current.h.width,h=current.h.height; double sum=0; int count=0;
    for(int y=h/8;y<h-h/8;++y) for(int x=w/8;x<w-w/8;++x) {
        double u=out.m[0]*x+out.m[1]*y+out.m[2];
        double v=out.m[3]*x+out.m[4]*y+out.m[5];
        int ix=int(std::floor(u)),iy=int(std::floor(v));
        if(ix<0||iy<0||ix+1>=w||iy+1>=h) continue;
        double fx=u-ix,fy=v-iy;
        const auto& b=current.gray;
        double pixel=(1-fx)*(1-fy)*b[size_t(iy)*w+ix]+fx*(1-fy)*b[size_t(iy)*w+ix+1]
                    +(1-fx)*fy*b[size_t(iy+1)*w+ix]+fx*fy*b[size_t(iy+1)*w+ix+1];
        sum+=std::abs(double(previous.gray[size_t(y)*w+x])-pixel); ++count;
    }
    return count ? sum/count : 255;
}
struct Plugin {
    void* lib;
    decltype(&fourier_ncc_create) create;
    decltype(&fourier_ncc_destroy) destroy;
    decltype(&fourier_ncc_reset) reset;
    decltype(&fourier_ncc_push_u8) push;
    template<class T> T get(const char* s) { auto p=dlsym(lib,s); if(!p) throw std::runtime_error(s); return (T)p; }
    Plugin(const char* p) {
        lib=dlopen(p,RTLD_NOW|RTLD_LOCAL); if(!lib) throw std::runtime_error(dlerror());
        create=get<decltype(create)>("fourier_ncc_create"); destroy=get<decltype(destroy)>("fourier_ncc_destroy");
        reset=get<decltype(reset)>("fourier_ncc_reset"); push=get<decltype(push)>("fourier_ncc_push_u8");
    }
};
static double discrepancy(const Output& a,const Output& b,int w,int h) {
    if(a.status!=b.status || (b.status!=0 && b.status!=1)) return 1e30;
    if(b.status==0) return 0;
    for(double v:b.m) if(!std::isfinite(v)) return 1e30;
    double worst=0;
    for(auto p: {std::pair{0.,0.},std::pair{double(w-1),0.},std::pair{0.,double(h-1)},std::pair{double(w-1),double(h-1)},std::pair{(w-1)*.5,(h-1)*.5}}) {
        double dx=(a.m[0]-b.m[0])*p.first+(a.m[1]-b.m[1])*p.second+a.m[2]-b.m[2];
        double dy=(a.m[3]-b.m[3])*p.first+(a.m[4]-b.m[4])*p.second+a.m[5]-b.m[5];
        worst=std::max(worst,std::hypot(dx,dy));
    }
    return worst;
}
struct Run { std::vector<Output> output; std::vector<double> ms; double worst=0,quality=0; unsigned estimates=0; };
static Run run(Plugin& p,const std::vector<Frame>& frames,const std::vector<Output>* ref) {
    std::unique_ptr<FourierNccStream,decltype(p.destroy)> ctx(p.create(),p.destroy);
    if(!ctx) throw std::runtime_error("create failed");
    Run r; uint32_t w=0,h=0;
    for(size_t i=0;i<frames.size();++i) {
        const auto& f=frames[i];
        if(w!=f.h.width||h!=f.h.height) { p.reset(ctx.get()); w=f.h.width; h=f.h.height; }
        Output out{}; out.m.fill(NAN);
        auto t=std::chrono::steady_clock::now();
        out.status=p.push(ctx.get(),f.gray.data(),w,w,h,out.m.data());
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
        if(out.status!=0 && out.status!=1) throw std::runtime_error("algorithm returned error");
        if(out.status==1) {
            for(double v:out.m) if(!std::isfinite(v)) throw std::runtime_error("nonfinite matrix");
            ++r.estimates; r.ms.push_back(ms);
            if(i>0) r.quality+=alignmentError(frames[i-1],f,out);
        }
        if(ref) r.worst=std::max(r.worst,discrepancy((*ref)[i],out,w,h));
        r.output.push_back(out);
    }
    if(!r.estimates) throw std::runtime_error("no estimates");
    r.quality/=r.estimates; return r;
}
static double quantile(std::vector<double> x,double q) { std::sort(x.begin(),x.end()); return x[size_t((x.size()-1)*q)]; }
int main(int argc,char** argv) {
    if(argc!=6) { fprintf(stderr,"Usage: replay original.so best.so candidate.so dataset.bin repetitions\n"); return 2; }
    try {
        std::vector<Frame> frames; FILE* f=fopen(argv[4],"rb"); if(!f) throw std::runtime_error("dataset missing");
        while(true) {
            Frame fr{}; size_t n=fread(&fr.h,1,sizeof(fr.h),f); if(!n) break;
            if(n!=sizeof(fr.h)||fr.h.magic!=kMagic||fr.h.version!=1||fr.h.width<16||fr.h.height<16||fr.h.width>2048||fr.h.height>2048||fr.h.bytes!=fr.h.width*fr.h.height) throw std::runtime_error("bad dataset header");
            fr.gray.resize(fr.h.bytes);
            if(fread(fr.gray.data(),1,fr.gray.size(),f)!=fr.gray.size()) throw std::runtime_error("truncated dataset");
            frames.push_back(std::move(fr)); if(frames.size()>4096) throw std::runtime_error("dataset too large");
        }
        fclose(f); if(frames.size()<2) throw std::runtime_error("insufficient frames");
        int repeats=atoi(argv[5]); if(repeats<1||repeats>20) throw std::runtime_error("invalid repeats");
        Plugin original(argv[1]),best(argv[2]),candidate(argv[3]);
        Run reference=run(original,frames,nullptr); // Warm both candidates before timed comparisons.
        run(best,frames,&reference.output); run(candidate,frames,&reference.output);
        double worst=0;
        printf("{\"frames\":%zu,\"reference_alignment_error\":%.6f,\"pairs\":[",frames.size(),reference.quality); fflush(stdout);
        for(int i=0;i<repeats;++i) {
            Run a,b;
            if(i%2==0) { a=run(best,frames,&reference.output); b=run(candidate,frames,&reference.output); }
            else { b=run(candidate,frames,&reference.output); a=run(best,frames,&reference.output); }
            worst=std::max(worst,std::max(a.worst,b.worst));
            printf("%s{\"best_median_ms\":%.6f,\"candidate_median_ms\":%.6f,\"best_p95_ms\":%.6f,\"candidate_p95_ms\":%.6f,\"best_alignment_error\":%.6f,\"candidate_alignment_error\":%.6f}",i?",":"",quantile(a.ms,.5),quantile(b.ms,.5),quantile(a.ms,.95),quantile(b.ms,.95),a.quality,b.quality); fflush(stdout);
        }
        printf("],\"max_matrix_displacement_px\":%.10g}\n",worst);
        return worst<=2.0 ? 0 : 1;
    } catch(const std::exception& e) { fprintf(stderr,"ERROR: %s\n",e.what()); return 2; }
}
