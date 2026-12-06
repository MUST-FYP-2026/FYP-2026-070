#include "protocol.h"
#include "pass0_user/pass0_api.h"
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <poll.h>
#include <unistd.h>
#include <dlfcn.h>
#include <signal.h>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cmath>
#include <vector>
#include <string>
#include <stdexcept>
#include <limits>
#include <algorithm>
static volatile sig_atomic_t stopped=0;
static void stop(int) { stopped=1; }
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec/1e9; }
template<class T> T symbol(void* lib,const char* name) { void* p=dlsym(lib,name); if(!p) throw std::runtime_error(std::string("missing symbol: ")+name); return reinterpret_cast<T>(p); }
static bool receive(int fd,void* data,size_t bytes,double deadline) {
    auto p=static_cast<unsigned char*>(data);
    while(bytes && !stopped && now()<deadline) {
        pollfd pf{fd,POLLIN,0}; int rc=poll(&pf,1,100);
        if(rc<0 && errno==EINTR) continue;
        if(rc<0) throw std::runtime_error("poll failed");
        if(!rc) continue;
        ssize_t n=recv(fd,p,bytes,0);
        if(n<=0) return false;
        bytes-=size_t(n); p+=n;
    }
    return bytes==0;
}
int main(int argc,char** argv) {
    if(argc!=4) { fprintf(stderr,"Usage: pass0_runner plugin.so duration_seconds results_directory\n"); return 2; }
    const bool automatic=!strcmp(argv[2],"auto");
    char* end=nullptr; double duration=automatic ? 0 : strtod(argv[2],&end);
    if(!automatic && (!end || *end || !std::isfinite(duration)||duration<=0||duration>300)) return 2;
    signal(SIGINT,stop); signal(SIGTERM,stop); signal(SIGPIPE,SIG_IGN);
    int listener=-1,client=-1; FILE* csv=nullptr; FILE* dataset=nullptr; FourierNccStream* ctx=nullptr;
    decltype(&fourier_ncc_destroy) destroy=nullptr;
    bool ownsTrigger=false; std::string run;
    uint64_t frames=0,estimates=0,errors=0,dropped=0,lastSeq=0,lastStamp=0;
    double sumAlgo=0,maxAlgo=0; std::string reason="completed"; int result=0;
    std::vector<unsigned char> previous;
    std::vector<double> window;
    unsigned moving=0,stable=0; double previousMedian=0;
    try {
        void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
        if(!lib) throw std::runtime_error(dlerror());
        auto create=symbol<decltype(&fourier_ncc_create)>(lib,"fourier_ncc_create");
        destroy=symbol<decltype(destroy)>(lib,"fourier_ncc_destroy");
        auto reset=symbol<decltype(&fourier_ncc_reset)>(lib,"fourier_ncc_reset");
        auto push=symbol<decltype(&fourier_ncc_push_u8)>(lib,"fourier_ncc_push_u8");
        ctx=create(); if(!ctx) throw std::runtime_error("plugin create failed");
        listener=socket(AF_INET,SOCK_STREAM|SOCK_CLOEXEC,0); if(listener<0) throw std::runtime_error("socket failed");
        int yes=1; setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));
        sockaddr_in addr{}; addr.sin_family=AF_INET; addr.sin_port=htons(kPort); addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
        if(bind(listener,(sockaddr*)&addr,sizeof(addr))||listen(listener,1)) throw std::runtime_error("port busy: another test may be running");
        std::string pattern=std::string(argv[3])+"/run_XXXXXX";
        std::vector<char> path(pattern.begin(),pattern.end()); path.push_back(0);
        if(!mkdtemp(path.data())) throw std::runtime_error("cannot create run directory");
        run=path.data();
        csv=fopen((run+"/frames.csv").c_str(),"w"); if(!csv) throw std::runtime_error("cannot open CSV");
        if(automatic) { dataset=fopen((run+"/dataset.bin").c_str(),"wb"); if(!dataset) throw std::runtime_error("cannot open dataset"); }
        fprintf(csv,"sequence,timestamp_ns,dt_ms,width,height,status,capture_ms,algorithm_ms,m00,m01,m02,m10,m11,m12\n");
        FILE* flag=fopen(kTrigger,"w"); if(!flag) throw std::runtime_error("cannot write trigger");
        fprintf(flag,"%d\n",getpid()); fclose(flag); chmod(kTrigger,0666); ownsTrigger=true;
        printf("READY: bring the game to foreground; waiting up to 30 seconds.\nRESULT_DIR=%s\n",run.c_str()); fflush(stdout);
        double waitEnd=now()+30;
        while(!stopped && now()<waitEnd) {
            pollfd p{listener,POLLIN,0}; if(poll(&p,1,100)>0) { client=accept4(listener,nullptr,nullptr,SOCK_CLOEXEC); break; }
        }
        if(client<0) throw std::runtime_error("no game connection within 30 seconds");
        double deadline=automatic ? now()+30 : now()+duration; uint32_t oldW=0,oldH=0;
        while(!stopped && now()<deadline) {
            FrameHeader hdr{};
            if(!receive(client,&hdr,sizeof(hdr),deadline)) { if(now()<deadline&&!stopped) reason="disconnected"; break; }
            if(hdr.magic!=kMagic||hdr.version!=1||hdr.width<16||hdr.height<16||hdr.width>2048||hdr.height>2048||hdr.bytes!=hdr.width*hdr.height)
                throw std::runtime_error("invalid frame header");
            std::vector<unsigned char> gray(hdr.bytes);
            if(!receive(client,gray.data(),gray.size(),deadline)) break;
            if(automatic) {
                deadline=now()+30; // Inactivity timeout, NOT the test duration.
                if(hdr.width==oldW && hdr.height==oldH && previous.size()==gray.size()) {
                    uint64_t delta=0; for(size_t i=0;i<gray.size();++i) delta+=std::abs(int(gray[i])-int(previous[i]));
                    if(double(delta)/gray.size()>0.5) ++moving;
                }
                previous=gray;
                if(fwrite(&hdr,1,sizeof(hdr),dataset)!=sizeof(hdr)||fwrite(gray.data(),1,gray.size(),dataset)!=gray.size()) throw std::runtime_error("dataset write failed");
            }
            if(lastSeq && (hdr.sequence<=lastSeq || hdr.timestamp_ns<=lastStamp)) throw std::runtime_error("non-monotonic frame");
            if(lastSeq) dropped+=hdr.sequence-lastSeq-1;
            if(hdr.width!=oldW||hdr.height!=oldH) { reset(ctx); oldW=hdr.width; oldH=hdr.height; }
            double matrix[6]; for(double& v:matrix) v=std::numeric_limits<double>::quiet_NaN();
            double t=now(); int status=push(ctx,gray.data(),hdr.width,hdr.width,hdr.height,matrix); double ms=(now()-t)*1000;
            bool finite=true; for(double v:matrix) finite=finite&&std::isfinite(v);
            if(status==1 && !finite) status=-3;
            ++frames; if(status==1) ++estimates; else if(status!=0) ++errors;
            sumAlgo+=ms; if(ms>maxAlgo) maxAlgo=ms;
            double dt=lastStamp ? double(hdr.timestamp_ns-lastStamp)/1e6 : 0;
            fprintf(csv,"%llu,%llu,%.6f,%u,%u,%d,%.6f,%.6f",(unsigned long long)hdr.sequence,(unsigned long long)hdr.timestamp_ns,dt,hdr.width,hdr.height,status,hdr.capture_ms,ms);
            for(double v:matrix) fprintf(csv,",%.10g",v); fputc('\n',csv);
            if(frames<=2) {
                std::string filename=run+"/input_"+std::to_string(frames)+".pgm";
                FILE* img=fopen(filename.c_str(),"wb"); if(!img) throw std::runtime_error("cannot save sample");
                fprintf(img,"P5\n%u %u\n255\n",hdr.width,hdr.height);
                if(fwrite(gray.data(),1,gray.size(),img)!=gray.size()) { fclose(img); throw std::runtime_error("sample write failed"); } fclose(img);
            }
            lastSeq=hdr.sequence; lastStamp=hdr.timestamp_ns;
            if(automatic) {
                window.push_back(ms);
                if(window.size()==32) {
                    std::sort(window.begin(),window.end()); double median=window[16];
                    stable=previousMedian>0 && std::abs(median-previousMedian)/previousMedian<0.15 ? stable+1 : 0;
                    previousMedian=median; window.clear(); fflush(csv);
                    printf("PROGRESS frames=%llu moving=%u stable_windows=%u median_ms=%.3f\n",(unsigned long long)frames,moving,stable,median); fflush(stdout);
                    if(frames>=128 && moving>=32 && stable>=3) { reason="sample_ready"; break; }
                }
                if(frames>=1024) { reason=moving>=32 ? "sample_ready_max_frames" : "insufficient_motion"; break; }
            }
        }
        if(stopped) reason="stopped";
        if(frames<2||!estimates||errors||reason=="disconnected") result=1;
        if(automatic && reason!="sample_ready" && reason!="sample_ready_max_frames") result=1;
    } catch(const std::exception& e) { fprintf(stderr,"ERROR: %s\n",e.what()); reason="error"; result=1; }
    if(ownsTrigger) unlink(kTrigger);
    if(client>=0) close(client); if(listener>=0) close(listener);
    if(csv && fclose(csv)!=0) { result=1; reason="csv_write_error"; }
    if(dataset && fclose(dataset)!=0) { result=1; reason="dataset_write_error"; }
    if(ctx&&destroy) destroy(ctx);
    if(!run.empty()) {
        FILE* summary=fopen((run+"/summary.json").c_str(),"w");
        if(summary) { fprintf(summary,"{\"reason\":\"%s\",\"frames\":%llu,\"estimates\":%llu,\"errors\":%llu,\"transport_skipped\":%llu,\"algorithm_mean_ms\":%.6f,\"algorithm_max_ms\":%.6f,\"exit_code\":%d}\n",reason.c_str(),(unsigned long long)frames,(unsigned long long)estimates,(unsigned long long)errors,(unsigned long long)dropped,frames?sumAlgo/frames:0,maxAlgo,result); fclose(summary); }
        else result=1;
    }
    printf("DONE reason=%s frames=%llu estimates=%llu errors=%llu skipped=%llu mean_ms=%.3f max_ms=%.3f\n",reason.c_str(),(unsigned long long)frames,(unsigned long long)estimates,(unsigned long long)errors,(unsigned long long)dropped,frames?sumAlgo/frames:0,maxAlgo);
    return result;
}
