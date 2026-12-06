#include "protocol.h"
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <android/log.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <errno.h>
#include <cstring>
#include <vector>
#include <mutex>
#include <algorithm>

#define INFO(...) __android_log_print(ANDROID_LOG_INFO,"Pass0Capture",__VA_ARGS__)
using Next = void*(*)(void*, const char*);
using Swap = EGLBoolean(*)(EGLDisplay,EGLSurface);
using Damage = EGLBoolean(*)(EGLDisplay,EGLSurface,const EGLint*,EGLint);
static Swap realSwap;
static Damage realKhr, realExt;
static std::mutex gate;
static uint64_t nowNs() { timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return uint64_t(t.tv_sec)*1000000000ULL+t.tv_nsec; }

// All state we modify is restored, including separate READ/DRAW bindings,
// PBOs, pixel-store state and scissor (which otherwise clips blits).
struct State {
    GLint read,draw,tex,pack,unpack,align,row,skipRows,skipPixels; GLboolean scissor;
    State() {
        glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING,&read); glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING,&draw);
        glGetIntegerv(GL_TEXTURE_BINDING_2D,&tex);
        glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING,&pack); glGetIntegerv(GL_PIXEL_UNPACK_BUFFER_BINDING,&unpack);
        glGetIntegerv(GL_PACK_ALIGNMENT,&align); glGetIntegerv(GL_PACK_ROW_LENGTH,&row);
        glGetIntegerv(GL_PACK_SKIP_ROWS,&skipRows); glGetIntegerv(GL_PACK_SKIP_PIXELS,&skipPixels);
        scissor=glIsEnabled(GL_SCISSOR_TEST); glDisable(GL_SCISSOR_TEST);
        glBindBuffer(GL_PIXEL_PACK_BUFFER,0); glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);
        glPixelStorei(GL_PACK_ALIGNMENT,1); glPixelStorei(GL_PACK_ROW_LENGTH,0);
        glPixelStorei(GL_PACK_SKIP_ROWS,0); glPixelStorei(GL_PACK_SKIP_PIXELS,0);
    }
    ~State() {
        glBindFramebuffer(GL_READ_FRAMEBUFFER,read); glBindFramebuffer(GL_DRAW_FRAMEBUFFER,draw);
        glBindTexture(GL_TEXTURE_2D,tex);
        glBindBuffer(GL_PIXEL_PACK_BUFFER,pack); glBindBuffer(GL_PIXEL_UNPACK_BUFFER,unpack);
        glPixelStorei(GL_PACK_ALIGNMENT,align); glPixelStorei(GL_PACK_ROW_LENGTH,row);
        glPixelStorei(GL_PACK_SKIP_ROWS,skipRows); glPixelStorei(GL_PACK_SKIP_PIXELS,skipPixels);
        if(scissor) glEnable(GL_SCISSOR_TEST);
    }
};
struct Capture {
    int fd=-1,w=0,h=0; GLuint tex=0,fbo=0;
    EGLContext context=EGL_NO_CONTEXT; EGLSurface surface=EGL_NO_SURFACE;
    uint64_t nextCheck=0,seq=0; size_t pending=0;
    std::vector<unsigned char> rgba,packet;
    void disconnect() { if(fd>=0) close(fd); fd=-1; pending=0; surface=EGL_NO_SURFACE; }
    bool flush() {
        while(pending<packet.size()) {
            ssize_t n=send(fd,packet.data()+pending,packet.size()-pending,MSG_DONTWAIT|MSG_NOSIGNAL);
            if(n>0) pending+=size_t(n);
            else if(n<0 && errno==EINTR) continue;
            else if(n<0 && (errno==EAGAIN||errno==EWOULDBLOCK)) return false;
            else { disconnect(); return false; }
        }
        return true;
    }
    void frame(EGLDisplay dpy,EGLSurface surf) {
        uint64_t stamp=nowNs();
        if(stamp>=nextCheck) {
            nextCheck=stamp+100000000ULL;
            if(access(kTrigger,F_OK)!=0) { disconnect(); return; }
            if(fd<0) {
                fd=socket(AF_INET,SOCK_STREAM|SOCK_CLOEXEC|SOCK_NONBLOCK,0);
                if(fd<0) return;
                sockaddr_in addr{}; addr.sin_family=AF_INET; addr.sin_port=htons(kPort); addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
                if(connect(fd,(sockaddr*)&addr,sizeof(addr))<0 && errno!=EINPROGRESS) { disconnect(); return; }
                packet.clear(); pending=0; seq=0; surface=surf;
                INFO("connected to test runner");
            }
        }
        if(fd<0) return;
        ++seq; // Gaps in the receiver's sequence expose transport backpressure.
        if(!flush()) return;
        EGLint width=0,height=0;
        if(!eglQuerySurface(dpy,surf,EGL_WIDTH,&width)||!eglQuerySurface(dpy,surf,EGL_HEIGHT,&height)) return;
        // Ignore portrait launcher/splash surfaces; game surfaces can be recreated.
        if(width<height || width<256 || height<256 || width>16384 || height>16384) return;
        EGLContext current=eglGetCurrentContext();
        if(current==EGL_NO_CONTEXT) return;
        State saved;
        if(current!=context) {
            // Old context names must never be deleted in another context.
            tex=fbo=0; w=h=0; context=current;
        }
        if(width!=w || height!=h) {
            if(tex) glDeleteTextures(1,&tex); if(fbo) glDeleteFramebuffers(1,&fbo);
            glGenTextures(1,&tex); glBindTexture(GL_TEXTURE_2D,tex);
            int levels=1; for(int n=std::max(width,height); n>1; n>>=1) ++levels;
            glTexStorage2D(GL_TEXTURE_2D,levels,GL_RGBA8,width,height);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glGenFramebuffers(1,&fbo); w=width; h=height;
            INFO("capture surface %dx%d; mip4 %dx%d",w,h,w>>4,h>>4);
        }
        glBindFramebuffer(GL_READ_FRAMEBUFFER,0);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER,fbo);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex,0);
        if(glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE) { disconnect(); return; }
        glBlitFramebuffer(0,0,w,h,0,0,w,h,GL_COLOR_BUFFER_BIT,GL_NEAREST);
        glBindTexture(GL_TEXTURE_2D,tex); glGenerateMipmap(GL_TEXTURE_2D);
        glBindFramebuffer(GL_READ_FRAMEBUFFER,fbo);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex,4);
        if(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE) { disconnect(); return; }
        const int mw=w>>4,mh=h>>4;
        rgba.resize(size_t(mw)*mh*4);
        glReadPixels(0,0,mw,mh,GL_RGBA,GL_UNSIGNED_BYTE,rgba.data());
        packet.resize(sizeof(FrameHeader)+size_t(mw)*mh);
        unsigned char* gray=packet.data()+sizeof(FrameHeader);
        for(int y=0;y<mh;++y) for(int x=0;x<mw;++x) {
            const unsigned char* p=rgba.data()+(size_t(mh-1-y)*mw+x)*4;
            gray[size_t(y)*mw+x]=(77u*p[0]+150u*p[1]+29u*p[2]+128u)>>8;
        }
        FrameHeader hdr{kMagic,1,uint32_t(mw),uint32_t(mh),uint32_t(mw*mh),0,seq,stamp,double(nowNs()-stamp)/1e6};
        memcpy(packet.data(),&hdr,sizeof(hdr)); pending=0; flush();
    }
};
static Capture capture;
static void onFrame(EGLDisplay d,EGLSurface s) {
    std::unique_lock<std::mutex> lock(gate,std::try_to_lock);
    if(!lock.owns_lock()) return;
    try { capture.frame(d,s); } catch(...) { capture.disconnect(); INFO("capture exception; disconnected"); }
}
static EGLBoolean swapHook(EGLDisplay d,EGLSurface s) { onFrame(d,s); return realSwap(d,s); }
static EGLBoolean khrHook(EGLDisplay d,EGLSurface s,const EGLint* r,EGLint n) { onFrame(d,s); return realKhr(d,s,r,n); }
static EGLBoolean extHook(EGLDisplay d,EGLSurface s,const EGLint* r,EGLint n) { onFrame(d,s); return realExt(d,s,r,n); }
extern "C" __attribute__((visibility("default"))) void* AndroidGLESLayer_Initialize(void*,Next) {
    INFO("Pass0 realtime host v1 initialized"); return nullptr;
}
extern "C" __attribute__((visibility("default"))) void* AndroidGLESLayer_GetProcAddress(const char* name,void* next) {
    if(!strcmp(name,"eglSwapBuffers")) { realSwap=(Swap)next; return (void*)swapHook; }
    if(!strcmp(name,"eglSwapBuffersWithDamageKHR")) { realKhr=(Damage)next; return (void*)khrHook; }
    if(!strcmp(name,"eglSwapBuffersWithDamageEXT")) { realExt=(Damage)next; return (void*)extHook; }
    return next;
}
