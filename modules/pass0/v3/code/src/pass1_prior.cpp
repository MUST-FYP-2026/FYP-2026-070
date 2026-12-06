#include "g_cpu.h"
#include <cmath>
#include <limits>

extern "C" int g_prepare_pass1_prior(const GResult* result, int sw, int sh,
                                      int dw, int dh, GPass1Prior* out) {
    if (!out) return -1;
    // Read before clearing, including the case of overlapping caller storage.
    GResult r{};
    if (result) r = *result;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    *out = {};
    for (int i=0; i<6; ++i) out->forward[i]=out->derived_reverse[i]=nan;
    if (!result || sw<16 || sh<16 || dw<5 || dh<5) return -1;
    out->width=dw; out->height=dh;
    if (!r.valid) return 0;
    for (double x:r.matrix) if (!std::isfinite(x)) return -1;
    const double* g=r.matrix;
    const double det=g[0]*g[4]-g[1]*g[3];
    const double norm=std::fmax(std::fmax(std::abs(g[0]),std::abs(g[1])),
                               std::fmax(std::abs(g[3]),std::abs(g[4])));
    if (!std::isfinite(det) || norm==0 || std::abs(det)<=1e-12*norm*norm) return -1;
    const double sx=double(dw)/sw, sy=double(dh)/sh;
    const double tx=(sx-1)*.5, ty=(sy-1)*.5;
    // C G C^-1, C maps source centres to resized centres. Non-square resize
    // changes the off-diagonal coefficients, not just the translation.
    double f[6]={g[0],g[1]*sx/sy,0,g[3]*sy/sx,g[4],0};
    f[2]=sx*g[2]+tx-f[0]*tx-f[1]*ty;
    f[5]=sy*g[5]+ty-f[3]*tx-f[4]*ty;
    const double d=f[0]*f[4]-f[1]*f[3];
    double b[6]={f[4]/d,-f[1]/d,0,-f[3]/d,f[0]/d,0};
    b[2]=-b[0]*f[2]-b[1]*f[5]; b[5]=-b[3]*f[2]-b[4]*f[5];
    for (int i=0;i<6;++i) if (!std::isfinite(f[i]) || !std::isfinite(b[i])) return -1;
    for (int i=0;i<6;++i) {out->forward[i]=f[i];out->derived_reverse[i]=b[i];}
    out->usable=1;
    return 1;
}
