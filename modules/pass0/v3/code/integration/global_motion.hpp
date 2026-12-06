#pragma once
#include "g_cpu.h"
#include "android_hint.h"
#include <chrono>
#include <memory>
#include <stdexcept>
// Construct/destroy on the same stream thread. Host owns the frame cadence.
// No concurrent calls on one instance. Hint support is optional.
class GlobalMotion {
    std::unique_ptr<GContext,decltype(&g_destroy)> ctx{g_create_bounded(1,1),g_destroy};
    std::unique_ptr<AndroidHint> hint;
public:
    explicit GlobalMotion(bool use_hint=false,int64_t target_ns=500000){
        if(!ctx)throw std::runtime_error("Cannot create G context");
        if(use_hint){int tid=0;g_bounded_thread_ids(ctx.get(),&tid,1);
            hint.reset(new AndroidHint(true,target_ns,{tid}));}
    }
    // rc: -1/-2 estimator error, 0 no eligible prior, 1 usable global prior.
    int estimate(const float* a,size_t sa,const float* b,size_t sb,
                 int w4,int h4,int w3,int h3,GResult& result,GPass1Prior& prior){
        auto start=std::chrono::steady_clock::now();
        int rc=g_estimate_bounded(ctx.get(),a,sa,b,sb,w4,h4,&result);
        int available=g_prepare_pass1_prior(rc==0?&result:nullptr,w4,h4,w3,h3,&prior);
        if(hint)hint->report(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-start).count());
        return rc==0?available:rc;
    }
    const char* error()const{return g_last_error(ctx.get());}
};
