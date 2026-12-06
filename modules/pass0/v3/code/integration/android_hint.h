#pragma once
// Optional host integration of the Android workload hint API. This is not a
// frequency lock, and an available symbol does not imply an accepted session.
#include <cstdint>
#include <string>
#include <vector>
#ifdef __ANDROID__
#include <dlfcn.h>
#include <dirent.h>
#include <cstdlib>
#endif
class AndroidHint {
    void* library=nullptr;void* session=nullptr;
    int (*report_fn)(void*,int64_t)=nullptr;
    void (*close_fn)(void*)=nullptr;
public:
    AndroidHint(const AndroidHint&)=delete;
    AndroidHint& operator=(const AndroidHint&)=delete;
    std::string status="disabled";int failures=0;std::vector<int32_t> tids;
    explicit AndroidHint(bool enabled,int64_t target_ns,const std::vector<int32_t>& worker_ids):tids(worker_ids){
        if(!enabled)return;
#ifdef __ANDROID__
        library=dlopen("libandroid.so",RTLD_NOW|RTLD_LOCAL);
        if(!library){status="library_unavailable";return;}
        auto manager_fn=reinterpret_cast<void*(*)()>(dlsym(library,"APerformanceHint_getManager"));
        auto create_fn=reinterpret_cast<void*(*)(void*,const int32_t*,size_t,int64_t)>(dlsym(library,"APerformanceHint_createSession"));
        report_fn=reinterpret_cast<int(*)(void*,int64_t)>(dlsym(library,"APerformanceHint_reportActualWorkDuration"));
        close_fn=reinterpret_cast<void(*)(void*)>(dlsym(library,"APerformanceHint_closeSession"));
        if(!manager_fn||!create_fn||!report_fn||!close_fn){status="api_unavailable";return;}
        auto manager=manager_fn();if(!manager){status="manager_unavailable";return;}
        if(tids.empty()){status="no_threads";return;}
        session=create_fn(manager,tids.data(),tids.size(),target_ns);
        status=session?"session_created":"session_rejected";
#else
        status="not_android";
#endif
    }
    void report(int64_t duration_ns){if(session&&report_fn(session,duration_ns)!=0)++failures;}
    ~AndroidHint(){
#ifdef __ANDROID__
        if(session)close_fn(session);if(library)dlclose(library);
#endif
    }
};
