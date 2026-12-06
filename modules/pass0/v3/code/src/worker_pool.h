#pragma once
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <memory>
#include <algorithm>
#include <thread>
#include <vector>
#include <cstdint>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

// Bounded, persistent workers. Calling thread participates; results are merged
// in original candidate order, never completion order. No affinity/governor edits.
class WorkerPool {
    std::vector<int32_t> native_threads;
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::vector<std::unique_ptr<std::condition_variable>> signals;
    std::condition_variable done;
    std::function<void(size_t)> job;
    std::atomic<size_t> next{0};
    size_t count=0,generation=0,pending=0,active=0;
    bool stop=false;
    std::exception_ptr failure;
    void work(){
        try{for(size_t i=next.fetch_add(1);i<count;i=next.fetch_add(1))job(i);}
        catch(...){std::lock_guard<std::mutex> lock(mutex);if(!failure)failure=std::current_exception();}
    }
public:
    static int32_t current_thread_id(){
#ifdef _WIN32
        return static_cast<int32_t>(GetCurrentThreadId());
#else
        return static_cast<int32_t>(gettid());
#endif
    }
    explicit WorkerPool(int workers):native_threads(std::max(0,workers-1),0){
        try{for(int i=1;i<workers;++i){
            auto signal=std::make_unique<std::condition_variable>();auto* ready=signal.get();signals.push_back(std::move(signal));
            threads.emplace_back([this,ready,id=size_t(i-1)]{
            {std::lock_guard<std::mutex> lock(mutex);native_threads[id]=current_thread_id();done.notify_one();}
            size_t seen=0;
            for(;;){
                {std::unique_lock<std::mutex> lock(mutex);ready->wait(lock,[&]{return stop||(id<active&&generation!=seen);});if(stop)return;seen=generation;}
                work();
                {std::lock_guard<std::mutex> lock(mutex);if(--pending==0)done.notify_one();}
            }
        });}
            std::unique_lock<std::mutex> lock(mutex);done.wait(lock,[&]{return std::all_of(native_threads.begin(),native_threads.end(),[](int32_t id){return id>0;});});
        }catch(...){
            // A partial construction still owns joinable threads. Stop and join
            // them before rethrowing, so g_create can report allocation failure.
            {std::lock_guard<std::mutex> lock(mutex);stop=true;}for(auto& signal:signals)signal->notify_one();
            for(auto& t:threads)t.join();
            throw;
        }
    }
    std::vector<int32_t> thread_ids()const{auto out=native_threads;out.push_back(current_thread_id());return out;}
    size_t worker_count()const{return threads.size()+1;}
    // Stable scratch slot: caller=0, persistent workers=1..N-1. No allocation
    // and no C++ thread-local destructor dependency. A context is not reentrant.
    size_t current_slot()const{auto id=current_thread_id();for(size_t i=0;i<native_threads.size();++i)if(native_threads[i]==id)return i+1;return 0;}
    ~WorkerPool(){
        {std::lock_guard<std::mutex> lock(mutex);stop=true;}for(auto& signal:signals)signal->notify_one();
        for(auto& t:threads)t.join();
    }
    template<class F> void run(size_t n,F&& f){
        if(threads.empty()||n<2){for(size_t i=0;i<n;++i)f(i);return;}
        {std::lock_guard<std::mutex> lock(mutex);job=std::forward<F>(f);count=n;next=0;failure=nullptr;active=std::min(threads.size(),n-1);pending=active;++generation;}
        for(size_t i=0;i<active;++i)signals[i]->notify_one();work();
        {std::unique_lock<std::mutex> lock(mutex);done.wait(lock,[&]{return pending==0;});job={};if(failure)std::rethrow_exception(failure);}
    }
};
