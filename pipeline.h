// pipeline.h — Pipeline 调度器
//
// 持有有序的 Pass 列表，每帧按顺序执行。这是「改管线结构」的落点：
// 增删 Pass / 调换顺序，只改 addPass 的调用列表，框架逻辑不动。
// 同时持有 ResourceManager，所有 Pass 共享同一套命名资源。

#pragma once

#include "pass.h"
#include "resource_mgr.h"

#include <memory>
#include <vector>

namespace fi {

class Pipeline {
public:
    ResourceManager resources;          // 所有 Pass 共享的资源管理器

    // 添加一个 Pass，Pipeline 接管其所有权
    void addPass(std::unique_ptr<Pass> p);

    // 初始化：按顺序调用每个 Pass 的 init()
    void init();

    // 每帧跑一遍：按添加顺序调用每个 Pass 的 execute()
    void run();

    // 清空 Pass 列表
    void clear();

private:
    std::vector<std::unique_ptr<Pass>> passes_;
};

} // namespace fi
