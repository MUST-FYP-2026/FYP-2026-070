// pipeline.cpp — Pipeline 实现

#include "pipeline.h"

namespace fi {

void Pipeline::addPass(std::unique_ptr<Pass> p) {
    passes_.push_back(std::move(p));
}

void Pipeline::init() {
    for (auto& p : passes_) {
        p->init(resources);
    }
}

void Pipeline::run() {
    for (auto& p : passes_) {
        p->execute(resources);
    }
}

void Pipeline::clear() {
    passes_.clear();
}

} // namespace fi
