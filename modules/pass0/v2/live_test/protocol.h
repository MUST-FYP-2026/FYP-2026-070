#pragma once
#include <stdint.h>
static constexpr int kPort = 38761;
static constexpr const char* kTrigger = "/data/local/debug/gles/pass0_test_start";
static constexpr uint32_t kMagic = 0x50304652;
// Local arm64-only wire protocol, native little endian. Pixels: top-down gray8.
struct FrameHeader {
    uint32_t magic, version, width, height, bytes, reserved;
    uint64_t sequence, timestamp_ns;
    double capture_ms;
};
static_assert(sizeof(FrameHeader) == 48, "wire ABI");
