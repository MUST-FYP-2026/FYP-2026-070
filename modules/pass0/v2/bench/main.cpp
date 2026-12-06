#include "../fourier_initial_motion_ncc_stream.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static std::vector<unsigned char> loadRaw(const std::string& path, int width, int height) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open " + path);
    std::vector<unsigned char> data(size_t(width) * height);
    file.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size()));
    if (file.gcount() != std::streamsize(data.size()) || file.peek() != EOF)
        throw std::runtime_error("Wrong raw image size: " + path);
    return data;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: fourier_bench <directory-with-8-bit-gray-raw-files>\n";
        return 2;
    }
    const std::string root = argv[1];
    try {
        for (const auto& item : {std::pair{"house", std::pair{100, 45}},
                                 std::pair{"palace", std::pair{84, 47}},
                                 std::pair{"road", std::pair{100, 45}}}) {
            const std::string name = item.first;
            const int width = item.second.first, height = item.second.second;
            const auto first = loadRaw(root + "/" + name + "_01.raw", width, height);
            const auto second = loadRaw(root + "/" + name + "_02.raw", width, height);
            FourierNccStream* stream = fourier_ncc_create();
            if (!stream) throw std::runtime_error("Cannot create stream");
            double matrix[6]{};
            const auto t0 = std::chrono::steady_clock::now();
            const int init = fourier_ncc_push_u8(stream, first.data(), size_t(width),
                                                  width, height, matrix);
            const auto t1 = std::chrono::steady_clock::now();
            const int forward = fourier_ncc_push_u8(stream, second.data(), size_t(width),
                                                     width, height, matrix);
            const auto t2 = std::chrono::steady_clock::now();
            std::cout << std::fixed << std::setprecision(6)
                      << name << " prime_status=" << init
                      << " estimate_status=" << forward
                      << " prime_ms=" << std::chrono::duration<double, std::milli>(t1-t0).count()
                      << " estimate_ms=" << std::chrono::duration<double, std::milli>(t2-t1).count()
                      << " matrix=[";
            for (int i = 0; i < 6; ++i)
                std::cout << (i ? "," : "") << matrix[i];
            std::cout << "]\n";
            const int reverse = fourier_ncc_push_u8(stream, first.data(), size_t(width),
                                                     width, height, matrix);
            std::cout << name << " next_frame_status=" << reverse << "\n";
            fourier_ncc_destroy(stream);
            if (init != 0 || forward != 1 || reverse != 1) return 1;
            for (double value : matrix) if (!std::isfinite(value)) return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
