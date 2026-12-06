cmake_minimum_required(VERSION 3.18)
project(fourier_initial_motion_ncc_stream LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Supply -DOpenCV_DIR=<OpenCV Android SDK>/sdk/native/jni.
find_package(OpenCV REQUIRED COMPONENTS core imgproc)

# Host applications can link this library and call fourier_ncc_push_f32/u8.
add_library(fourier_ncc SHARED ../fourier.cpp)
target_include_directories(fourier_ncc PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(fourier_ncc PRIVATE ${OpenCV_LIBS})
target_compile_options(fourier_ncc PRIVATE -O2)

# This test executable uses only the public C API, just like a native host.
add_executable(fourier_bench main.cpp)
target_link_libraries(fourier_bench PRIVATE fourier_ncc)
target_compile_options(fourier_bench PRIVATE -O2)
