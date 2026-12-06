cmake_minimum_required(VERSION 3.22)
project(g_cpu_component LANGUAGES C CXX)
set(G_CPU_TUNE "cortex-a78")
set(G_TUNE_DEPENDENCIES ON)
set(G_ORB_VECTOR ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_LIST "core,imgproc,video,calib3d" CACHE STRING "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(opt BUILD_TESTS BUILD_PERF_TESTS BUILD_EXAMPLES BUILD_ANDROID_PROJECTS BUILD_ANDROID_EXAMPLES INSTALL_ANDROID_EXAMPLES BUILD_opencv_apps BUILD_JAVA BUILD_opencv_python2 BUILD_opencv_python3 BUILD_opencv_gapi BUILD_opencv_dnn WITH_IPP WITH_OPENCL WITH_ITT WITH_FFMPEG WITH_GSTREAMER WITH_OPENEXR WITH_TBB WITH_PTHREADS_PF WITH_OPENMP WITH_LAPACK WITH_EIGEN WITH_PROTOBUF WITH_WEBP WITH_JASPER WITH_JPEG WITH_PNG WITH_TIFF WITH_WIN32UI)
  set(${opt} OFF CACHE BOOL "" FORCE)
endforeach()
set(OPENCV_GENERATE_PKGCONFIG OFF CACHE BOOL "" FORCE)
set(OPENCV_SKIP_PYTHON_LOADER ON CACHE BOOL "" FORCE)
set(OPENCV_FORCE_3RDPARTY_BUILD OFF CACHE BOOL "" FORCE)
set(CPU_DISPATCH "" CACHE STRING "" FORCE)
if(ANDROID)
  set(CPU_BASELINE NEON CACHE STRING "" FORCE)
else()
  set(CPU_BASELINE SSE3 CACHE STRING "" FORCE)
endif()
add_subdirectory(third_party/opencv-4.13.0 opencv EXCLUDE_FROM_ALL)
if(G_ORB_VECTOR)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/third_party/opencv-4.13.0/modules/features2d/src/orb.cpp" ORB_IMPLEMENTATION)
  if(NOT ORB_IMPLEMENTATION MATCHES "g_orb_descriptor4")
    message(FATAL_ERROR "Run tools/prepare_orb_kernel.ps1 before enabling G_ORB_VECTOR")
  endif()
  target_compile_definitions(opencv_features2d PRIVATE G_ORB_VECTOR=1)
  target_include_directories(opencv_features2d PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()
if(ANDROID AND G_TUNE_DEPENDENCIES AND NOT G_CPU_TUNE STREQUAL "generic")
  foreach(module core imgproc video calib3d features2d flann)
    target_compile_options(opencv_${module} PRIVATE "-mtune=${G_CPU_TUNE}")
  endforeach()
endif()

add_library(g_cpu SHARED src/g_cpu.cpp src/pass1_prior.cpp)
target_include_directories(g_cpu PUBLIC include PRIVATE
 third_party/opencv-4.13.0/modules/core/include
 third_party/opencv-4.13.0/modules/imgproc/include
 third_party/opencv-4.13.0/modules/video/include
 third_party/opencv-4.13.0/modules/calib3d/include
 third_party/opencv-4.13.0/modules/features2d/include
 third_party/opencv-4.13.0/modules/flann/include
 ${CMAKE_BINARY_DIR}/opencv ${CMAKE_BINARY_DIR})
target_compile_definitions(g_cpu PRIVATE
 G_CONDITION_CERTIFICATE=1 G_NORMAL_PAIR=1 POCKETFFT_SMALL_SCRATCH=128
 G_FILTER_REVERSE=1 G_DIRECT_MAGNITUDE=1 G_PACKED_ECC=1 G_SPECIALIZED_ECC=1
 G_NCC_BACKEND=3 G_WORKERS=1 G_BOUNDED_WORKERS=4 G_FAST_PROFILE=5
 G_FMA_ENABLED=1 G_CPU_TUNE_NAME="${G_CPU_TUNE}")
target_compile_options(g_cpu PRIVATE -O3 -ffp-contract=fast)
if(ANDROID)
 target_compile_options(g_cpu PRIVATE "-mtune=${G_CPU_TUNE}")
 target_link_options(g_cpu PRIVATE "-Wl,-z,max-page-size=16384"
  "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/g_cpu.exports" "-Wl,--exclude-libs,ALL")
 set_property(TARGET g_cpu APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/g_cpu.exports")
endif()
set_target_properties(g_cpu PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_link_libraries(g_cpu PRIVATE opencv_video opencv_calib3d opencv_imgproc opencv_core)
install(TARGETS g_cpu LIBRARY DESTINATION lib RUNTIME DESTINATION lib)
install(FILES include/g_cpu.h DESTINATION include)
