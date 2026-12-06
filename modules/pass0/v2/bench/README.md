# 单帧输入的傅里叶初值模块

## 给 Android Host 的文件

- D:/第三阶段/fourier_initial_motion_ncc_stream.h：C 接口声明。
- D:/第三阶段/android_fourier_bench/build-android/libfourier_ncc.so：本机已编译的 arm64-v8a 库。
- Android NDK 的 libc++_shared.so：若 Host 尚未打包 C++ 运行库，需要一并部署。

模块内部使用两张完整的 Mip4 灰度图轮流存帧。首次调用只保存输入帧并预计算极坐标缓存，返回 0；之后每次只提交新帧，返回 1 并填写从上一帧到当前帧的 2×3 矩阵。当前帧在计算成功后成为下一次的上一帧。输入缓冲区在调用返回后可由 Host 复用，因为模块已复制像素。

接口提供 8 位灰度和 32 位浮点灰度两种输入。浮点输入应为 [0,1]，行跨度按**字节**传入；矩阵按行优先排列为 [m00,m01,m02,m10,m11,m12]，坐标单位为 Mip4 像素。尺寸变化前先调用 fourier_ncc_reset。一个视频流创建一个 FourierNccStream，不要同时从多个线程调用同一个实例。

    #include "fourier_initial_motion_ncc_stream.h"
    FourierNccStream* stream = fourier_ncc_create();
    double matrix[6];
    int status = fourier_ncc_push_u8(stream, grayMip4, strideBytes,
                                     width, height, matrix);
    if (status == 1) {
        // matrix 是上一帧 -> 当前帧的初值。
    } else if (status == 0) {
        // 第一帧已保存，尚无两帧矩阵。
    }
    // 流结束时：
    fourier_ncc_destroy(stream);

返回 -1 表示参数无效或尺寸变化但未 reset；-2 表示计算或内存错误。返回 0 时矩阵未写入。后帧与前帧无需由 Host 同时传入。

## 在已连接手机上复现测试

此测试工程通过 C 接口链接 libfourier_ncc.so，不需要 APK。运行：

    & "D:\第三阶段\android_fourier_bench\build_android.ps1" -RunOnPhone

脚本默认使用本机 Android NDK 29、CMake 4.1.2，以及解压在本机 Android 目录的 OpenCV 4.13.0 SDK。它构建 arm64-v8a 库和测试程序，把六张测试图及运行库推送到 /data/local/tmp/fourier_ncc/，并打印 house、palace、road 三组的状态、矩阵及单次耗时。测试图为同名 PNG 转成的 8 位灰度 raw 文件；正式 Host 直接提交内存中的 Mip4 帧。

当前 CMake 工程生成的 libfourier_ncc.so 已静态链接所需 OpenCV 模块；Host 只需包含接口头文件并链接此库，不必再链接 OpenCV。若要在 Java/Kotlin 中直接调用，需要在 Host 项目里增加对应的 JNI 包装；C/C++ Host 可直接调用上述接口。
