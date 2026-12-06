本包取自 2026-11-17 导师汇报对应的 Pass0 Android CPU 交付版本。

入口为 code/include/g_cpu.h，C++ 接入示例见 code/integration/global_motion.hpp。随包 ARM64 动态库在 code/lib/arm64-v8a。

## 代码做什么

当前入口是 `g_estimate_bounded()`，不执行 ECC。使用傅里叶平移候选与稀疏几何候选；困难情况下恢复旋转、缩放和平移；统一进行图像评分、鲁棒仿射精修与有效性检查。输出的是背景全局变换，不是逐块局部光流。

`g_prepare_pass1_prior()` 将 mip4 的矩阵按真实尺寸和像素中心约定换算到 mip3；失效矩阵明确返回不可用，避免误当静止或沿用上一帧结果。它不替代 Pass1 的 MAD、独立运动或遮挡判断。

源码保留 `g_estimate()` 和其 ECC 依赖以维持同一库的兼容 ABI；它不在当前默认调用链中。阶段计时和诊断查询是组件接口，调用方可不用；本包没有独立测试可执行程序。

## 最短接入路径

1. 将 `libg_cpu.so` 与匹配的 `libc++_shared.so` 放入 Android 项目的 `jniLibs/arm64-v8a/`。同一 App 只能部署一份兼容的 C++ 共享运行库；已有 NDK 依赖时统一运行库版本。
2. Native 模块包含 `include/g_cpu.h`，链接 `g_cpu`。也可包含 `integration/global_motion.hpp`；使用其中可选 ADPF 封装时再链接 Android 的 `dl`。
3. 在负责该视频流的计算线程创建一次 `g_create_bounded(1, 1)`，循环调用并复用上下文，结束后 `g_destroy()`。同一上下文不能并发调用。封装类按同一线程创建、调用和销毁。
4. 两帧输入均为相同尺寸的 float32 灰度 mip4，值域 [0,1]；stride 单位是字节。输入由宿主缩小并确保 CPU 可读。不能直接传 RGB 或原图纹理句柄。
5. `g_estimate_bounded` 返回 0 只代表计算成功；还必须检查 `result.valid` 或交接接口返回 1。返回 -1/-2 时查询 `g_last_error()`。

```cpp
GContext* ctx = g_create_bounded(1, 1); // 每条流创建一次，检查空指针
GResult result{};
GPass1Prior prior{};
int rc = g_estimate_bounded(ctx, a, strideA, b, strideB, w4, h4, &result);
int usable = g_prepare_pass1_prior(rc == 0 ? &result : nullptr,
                                  w4, h4, w3, h3, &prior);
if (rc == 0 && usable == 1) {
    // prior.forward 是 mip3 背景先验；继续局部图像核验。
} else {
    // 没有可用先验。走宿主的明确回退，不消费诊断矩阵。
}
g_destroy(ctx); // 结束整条流时释放，不要每帧创建和释放
```

`prior.derived_reverse` 只是正向矩阵的代数逆，不是独立反向观测，不能作为双向一致性的证据。固定背景掩码也不是完整 HUD 掩码或局部可见性掩码。

坐标换算为 `G3 = C * G4 * inverse(C)`，C 按实际宽高比和像素中心定义。输入应使用 area/linear 像素中心语义；若宿主裁剪、旋转输入或使用 align_corners，需先统一坐标。接口只支持两帧各自处于同一个尺寸坐标系。

## CPU 调度由谁负责

库不绑核、不锁频、不改优先级。宿主安排输入何时就绪以及计算线程何时调用；Android 决定实际 CPU 核与频率。当前实测为单计算线程、前台测试 App、每 16.667 ms 换一组输入。

`integration/android_hint.h` 使用可选 ADPF 工作量提示和真实耗时上报；封装默认关闭提示，可由宿主显式启用。实测条件启用了 500,000 ns 目标；这个目标不表示运算只花 0.5 ms，也不是强制锁频。平台不支持时仍可估计 G。宿主应记录提示会话是否建立；接入库本身不会自动复现测试 App 的节拍。

## 从源码构建

预编译库可离线使用。重新构建需要 Windows PowerShell、CMake 3.22+、Ninja、Android NDK 26.1.10909125，以及首次下载依赖所需的网络。

在 `code` 目录执行：

```powershell
./tools/build_android.ps1 -Ndk "C:/Users/你的用户名/AppData/Local/Android/Sdk/ndk/26.1.10909125" -Jobs 4
```

脚本获取并校验固定版本 OpenCV 4.13.0；PocketFFT 头文件已随包提供并校验。随后准备受控的 ORB 向量内核补丁，构建 ARM64 / Android API 26+ / C++17 / Release 库。OpenCV 所需模块静态链接进 g_cpu；不需另装 OpenCV APK 或动态库。许可证在 `code/licenses`。

源码依赖未全量打包以避免附带约百 MB 的 OpenCV 源码。脚本会下载依赖，不代表本包可完全离线重编。生成库放在 `code/rebuilt/arm64-v8a`，不会覆盖随包实测库。`cortex-a78` 是编译调优目标，不表示固定到某个核心。

## 当前验证和边界

71 组游戏图对，60 Hz 前台逐帧调用；两轮开启交接接口共 4,260 次。平均 1.817 ms，P95 2.813 ms，P99 5.167 ms，最大 8.844 ms，20.80% 超过 2 ms。首次调用最大 7.423 ms。**尚未稳定达到 2 ms**，不能用平均值宣布达标。

71 组中 68 组通过全局图像门槛，不等于 68 组真值正确。当前矩阵、有效标志、候选数和图像统计与冻结版本逐项一致。交接接口 P99 为 0.924 微秒；其微小计时包含计时器影响。当前没有能耗实测，也未覆盖游戏内 GPU 回读、同步或完整插帧延迟。

本次交付整理只改变文件组织和接入说明；当前算法保留。下一阶段需要继续核验大运动的局部残差、独立运动、遮挡与新生，不能把全局先验直接当成完整光流。
