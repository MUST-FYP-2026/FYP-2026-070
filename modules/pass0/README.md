# Pass0 V1 / V2 / V3 与测试链路

此包以桌面 `pass0_v1_2_3` 中的四个文件为版本锚点。四个原始文件按字节保留：

| 版本 | 桌面原文件 | 本包位置 | 测试入口 |
| --- | --- | --- | --- |
| V1 | `v1/g_with_ecc.py`, `v1/g_without_ecc.py` | `v1/` | `v1/check_example.py` |
| V2 | `v2/fourier.cpp` | `v2/fourier.cpp` | `v2/bench/main.cpp`、`v2/live_test/` |
| V3 | `v3/g_cpu.cpp` | `v3/code/src/g_cpu.cpp` | `v3/test/test_v3.cpp` |

## V1：Python 原型

`v1/` 补入了实际调用所需的 `g_motion.py`、`g_matching.py`、`g_io.py`、
依赖版本、庭院帧对和历史预期输出。解压后，在该目录运行：

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe check_example.py
```

V1 的 ECC 测试要求 OpenCV 中有 `findTransformECCWithMask`。历史验证记录见
`verification.json`。本机当前全局 Python 是 OpenCV 5.1.0、NumPy 2.4.4；
在这个环境里原工程和本包的 `check_example.py` 都与历史矩阵相差 0.0714，
所以本次没有声称 V1 自检通过。本机仅有 Python 3.14，固定 NumPy 版本
在该版本下没有直接可用的预编译包；建议用 Python 3.11 隔离环境复核。

## V2：流式傅里叶初值

`fourier.cpp` 是桌面原文件。`fourier_initial_motion_ncc_stream.h` 为它的 C 接口。
`bench/` 包含 Android CMake、构建/运行脚本、三组 RAW 帧对和测试程序；
库和测试程序由 `bench/build_android.ps1` 从桌面原文件生成；
不携带可重建的 V2 编译产物。

在 `v2/bench` 下执行：

```powershell
./build_android.ps1
./build_android.ps1 -RunOnPhone
```

构建已在本机完成；打包时手机未连接，故 `-RunOnPhone` 尚未在本次复核成功。

`live_test/` 保存实机 GLES 抓帧到算法库的链路源码：

```powershell
./build.ps1
./build_v2_plugin.ps1
./deploy.ps1
./test.ps1 -Seconds 5
```

这条链路要求一台已授权 root ADB、支持 GLES layer 的开发机，并会重新启动游戏。
`deploy.ps1` 默认设备序列是原测试手机 `16239705AH000411`，可用 `-Serial` 修改。
`live_test` 只保留部署和测试所需源码，不携带历史手机画面与个人数据。
测试过程请遵守游戏规则及设备调试要求。

## V3：Android CPU Pass0

`v3/` 保存完整的 2026-11-17 交付代码包：源码、头文件、构建脚本、
预编译 `libg_cpu.so` 和说明。桌面选出的 `g_cpu.cpp` 与这里的
`code/src/g_cpu.cpp` SHA256 完全一致。默认计算入口在
`code/src/bounded_motion.h` 的 `g_estimate_bounded()`。

`v3/test/` 新增最小测试链路：共用 V2 的三组 RAW 帧，转为 float32 灰度，
调用 V3 预编译库，打印矩阵、有效标志和算法耗时。在 `v3/test` 下执行：

```powershell
./run_on_phone.ps1
```

测试程序源码已通过本机 Android NDK 编译；测试程序由脚本现场生成，
本次打包时手机未连接，所以
未完成手机端运行。V3 原 README 报告的 71 组测试数据并未随原交付包提供，
这里的三组样例只验证接口和基本运行，不复现其完整性能报告。

## 文件校验

`manifest.json` 列出 ZIP 内每个文件的 SHA256。解压后运行：

```powershell
python verify_package.py
```

`verified_provenance.json` 记录四个桌面原文件与本包对应文件的哈希。
构建产物目录（例如 `bench/build-android`）不进入 ZIP；运行上述脚本会重新生成。
