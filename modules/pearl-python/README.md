# PEARL Python 完整测试链路

本包不使用 `.comp`。默认读取 `测试图/2026_11_26_pubg_s2_02` 中三组前后帧原图，输出到 `results`。所有运动标签位于前帧坐标。

## 运行

在本目录打开 PowerShell：

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe run_test.py
```

也可直接指定位置：

```powershell
python run_test.py --input "测试图/2026_11_26_pubg_s2_02" --out "results"
```

Windows 包内已有 `pearl_graphcut.dll`，不需要安装编译器。`pearl_graphcut.cpp` 是该 DLL 的源码；其他系统运行时需要 `g++` 自动编译它。

## 计算顺序

1. `g_code/g_io.py` 读取六张 1600×720 原图，缩小为 100×45 mip4 灰度图。
2. `g_code/g_motion.py`、`g_code/g_matching.py`、`g_code/g_with_ecc.py` 估计前帧到后帧的 2×3 仿射 G。
3. `review_forward_mip4.py` 对每个前帧纹素做原位置与 G 预测位置双中心搜索，得到整数光流和置信度。
4. `review_pearl_fb_mip4.py` 提出平移模型，调用图割做 PEARL 式分组和模型重估，判断完整运动组是否能标红。
5. 同一脚本按各组自己的逆运动做前后一致性检查，再生成颜色图和逐点数据。可见性不会改变运动标签。

## 每组输出

- `*_review.png`：前帧、PEARL 分组、前帧叠加、可见性四面板；
- `*_four_color_labels_mip4.png`、`*_motion_groups_mip4.png`、`*_previous_overlay_8x.png`、`*_visibility_mip4.png` 等单图；
- `*_result.npz`：G、前后帧 mip4 灰度、逐点光流、运动模型与可见性；
- `summary.json`：各组数量、门槛、运动模型、能量记录。

蓝色表示屏幕坐标零运动，绿色表示 G 背景，红色表示通过整组判据的非 G 运动候选，灰色表示未知或弱证据。红色仍需人工审查。
