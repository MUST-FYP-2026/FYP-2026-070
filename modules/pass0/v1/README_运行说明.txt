G 方案代码：加 ECC / 不加 ECC
交付日期：2026-10-26；代码包 v01

这是这次 B / G / ECC 多场景实验所用 G 方案的可独立运行版本。
它是 Python / NumPy / OpenCV 桌面研究原型，尚不是天玑 7400 的设备实现。
没有训练权重；不需要 WAFT、SIFT、人工参考点或原实验目录。

一、文件对应

g_with_ecc.py       加 ECC 的主入口及完整候选选择函数
g_without_ecc.py    不加 ECC 的主入口及完整候选选择函数
g_motion.py         频域/对数极坐标初值、粗掩码、坐标与位移工具
g_matching.py       掩码线性 ZNCC 搜索、候选评分
g_io.py             读图、mip4 准备、输出文件与命令行
check_example.py   用附带的庭院输入核对两版结果
examples/          庭院两帧 mip4 float32 RGB 与历史矩阵（仅用于自检）
original_experiment_source/  实验原始源码存档，不作为独立运行入口
provenance.json    源文件 SHA256 和打包改动说明
verification.json  27 组历史输出的一致性核对记录

请整包解压；只复制主入口一个文件会缺少公共模块。

二、环境

依赖固定在 requirements.txt。建议用 Python 3.11 的独立虚拟环境：

  py -3.11 -m venv .venv
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  .venv\Scripts\python.exe check_example.py

本机打包核对使用 Python 3.14.0，NumPy 2.2.6，OpenCV 4.13.0。
上述安装命令用于新环境，未代替在新机器上的实际安装验证。
加 ECC 版需要 cv2.findTransformECCWithMask（双掩码接口）。
如果该接口不存在，会明确报错；不会偷偷改用普通 findTransformECC，
因为其掩码行为不同，无法保证与本次结果一致。
不加 ECC 版不调用 ECC 接口。

三、直接跑附带输入

在代码包目录下执行（--out 必须是尚不存在的新目录）：

  python g_with_ecc.py examples/mip4_frame0.npy examples/mip4_frame1.npy --out result_with_ecc_v01

  python g_without_ecc.py examples/mip4_frame0.npy examples/mip4_frame1.npy --out result_without_ecc_v01

默认把输入当成已经准备好的 mip4，不再缩放。两版必须使用同一对输入。
NPY 支持 H×W×3 的 float32 RGB 0～255，或 H×W 的 float32 灰度 0～1。
PNG/JPEG 会读为 RGB 0～255，再转亮度。
附带的 float32 NPY 是这次实际使用的输入；换成量化后的 PNG 可能出现微小差别。

如需从两帧原始截图生成 mip4：

  python g_with_ecc.py frame0.png frame1.png --input-level original --out result_original_with_ecc_v01

宽高都能被 16 整除时，做 16×16 RGB 区域均值；否则整幅图以 INTER_AREA
缩放到 floor(W/16)×floor(H/16)，不裁边。庭院原图 1344×756 对应 84×47。
三方法历史实验已经固定输入；要精确复核，优先使用保存的 mip4 NPY。

四、在自己的 Python 代码里调用

  import numpy as np
  import g_motion
  from g_with_ecc import estimate_forward
  # 不加 ECC 时改为：from g_without_ecc import estimate_forward

  rgb0 = np.load("examples/mip4_frame0.npy")
  rgb1 = np.load("examples/mip4_frame1.npy")
  result = estimate_forward(g_motion.gray(rgb0), g_motion.gray(rgb1))
  G = result["G"]
  usable = result["valid"]

estimate_forward 接收已经处于 mip4 的两帧同尺寸灰度，float32，范围 0～1。
亮度公式：(0.2126 R + 0.7152 G + 0.0722 B) / 255。

五、输出及方向

G_mip4.npy       2×3 仿射矩阵；前帧坐标 -> 后帧坐标
flow_mip4.npy    H×W×2；每个位置的全局模型位移，单位为 mip4 像素
result.npz      G、3×3 齐次矩阵 H、flow、mask、valid
coarse_mask.png 固定屏幕粗掩码；白色保留、黑色排除
result.json     输入/输出、版本和运行环境摘要
diagnostics.json 候选、初值、得分、ECC 各次尝试及最终结果

对于前帧位置 p=(x,y)：
  q = G[:, :2] @ p + G[:, 2]
  flow(p) = q - p

x 向右为正，y 向下为正；不是“把后帧拉回前帧”时的负位移。
flow 是由同一全局模型计算出的先验，不是独立逐像素匹配，也不是物体光流。
valid 只是原型的图像证据门槛，不是经真值校准的置信度。
valid=False 时仍保留矩阵供分析，后续 Pass 不应无条件相信该先验。

六、两版具体区别

共同部分：
  1. 固定屏幕粗掩码排除部分 HUD/人物常见区域。
  2. 用频谱和对数极坐标提出旋转、缩放、平移候选。
  3. 用 FFT 实现带掩码的线性零均值归一化相关（ZNCC），重新找平移峰值。
  4. 综合相关性、重叠比例和亮度残差，对候选排序。

不加 ECC：直接保留最佳候选，通过同一图像门槛给出 valid。

加 ECC：对排序前 3 个初值分别运行六参数仿射 ECC，每个最多 50 次迭代，
epsilon=1e-5，3×3 平滑。只有几何/重叠条件通过，且综合得分比当前最佳
高出 0.005，才接受细化。不是一定执行满 50 次，也不是迭代结束就必须接受。

g_without_ecc.py 只移除了上述 ECC 循环，其他公式和参数保持一致。
不加版 kind 标签改为 masked_linear_ncc，另有 ecc_enabled 字段明确区分。
原实验存档 motion.py 中另有一个“60 次”的 refine_ecc 辅助函数，G 不走它。
交付的 g_motion.py 已移除这一未使用函数，避免误用。

七、与 Pass1 对接时注意

先用 G 预测该块中心在后帧的位置，再围绕预测中心做局部匹配；
UI、独立前景及无效先验仍需零位移/其他搜索中心或回退策略。
当前粗掩码是固定矩形规则，不是语义分割或遮挡检测。

从 mip4 映射到 mip3 时，应保持像素中心坐标约定。若两级是严格 2 倍关系：
  T = [[2,0,0.5],[0,2,0.5],[0,0,1]]
  H3 = T @ H4 @ inverse(T)
再用 H3 计算 mip3 位置的位移。不要把整张仿射矩阵直接乘 2。
若输入尺寸/缩放不同，要使用实际横纵比例和一致的像素中心映射。

八、验证与限制

本包对照了此次 21 组真实图 + 6 组合成控制的前向输出，记录见 verification.json。
check_example.py 可在解压后独立核对附带庭院对，不需要原实验目录。
命令行记录的 single_call_ms 是未预热的一次灰度输入 API 耗时，
不含 mip 构建、RGB 转灰度和读写，不能拿它与报告的重复计时直接比较。
所有输出保存在指定新目录，不上传平台，不修改历史结果。
