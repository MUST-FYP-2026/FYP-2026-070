# Pass1 AMAD + DIS 交接说明

本模块接收两张 MIP4 帧和 Pass0 的前向全局变换，输出逐纹素的前向光流、置信度和状态。完整路径先做双中心 MAD 搜索并用 AMAD 给直接匹配打分，再做四邻域核验，最后用 DIS 提供双窗口外的局部运动候选。代码可接入现有的 OpenGL ES 3.1 宿主。宿主负责创建 GL 上下文、加载纹理、编译着色器和管理缓冲区。

交付包以 2026-12-06 工作区版本为准。组员可以解压后从本文第 2 节开始接入，随后按第 5 节提交到团队 GitHub 仓库。

## 1. 文件结构

```text
pass1-dis/
├── README.md
├── .gitignore
├── include/
│   ├── dispatch_forward_comp.h
│   └── dispatch_dis_comp.h
└── shaders/
    ├── pass1_forward_mip4_gles.comp
    ├── pass1_forward_boundary_gles.comp
    └── pass1_dis_scene_gles.comp
```

| 文件 | 用途 |
|---|---|
| [pass1_forward_mip4_gles.comp](shaders/pass1_forward_mip4_gles.comp) | 分别在原位置和 Pass0 预测位置搜索。窗口各为 `5×5`，每个候选用 `3×3` 亮度 MAD，窗口重叠处只比较一次。AMAD 用于连续打分，最佳与次佳的差距用于直接匹配门槛。 |
| [pass1_forward_boundary_gles.comp](shaders/pass1_forward_boundary_gles.comp) | 对灰点查看上下左右的可信直接匹配。发生运动冲突时打标并留灰。邻居一致时选一个位移回图像核验。 |
| [pass1_dis_scene_gles.comp](shaders/pass1_dis_scene_gles.comp) | 用 `DIS_STAGE=0/1/2` 编译成三个程序。执行粗、细两次块估计，再核验灰点候选并筛选局部一致性。 |
| [dispatch_forward_comp.h](include/dispatch_forward_comp.h) | 定义两级基础路径的参数和输出布局，提供 `dispatchWithBoundary`。 |
| [dispatch_dis_comp.h](include/dispatch_dis_comp.h) | 定义 DIS 缓冲区容量，提供 `dispatch`。它的输入是完成四邻域核验后的基础输出。 |

## 2. 输入、编译和接入

### 输入约定

- 宿主使用 OpenGL ES 3.1 和 C++。C++ 需要能找到 `GLES3/gl31.h`，Android NDK 工程通常链接 `GLESv3`。着色器声明 `#version 310 es`。
- 前后帧分别绑定到纹理单元 0、1。把相同宽高的 **MIP4 图像放在各自纹理的 LOD 0**，推荐线性归一化的 `GL_RGBA8`。纹素 `(0,0)` 对应左上角，`x` 向右、`y` 向下。完整 DIS 路径要求每边至少 16 个 MIP4 纹素，半尺度才能容纳 `8×8` 块。
- Pass0 传入的 `G` 是同一 MIP4 坐标系里的前帧到后帧**位置变换**。局部预测位移由着色器计算为 `G(p) − p`。UBO 绑定点为 0，容量 48 字节。两行仿射系数分别填在 `transformX` 和 `transformY` 的前三个元素，第四个元素填 0。`hasGlobal=0` 表示本帧没有可用的 Pass0 先验。
- DIS 使用最小和最大过滤均为 `GL_LINEAR`、双轴环绕均为 `GL_CLAMP_TO_EDGE` 的采样器对象。宿主在调度后按自身管线要求继续管理纹理、采样器和缓冲区绑定。

### 编译五个程序

1. 分别把前向着色器和四邻域着色器编译链接成一个计算程序。
2. 读取同一份 DIS 源码三次。在第一行 `#version 310 es` 之后插入 `#define DIS_STAGE 0`、`#define DIS_STAGE 1` 或 `#define DIS_STAGE 2`，得到三个程序。按这个次序存进 `std::array<GLuint, 3>`。`#version` 仍是首条指令。
3. 在目标设备上检查五个程序的 GLSL 编译和链接日志。四邻域着色器已经采用按索引从只读 SSBO 取局部副本的写法，便于兼容 Mali 上曾出现的访问限定符编译错误。

### 缓冲区和调度

| 对象 | 容量 | 用途 |
|---|---:|---|
| `paramsUbo` | 48 字节 | 构造 `pass1_forward_mip4::Params` 后上传 |
| `initialSsbo` | `16 × W × H` 字节 | 双中心搜索输出 |
| `baselineSsbo` | `16 × W × H` 字节 | 四邻域核验输出，同时是 DIS 输入 |
| `patchSsbo` | `layout.patchBytes()` | 粗、细两级块位移及状态 |
| `candidateSsbo` | `layout.texelBytes()` | 纹素级 DIS 候选中间结果 |
| `sceneSsbo` | `layout.texelBytes()` | 含 DIS 候选的最终 Pass1 输出 |

以 `100×45` 为例，每个纹素缓冲区为 `72,000` 字节。DIS 块缓存共 324 条记录，为 `5,184` 字节。基础调度的输入输出使用不同缓冲区，DIS 调度中的四个 SSBO 对象也分别分配。

以下片段放进已有 GLES 宿主。纹理、UBO、程序、采样器和各 SSBO 由宿主预先创建。

```cpp
#include "dispatch_dis_comp.h"

const pass1_dis_scene::Layout layout{width, height};

pass1_forward_mip4::dispatchWithBoundary(
    forwardProgram, boundaryProgram, previousMipTexture, currentMipTexture,
    paramsUbo, initialSsbo, baselineSsbo, width, height);

pass1_dis_scene::dispatch(
    layout, disPrograms, previousMipTexture, currentMipTexture, linearClampSampler,
    paramsUbo, baselineSsbo, patchSsbo, candidateSsbo, sceneSsbo, true);
```

完整路径每帧有 6 次 GPU 调度。依次执行双中心、四邻域、DIS 粗尺度块、DIS MIP4 块、候选核验和空间一致性筛选。调度头文件在相邻阶段间安排 SSBO 内存屏障。最后一个参数 `true` 允许 DIS 使用可用的 Pass0 先验作为一个块搜索初值。设为 `false` 时关闭 DIS 的 G 初值，基础路径和窗口外判定仍按 UBO 中的 `hasGlobal` 工作。对照固定 A 时，可在 `dispatchWithBoundary` 之后直接读取 `baselineSsbo`。

## 3. 输出和下游约定

输出以每个纹素 16 字节存放，依次为 `float flowX`、`float flowY`、`float confidence`、`uint32_t flags`。线性索引为 `y * width + x`。位移表示前帧位置到后帧位置，单位为 MIP4 纹素，DIS 可以产生亚纹素位移。

| 位标记 | 含义 |
|---|---|
| `flags & 0x03` | 运动模式。0 表示未定，1 表示与全局运动相容，2 表示与原位置相容，3 表示局部候选。 |
| `flags & 0x04` | 通过双中心直接匹配门槛 |
| `flags & 0x08` | 通过四邻域候选核验 |
| `flags & 0x10` | 观测到邻域运动冲突 |
| `flags & 0x20` | 通过 DIS 候选筛选 |

读取固定 A 接收点使用 `(flags & 0x0C) != 0`。可视化完整 A＋DIS 的接收状态使用 `(flags & 0x2C) != 0`。要识别 DIS 来源，直接检查 `0x20`。模式 3 也可以由四邻域核验给出。未接受记录仍可能带有一次搜索的最佳候选，使用光流前应读取来源标志。AMAD、邻域和 DIS 三个来源的置信度依据不同，选择下游采信阈值时先区分来源。

现有 Pass2 原型按固定 A 的 `0x04/0x08` 读取可信输入。接入 DIS 时，需要在 Pass2 明确如何消费 `0x20`，以及怎样保留浮点位移。Pass2 和 Pass3 由各自宿主模块接入。

## 4. 验证和问题定位

本次交接验证包括包内五个计算程序的 GLSL 校验、两个调度头文件的 Android NDK C++ 语法检查，以及用本地 GLES 软件环境重跑已保存的 `long` 和 `ind2` 两个真实游戏帧对。DIS 分别新增 34 和 27 个通过规则的候选。复测还比较了所有未被 DIS 选中位置的输出记录，确认它们与输入给 DIS 的基础记录逐字节一致。候选数量描述覆盖情况。当前 AMAD＋DIS 的目标手机耗时和匹配正确率需要在设备和标注数据上另行评估。

组员可在解压后的 `pass1-dis/` 根目录用 `glslangValidator` 复查三个源文件和全部五个程序。以下命令适用于 macOS、Linux 或 Git Bash。运行时会在系统临时目录生成三个 DIS 阶段的源码。

```bash
glslangValidator -S comp shaders/pass1_forward_mip4_gles.comp
glslangValidator -S comp shaders/pass1_forward_boundary_gles.comp

check_dir="$(mktemp -d)"
for stage in 0 1 2; do
  file="$check_dir/dis_stage_$stage.comp"
  awk -v stage="$stage" 'NR==1 { print; print "#define DIS_STAGE " stage; next } { print }' \
    shaders/pass1_dis_scene_gles.comp > "$file"
  glslangValidator -S comp "$file" || break
done
```

在手机宿主中先跑一对尺寸和方向已知的画面。确认输入确实是 MIP4、两个 UBO 仿射行属于同一坐标系，再依次查看 `initialSsbo`、`baselineSsbo`、`sceneSsbo`。如果固定 A 正常而 DIS 没有候选，先检查 DIS 程序排列和线性采样器绑定，再看该场景是否存在符合筛选条件的双窗外位移。

## 5. 提交到 GitHub

提交内容为 `pass1-dis/` 下的源码、头文件和本说明。团队仓库的现有模块布局优先。以下用 `modules/pass1-dis/` 举例，假设团队的默认分支是 `main`。若实际分支为 `develop` 等，拉取和 PR 的目标分支以团队约定为准。GitHub HTTPS 认证可以用 GitHub CLI 的 `gh auth login`，也可以使用团队已配置的 SSH 地址。 [GitHub 添加本地代码说明](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)

### 已有团队仓库

把命令中的 `OWNER/REPO` 换成团队的仓库名，把 `/path/to/unzipped/pass1-dis` 换成解压目录。已有干净的本地克隆时，从 `git status` 开始执行。

```bash
git clone https://github.com/OWNER/REPO.git team-repo
cd team-repo
git status --short
git switch main
git pull --ff-only origin main
git switch -c integration/pass1-dis

mkdir -p modules/pass1-dis
cp -R "/path/to/unzipped/pass1-dis/." modules/pass1-dis/
git add -- modules/pass1-dis/
git diff --cached --check
git diff --cached --stat
git diff --cached

git commit -m "Add MIP4 Pass1 with AMAD and DIS"
git push -u origin integration/pass1-dis
```

在 GitHub 创建 PR。`base` 选团队要并入的分支，`compare` 选 `integration/pass1-dis`。可用标题 `Add MIP4 Pass1 with AMAD and DIS`。在说明中写明接入入口是 `dispatchWithBoundary` 和 `pass1_dis_scene::dispatch`，列出本地校验，并记录目标设备测试状态。Git 暂存检查应只看到模块的文件。Git 记录、临时二进制、测试帧和本机配置都无需随模块提交。 [GitHub 创建 PR 说明](https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/creating-a-pull-request)

### 新建独立仓库

在 GitHub 上创建空仓库后，进到解压出的 `pass1-dis/`。如果远端已有初始提交，按上面的克隆流程走。

```bash
cd "/path/to/unzipped/pass1-dis"
git init -b main
git add -- README.md .gitignore include shaders
git diff --cached --check
git diff --cached --stat
git commit -m "Add MIP4 Pass1 with AMAD and DIS"
git remote add origin https://github.com/OWNER/REPO.git
git remote -v
git push -u origin main
```

首次提交提示缺少姓名或邮箱时，可在当前仓库执行 `git config user.name "Your Name"` 和 `git config user.email "you@example.com"`。推送提示权限不足时，确认远端和登录账号，联系仓库维护者开通写权限，或按团队流程从自己的 fork 提 PR。推送被拒绝时先 `git fetch origin` 并检查远端历史，确认是否应变基、合并或改用新分支。

## 参考

DIS 分支采用 Kroeger 等人的逆向搜索和多尺度块估计思路，再用项目自己的 MAD 与邻域规则筛选。参见 [Fast Optical Flow Using Dense Inverse Search](https://arxiv.org/abs/1603.03590)。
