# Sionna RT 学习与实验指南

> 目标方向：3D 频谱地图 / NeRF / 3DGS 无线辐射场重建
> 定位：Sionna RT 是**物理真值生成器 + 对照验证工具**，不替代你的重建模型
> 环境状态：本地已配置并跑通（2026-11-29 验证）；服务器因驱动过旧暂不可用

---

## 1. 学习路线（3 步）

| 步骤 | 内容 | 产出 | 预计 |
|---|---|---|---|
| ① 读官方教程 + 改参数 | 精读 3 个 notebook（见 §4）；换场景、材料、天线、频段都在这里练 | 会调 API、会建场景 | 3~5 天 |
| ② 导出真值 | 稀疏采样点 + 完整地图 | 数据集 | 1 天（已完成） |
| ③ 搭重建 baseline | 插值 → 论文方法 → 鲁棒性 | 误差对比 | 1~2 周 |

**为什么合并**：换场景、材料、天线不是独立的一步——它们就是调 API 的具体内容（`load_scene(...)` / `ITURadioMaterial` / `PlanarArray(...)` 的参数），读教程时顺手改就行，产出都是"会调 API + 会建场景"。

**原则**：只学 Sionna RT 模块，**PHY / SYS 完全跳过**（你做传播与辐射场，不做调制解调）。每个 API 都用"改参数 → 出图 → 看数值"验证，不要只读不跑。

---

## 2. 环境配置（已验证可用）

### 2.1 本机配置

| 项 | 值 |
|---|---|
| GPU | RTX 4060 Laptop 8GB |
| 驱动 | 555.97（满足 OptiX 8 的 R535+ 要求） |
| Python | 3.13（WorkBuddy 内置） |
| 解释器路径 | `C:\Users\ROG\.workbuddy\binaries\python\versions\3.13.12\python.exe` |

### 2.2 已安装的包（**锁定版本，不要升级**）

```
sionna-rt==2.0.0
mitsuba==3.7.1
drjit==1.2.0
numpy / scipy / matplotlib（自动装好）
```

安装命令（走国内镜像）：

```bash
python -m pip install "sionna-rt==2.0.0" "mitsuba==3.7.1" "drjit==1.2.0" \
  -i https://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com \
  --timeout 180 --retries 10
```

### 2.3 踩坑记录（重要）

| 问题 | 原因 | 解决 |
|---|---|---|
| sionna-rt **2.2.0**（mitsuba 3.9.1）在 4060 上崩 | 新 OptiX 后端缺 `optix.ptx.copysign.f32` 实现，Dr.Jit 终止 | **降级到 2.0.0 + mitsuba 3.7.1** |
| `jitc_llvm_init(): LLVM API initialization failed` | CPU 后端缺 LLVM，Windows 无 LLVM | 无关紧要，用 CUDA 后端即可 |
| pip 从官方源下大 wheel 断连 | 代理传输 45MB 文件中断 | 改用阿里云镜像 + `--retries 10` |
| 服务器 `Could not initialize OptiX` | zjut148 驱动 530 / ivsn 515，均低于 R535 | 服务器暂不可用，见 §5 |

**2.0 与 2.2 的 API 差异**（脚本已做兼容）：
- `RadioMapSolver` 要求 `center` / `orientation` / `size` 三个参数**同时给**；
- `sample_positions()` 在 2.0 返回 **2 个值**（2.2 返回 3 个）；
- `Paths.cir()` 在 2.0 返回 **(real, imag) tuple**。

---

## 3. 快速上手脚本

脚本：`sionna_rt_quickstart.py`（工作区根目录）

### 3.1 运行

```bash
# 低采样快速验证（约 9 秒出图）
python sionna_rt_quickstart.py --samples 1e6 --cell 10 --size 100 100 --out ./sionna_out --show

# 换真实城区场景（先降采样，4060 只有 8GB）
python sionna_rt_quickstart.py --scene munich --samples 1e5 --cell 5 --out ./sionna_munich
```

> Windows 下建议先设 `set MI_PY_DRJIT_VARIANT=cuda`（脚本内已设默认值，显式设置更稳）。
> `--show` 弹窗显示覆盖图；不加则只存 PNG。`--samples` 不要一上来开太大。

### 3.2 输出文件

| 文件 | 内容 | 形状 | 用途 |
|---|---|---|---|
| `radio_map.png` | 覆盖热力图 | — | 肉眼验证结果是否合理 |
| `radio_map_path_gain.npy` | 完整路径增益真值 | `[num_tx, ny, nx]` | 监督标签 / 重建真值 |
| `radio_map_rss.npy` | 接收功率（W） | `[num_tx, ny, nx]` | 链路预算 |
| `sparse_samples.npy` | 稀疏点 `(x, y, z, 增益dB)` | `[500, 4]` | 模型输入（模拟测量） |
| `cir_all.npy` | 多径复数 CIR | `[2,3,1,1,3,16,16]` | 信道重建目标 |

### 3.3 验证结果（2026-11-29）

覆盖图中心发射机处约 -65 dB（亮黄），向边缘递减至 -100 dB，物理合理。四个 `.npy` 全部正常生成。

---

## 4. 官方学习资源

入口：`https://nvlabs.github.io/sionna/rt/tutorials.html`

**精读（3 个，按序）**：

| 教程 | 重点 |
|---|---|
| Introduction to Sionna RT | 场景、发射机、PathSolver、多径基础 |
| **Tutorial on Radio Maps** | ⭐ 覆盖图、稀疏采样、CIR —— 直接对应你的任务 |
| Loading and Editing of Scenes | 导入自己的 3D 模型、改材料属性 |

**选读**：Tutorial on Scattering / Diffraction（多径建模，做辐射场会用到）。

**学法**：每个 notebook 先原样跑一遍 → 改一个参数（采样数 / 频率 / 发射机位置）→ 出图看差异。

---

## 5. 服务器情况（暂不可用，供后续参考）

| 机器 | 连通 | 环境路径 | 问题 |
|---|---|---|---|
| `zjut148` | ✅ 密钥可用，4×A100 | `/public2/czz/ZhangYu/envs/sionna311` | 驱动 530.30.02 < R535 |
| `ivsn` | ✅ 登录节点 | `/public/home/zy_221126030197/envs/sionna311` | 驱动 515.43.04 < R535 |
| `zjut36` / `zjut87` | ❌ 密钥被拒 | — | — |

**结论**：两处 sionna311 环境都是 sionna-rt 2.0.0 + mitsuba 3.7.1，导入 RT 正常，但一加载场景就报 `Could not initialize OptiX`。CPU 后端也不可用（148 只有 LLVM 6.0，ivsn 缺 libLLVM.so）。

**IVSN 作业提交示例**（驱动问题解决后可用）：

```bash
sbatch job.sh
# job.sh 关键行：
#SBATCH --partition=NVIDIAA100-PCIE-40GB
#SBATCH --gres=gpu:1
# 注意：Slurm 里 ~/ 不解析，日志和路径必须写绝对路径
```

**远程连接**：VSCode Remote-SSH 已配置好（`zjut148` / `ivsn`），远程解释器已指向 sionna311。连内网时若 SSH 超时，先关掉本机代理（Clash / v2rayN）。

---

## 6. 第 4 步实验：已完成 baseline（2026-11-29）

脚本：`radio_map_baseline.py`（工作区根目录）

```bash
python radio_map_baseline.py --data ./sionna_local_test --size 100 --cell 10 --n-samples 50
```

用稀疏测量点做插值重建完整地图，与 Sionna RT 真值算 **dB 域 RMSE**。四种方法：nearest / linear / cubic / RBF。

**实测结果**（RMSE, dB，越小越好；场景 simple_street_canyon, 100×100m, 10m 网格, 3.5GHz）：

| 测量点数 | nearest | linear | cubic | rbf |
|---|---|---|---|---|
| 20 | 4.073 | 2.279 | **2.043** | 2.479 |
| 50 | 2.867 | 1.633 | **1.242** | 1.765 |
| 100 | 2.012 | 1.437 | **1.221** | 1.643 |
| 500 | 1.018 | 1.073 | 1.272 | 1.578 |

**结论**：
- 稀疏场景（≤100 点）**cubic 插值最优**，这是你的 NeRF/3DGS 方法需要击败的 baseline 数字；
- 500 点已超过 100 个 cell，失去稀疏意义，nearest 反而最简单有效；
- 鲁棒性测试（随机丢弃 30%/50% 点）结果见 `sionna_local_test/robustness.txt`，cubic 在 50% 保留时仍只有 1.724 dB。

**注意**：当前实验用单一 10×10 网格 + 单发射机，是最小验证。要写进论文需要扩大网格（如 200×200m / 2m 网格）、换 munich 真实城区场景、多发射机与多频段。

**下一步**：实现你读的某篇（建议从 GS-Splat 或 NeRF2 简化版开始），同样喂 `sparse_samples.npy`，看能否击败 cubic 的 1.242 dB（50 点）。

---

## 7. 常用命令速查

```bash
# 环境验证
python -c 'import sionna.rt; print("OK")'

# 快速出图
python sionna_rt_quickstart.py --samples 1e6 --cell 10 --size 100 100 --show

# 换场景
python sionna_rt_quickstart.py --scene munich --samples 1e5

# 查看输出数据形状
python -c 'import numpy as np,glob; [print(f,np.load(f).shape) for f in glob.glob("sionna_out/*.npy")]'
```

---

## 8. 在 Jupyter 里跑（推荐，已配好）

已交付 `Sionna_RT_入门.ipynb`（14 个 cell），从场景加载到覆盖图、稀疏采样、CIR 全流程，**已在本地 Jupyter 内核实际执行验证通过**：21 秒、0 错误、覆盖图正常显示、三个 `.npy` 全部生成。

**环境（已配好，不用再做）**
- 本地 Python 已装 `jupyter` + `ipykernel`；
- 注册了专用内核 **`Python 3.13 (Sionna RT + CUDA)`**，内置 `MI_PY_DRJIT_VARIANT=cuda`，不用每次手动设环境变量；
- VSCode 的 Jupyter / Python 扩展均已安装。

**怎么用**
1. VSCode 打开工作区，双击 `Sionna_RT_入门.ipynb`；
2. 右上角内核选 **Python 3.13 (Sionna RT + CUDA)**（notebook 元数据已指定，通常自动选中）；
3. 逐个 cell 跑（Shift+Enter）。第一次跑到 `RadioMapSolver` 会有 OptiX JIT 编译，输出一堆 Warning 属正常，等十几秒即可；
4. 输出在 `sionna_notebook_out/`：`sparse_samples.npy`（50 点）、`radio_map_path_gain.npy`（真值）、`cir_rx.npy`（多径 CIR）。

想在浏览器里用 JupyterLab 也行：

```bash
python -m jupyter lab
```

**注意**：notebook 里没有用 `torch`（本地未安装），GPU 检测走 `nvidia-smi`；别往 notebook 里加 torch 相关代码，除非先装。

### 8.1 Radio Maps 官方教程（中文改编版）

已交付 `Sionna_RadioMaps_教程.ipynb`（24 个 cell），改编自[官方 Tutorial on Radio Maps](https://nvlabs.github.io/sionna/rt/tutorials/Radio-Maps.html)，**已在本地实跑验证通过**：14 张图、0 错误。内容包括：

| 节 | 内容 |
|---|---|
| 1~4 | 空场景单发射机、三种指标（path_gain/RSS/SINR）、发射功率与噪声、张量访问 |
| 5~7 | 多发射机、单 TX vs 最大 SINR、CDF、用户关联、按条件采样用户位置 |
| 8~10 | 方向图对比、etoile 真实城区场景、为采样位置生成 CIR |

**针对 2.0 的三处适配**（2.2 官方版直接跑会报错）：
1. `sample_positions()` 2.0 返回 **2 个值**（pos, cell_ids），2.2 返回 3 个（多 num_valid）；
2. `cir()` 2.0 多发射机时 tuple 两元素 shape 不同，需按 shape 判断是 (real, imag) 还是 (coef, delay)；
3. numpy float64 坐标传给 `mi.Point3f` 会报错，需 `float(...)` 或 `dtype=np.float32` 转换。

参数也按 4060 缩小：官方 `samples_per_tx=1e7` + 5m 网格 + 400m 范围 → 本地 `1e6` + 20m 网格 + 200m 范围，全流程约 17 秒。

输出在 `sionna_notebook_out/`：`sampled_user_positions.npy`、`cir_etoile.npy` 等。上一个入门 notebook 的输出也在同目录，文件名不冲突。

### 8.2 场景加载与编辑教程（中文改编版）

已交付 `Sionna_SceneEdit_教程.ipynb`（18 个 cell），改编自[官方 Tutorial on Loading and Editing of Scenes](https://nvlabs.github.io/sionna/rt/tutorials/Scene-Edit.html)，**本地实跑验证通过**：10 张渲染图、0 错误、20 秒。内容包括：

| 节 | 内容 |
|---|---|
| 1 | `load_scene()` 对象合并对比（7→5 个物体）、`merge_shapes_exclude_regex` 正则排除 |
| 2~4 | 添加 10 辆金属车、圆环排布与朝向、放大 2 倍、删除物体 |
| 5 | 编辑后场景上放发射机/接收机、算路径、`render(paths=...)` 可视化 |

**2.0 适配点**：DrJit 算出的坐标是 float32 张量，赋给 `SceneObject.position` / `Receiver` 前用 `float(...)` 显式转换，避免 numpy float64 触发 `mi.Point3f` 报错。删除车后接收机数量相应改为 `num_cars-1`。

**你的方向关联**：这套"导入建筑群 → 调材质 → 撒接收机 → 渲染/出 CIR"的管线，正是 NeRF/3DGS 辐射场重建生成训练数据的核心工具。

### 8.3 三个 notebook 的公共写法已统一（2026-11-30）

三个 notebook 里**同一段 API 的写法逐字相同**，对齐官方文档，方便对照文档调参数：

| 公共块 | 内容 |
|---|---|
| 导入块 | 完全相同的 imports + `to_numpy()` + `MI_PY_DRJIT_VARIANT=cuda` |
| 天线配置 | `tr38901` / `V`（发射）+ `dipole` / `cross`（接收），带 `vertical_spacing=0.5`、`horizontal_spacing=0.5` |
| 发射机 | `Transmitter(name="tx", position=[8.5, 21, 27], display_radius=2)`，官方 keyword 写法 |

三个 notebook 现在都用 **munich 场景**（官方教程同款），只在教学主题上不同：入门=覆盖图真值、RadioMaps=指标/关联/采样、SceneEdit=场景编辑。SceneEdit 的发射机位置按 etoile 场景调整，写法仍一致。

**已验证**：三个 notebook 全部本地实跑通过（0 错误；分别 1 / 14 / 10 张图）。要改公共参数（比如换成 `iso` 天线、改 spacing），只改一个 notebook 的那段，复制到另两个即可。

### 8.4 载波频率统一为 28 GHz（2026-11-30）

三个 notebook 的 `scene.frequency` 全部改成官方写法 `28e9`，注释也照抄官方文档：

```python
scene.frequency = 28e9  # in Hz; implicitly updates RadioMaterials that implement frequency-dependent properties
```

**为什么改**：官方 Materials 教程设 28 GHz 演示材料参数（`eta_r` / `sigma`）随频率自动更新。之前我写的 `3.5e9` 与官方文档不一致，现已统一。注意 `spacing=0.5` 是"0.5 倍波长"，波长 `λ=c/f`，所以频率改了之后阵元实际物理间距也跟着变——这正是官方文档里 spacing 用倍数的原因。

**已验证**：28 GHz 下三个 notebook 全部实跑通过（0 错误；1 / 14 / 10 张图）。毫米波路径损耗更大，覆盖图 dB 数值比 3.5 GHz 整体更低，属正常物理现象。若你的论文侧重 Sub-6（3.5 GHz），把三个文件里这一行改回 `3.5e9` 即可。

### 8.5 三个 notebook 已改为官方原文逐字导入（2026-11-30）

**这是最终版本**：不再用中文改编版，直接从官方 GitHub（`NVlabs/sionna-rt/v2.2.0/tutorials/`）拉取原文，逐 cell 导入。你对照官方文档时，代码、注释、cell 顺序**一一对应**。

| notebook | 官方来源 | code cell 数 | 实跑结果 |
|---|---|---|---|
| `Sionna_RT_入门.ipynb` | `Introduction.ipynb` | 22（与官方一致） | 0 错误，7 张图 |
| `Sionna_RadioMaps_教程.ipynb` | `Radio-Maps.ipynb` | 26（与官方一致） | 0 错误，23 张图 |
| `Sionna_SceneEdit_教程.ipynb` | `Scene-Edit.ipynb` | 12（与官方一致） | 0 错误，6 张图 |

**官方教程里你现在能直接看到的写法**（之前改编版缺失的）：
- `tx.look_at(rx)  # Transmitter points towards receiver`（入门 cell 29）
- `scene.frequency = 28e9`（入门 cell 27）
- `a, tau = paths.cir(normalize_delays=True, out_type="numpy")`、`paths.cfr()`、`paths.taps()`、多普勒 velocity、radio map 渲染——全部官方原文

**仅三处本地适配**（官方代码 cell 一字未改）：
1. 导入 cell 注入 `os.environ.setdefault("MI_PY_DRJIT_VARIANT", "cuda")`（4060 走 GPU）；
2. `samples_per_tx` 的 `10**7`/`10**8` 降到 `10**6`（8GB 显存），Introduction 的 radio map 官方本来就是 `10**6` 未动；
3. RadioMaps 导入 cell 加兼容补丁：2.0 的 `sample_positions()` 返回 2 值，补丁补齐为官方 2.2 的 3 值——**因此官方那 4 处 `pos, cell_ids, num_valid = ...` 可以逐字照抄**。

首个 markdown cell 改成了中文说明（来源链接 + 适配点），其余全是官方原文。
