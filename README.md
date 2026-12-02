# Sionna RT 学习项目

Sionna RT 官方教程逐 cell 中文笔记 + 本地复现实验。三个 notebook 与官方 v2.2.0 教程代码逐字一致，笔记与注释已中文化，可在 VSCode Jupyter 中直接运行。

## 环境

- Python 3.13 + `sionna-rt==2.0.0` + `mitsuba==3.7.1` + `drjit==1.2.0`
- GPU：RTX 4060（8GB）。首次运行 `PathSolver` / `scene.render()` 有 OptiX JIT 编译 Warning，属正常。
- 导入 cell 注入 `MI_PY_DRJIT_VARIANT=cuda`；采样数 `10**7/10**8` 降为 `10**6` 以适配显存。

## 文件结构

| 文件 | 说明 |
|---|---|
| `Sionn RT学习教程.ipynb` | 官方 Introduction 教程（49 cells / 22 代码） |
| `Sionna_RadioMaps_教程.ipynb` | 官方 Radio Maps 教程（56 cells / 26 代码） |
| `Sionna_SceneEdit_教程.ipynb` | 官方 Scene Edit 教程（33 cells / 12 代码） |
| `Sionna学习指南.md` | 学习路线、环境配置、API 速查、避坑记录 |
| `sionna_rt_quickstart.py` | 脚本版快速上手：生成射频地图、采样、CIR |
| `radio_map_baseline.py` | 稀疏测量点插值重建 baseline（nearest/linear/cubic/RBF）+ RMSE、鲁棒性 |
| `sionna_local_test/` | quickstart 与 baseline 的运行产物（npy、png、结果文本） |
| `sionna_notebook_out/` | notebook 运行导出的 npy 数据 |
| `run_local*.log` | 本地调试运行日志 |

## 使用方式

1. VSCode 打开本仓库，选择带 ⭐ 的 Python 3.13 内核（已配置 Jupyter kernel：`Python 3.13 (Sionna RT + CUDA)`）。
2. 按顺序打开三个 notebook，逐 cell 运行即可；每个 cell 的运行输出均已保留。
3. 脚本复现：`python sionna_rt_quickstart.py`，再 `python radio_map_baseline.py`。

## 说明

- 三个 notebook 的代码与官方 v2.2.0 原文逐字一致，方便对照官方文档调 API。
- 唯一必要适配：导入 cell 的 CUDA 后端注入、采样数下调、Radio Maps 中 `sample_positions()` 的 2.0/2.2 返回值兼容补丁。
- 官方来源：[Introduction](https://nvlabs.github.io/sionna/rt/tutorials/Introduction.html) · [Radio Maps](https://nvlabs.github.io/sionna/rt/tutorials/Radio-Maps.html) · [Scene Edit](https://nvlabs.github.io/sionna/rt/tutorials/Scene-Edit.html)

MIT License.
