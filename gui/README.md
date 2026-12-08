# 网页工作台：手动运行与开发

普通安装、转换教程和卸载步骤见[项目首页](../README.md)。本文说明手动环境配置、模块职责与开发验证，所有命令均从仓库根目录执行。

## 当前功能

- 选择本地模型目录
- 选择 RK3588 或 RK3576 目标平台预设
- 自由选择 W8A8、W8A8 / G128、W4A16 或 W4A16 / G128 量化方式
- 支持 Qwen2.5-VL、Qwen3-VL 和 Qwen3.5 视觉模型转换
- 指定校准数据 JSON
- 实时增量查看转换日志
- 同时只运行一个转换任务

模型转换由官方 `rkllm_toolkit` 完成。界面不会上传模型文件。
视觉模式使用项目内置的多模态校准样本，并同时生成视觉 RKNN 和语言 RKLLM 文件。
启动时自动保留最近 10 份任务配置和最近 3 个视觉转换临时目录；模型输出不会被自动删除。
本目录不提供 GGUF 推理或独立 NPU 后端，也不依赖拆出的研究项目。

## 模块职责

| 文件 | 职责 |
| --- | --- |
| `app.py` | 启动入口 |
| `server.py` | 本地 HTTP 服务、参数校验、任务管理与日志接口 |
| `runtime.py` | 运行平台识别、托管环境与 Python 路径选择 |
| `worker.py` | 调用官方工具，执行文本或视觉转换流程 |
| `index.html`、`app.js`、`style.css` | 网页界面与交互 |
| `runs/` | 本地任务配置、转换临时目录与默认输出，不进入 Git |

## 运行环境

推荐使用安装器管理两个独立的 Python 3.10 环境：

- 语言环境（LLM）：界面、RKLLM、ONNX 导出和校准数据生成
- 视觉环境（Vision）：RKNN Toolkit2 和视觉 RKNN 转换

两个环境由项目自动管理，不会修改你已有的 Conda 或 micromamba 环境。
这是因为 RKLLM 要求 Torch 2.6，而 RKNN Toolkit2 要求 Torch 不高于 2.4，
两者不能安装在同一个环境中。视觉环境还会固定兼容版本的 setuptools，
因为当前 RKNN Toolkit2 仍使用 `pkg_resources`。

仓库内置的官方转换 wheel 面向 CPython 3.10、Linux x86_64。
Linux x86_64 和 Windows + WSL2 可使用；ARM64 主机、原生 Windows 不在当前转换环境支持范围内。

## 手动运行

如果自行管理环境，先准备两个独立的 Python 3.10 环境。在语言环境中安装：

```bash
python -m pip install -r rkllm-toolkit/packages/requirements.txt
python -m pip install --no-deps rkllm-toolkit/packages/rkllm_toolkit-1.3.1-cp310-cp310-linux_x86_64.whl
python -m pip install -r gui/requirements.txt
```

切换到视觉环境后单独安装视觉依赖：

```bash
python -m pip install -r gui/requirements-visual.txt \
  -i https://mirrors.aliyun.com/pypi/simple
```

启动界面时设置两个 Python 路径：

```bash
export RKLLM_WORKBENCH_LLM_PYTHON=/路径/llm/bin/python
export RKLLM_WORKBENCH_VISION_PYTHON=/路径/vision/bin/python
"$RKLLM_WORKBENCH_LLM_PYTHON" gui/app.py
```

然后打开 `http://127.0.0.1:7860`。

## 开发验证

```bash
python3 -m unittest discover -s tests -v
```

测试仅需 Python 标准库，不下载模型、不安装 Toolkit、不执行真实转换。
实际转换仍需匹配的官方工具、模型文件与校准数据；板端部署请参考 [SDK 文档导航](../doc/README.md)。
