# SDK 文档与部署示例

本仓库维护官方模型转换流程、环境管理与网页 GUI。以下 SDK 手册、示例和性能数据随官方 rknn-llm v1.3.1 保留，不代表本项目自研实现或新增支持的模型范围。

## 工作台文档

- [安装、转换、常见问题与卸载](../README.md)
- [手动环境配置、模块职责与开发验证](../gui/README.md)

## 官方 SDK 资料

| 文档 | 用途 |
| --- | --- |
| [RKLLM SDK 中文手册](Rockchip_RKLLM_SDK_CN_1.3.1.pdf) | 转换参数、运行接口与部署说明 |
| [RKLLM SDK 英文手册](Rockchip_RKLLM_SDK_EN_1.3.1.pdf) | 英文版 SDK 使用说明 |
| [SDK 更新记录](../CHANGELOG.md) | 上游版本与功能变更 |
| [官方性能参考](../benchmark.md) | 官方 RKLLM Runtime 的模型、量化和平台测试数据 |

性能参考中的结果受模型、量化、序列长度及板端频率等条件影响，不是网页工作台的性能承诺，也不是独立 GGUF 后端的实测数据。

## 板端示例

- [文本模型导出与推理](../examples/rkllm_api_demo/README.md)
- [多模态模型导出与推理](../examples/multimodal_model_demo/README.md)
- [RKLLM 服务部署](../examples/rkllm_server_demo/README.md)

示例列出的模型和功能属于官方 SDK 支持范围，不意味着都已接入 GUI。GUI 当前提供的入口以项目首页和实际界面为准。

## 研究项目边界

GGUF 直接推理、独立 NPU 后端及底层性能研究属于独立项目 `rk3588-llm`，不参与本工作台安装或运行。原独立转换实验和研究报告已迁出本目录；不要将历史实验命令当成当前工作台的功能入口。
