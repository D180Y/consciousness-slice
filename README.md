# Consciousness Slice · 可验证研究工作台

A local, verifiable research workbench for LLM answers: paste sources, ask questions, and get every claim labelled as **sourced / inferred / unverified**, with a second audit pass and an exportable audit report. Built on the DeepSeek-compatible API; runs with the Python standard library only.

面向科研场景的本地研究工作台：附加资料、提问、逐条核查断言、保存研究过程，并导出审计报告。

## 快速开始

```powershell
python run.py --port 8765
```

- 研究工作台：http://127.0.0.1:8765/chat
- 认知引擎实验台：http://127.0.0.1:8765/

Windows 也可以直接双击 `start.bat`。

首次打开内置「论文摘要核查」示例项目，可直接查看完整流程，或点击「载入示例」恢复。

## 配置真实模型

复制 `config.local.example.json` 为 `config.local.json`，填入 DeepSeek Key：

```json
{
  "api_key": "sk-...",
  "base_url": "https://api.deepseek.com",
  "model": "deepseek-chat"
}
```

不填 Key 时进入演示模式，所有界面与流程仍可使用。

## 功能

- 研究项目与研究会话管理
- 研究资料保存（空行分段为 `[S1]`、`[S2]`）
- 对话与断言核查持久化（SQLite）
- 两遍处理：生成回答 → 逐条核查断言是否被资料支持
- 断言分类：有来源 / 推断 / 未验证，附置信度与核查理由
- 审计报告导出（HTML）
- 附赠：八层认知引擎仿真实验台与科学史双盲校准实验

## 文档

- [产品说明](docs/product/README.md)
- [研究资产](docs/research/README.md)
- [文档索引](docs/README.md)

## 边界

- 本地单组织部署，无账号、权限、多租户与计费。
- 仅支持粘贴文本资料，未接入 PDF、Zotero、PubMed。
- 审计报告是过程记录，不构成人工事实认证。
- 研究实验样本有限，F1 与 κ 不构成统计显著性证据。

## 许可

MIT License，见 [LICENSE](LICENSE)。
