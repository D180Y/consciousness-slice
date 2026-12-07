# 可验证研究工作台

## 定位

面向科研团队的本地研究工作台：附加资料、提问、逐条核查断言、保存研究过程，并导出可交付的审计报告。

## 已实现

- 研究项目与研究会话管理
- 研究资料保存（空行分段为 `[S1]`、`[S2]`）
- 对话、断言、置信度与核查结果持久化
- 两遍处理：生成回答 → 逐条核查断言是否被资料支持
- 数学模式：积分、方程、矩阵等问题自动调用 sympy / numpy，工具结果作为可核查证据
- 断言分类：有来源 / 推断 / 未验证
- 认知轨迹面板：断言卡片、核查结论、待验证问题
- 审计报告导出：资料、问答、断言表、免责声明
- 内置“论文摘要核查”示例项目与“载入示例”按钮，首次打开即可看到完整流程
- DeepSeek / OpenAI 兼容接口；无 Key 时进入演示模式

## 启动

```powershell
python run.py --port 8765
```

- 研究工作台：http://127.0.0.1:8765/chat
- 认知引擎实验台：http://127.0.0.1:8765/

## 配置

在项目根目录的 `config.local.json` 中填写。云端：

```json
{
  "provider": "deepseek",
  "api_key": "sk-...",
  "base_url": "https://api.deepseek.com",
  "model": "deepseek-chat"
}
```

本地 Ollama：

```json
{
  "provider": "ollama",
  "api_key": "ollama",
  "base_url": "http://127.0.0.1:11434/v1",
  "model": "deepseek-zh:latest",
  "json_mode": false,
  "context_chars": 12000,
  "num_ctx": 16384,
  "timeout": 300,
  "max_tokens": 1600
}
```

`num_ctx` 必须大于资料的 token 量，否则 Ollama 会报上下文不足；`context_chars` 控制超长资料按相关性选段的预算。该文件已被 `.gitignore` 忽略。

## 数学工具

数学模式默认开启（`"math_tools": true`），可选依赖：

```powershell
pip install sympy numpy
```

未安装时其他功能不受影响，数学问题只会提示工具不可用。工具调用只允许白名单 op，不执行模型生成的任意代码；表达式、矩阵和数组均有尺寸上限。

## 当前边界

- 本地单组织部署，没有账号、权限、多租户和在线计费。
- 支持粘贴文本，以及 txt / md / csv / docx 文件导入；PDF、Zotero、PubMed 尚未接入。
- 审计报告是过程记录，不构成人工事实认证或法律意见。
- 演示模式用于走通流程，不代表真实模型质量。
