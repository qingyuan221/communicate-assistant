# notes-agent

能检索你本地所有笔记和文档，回答“我之前记过关于 X 的内容”，并帮你整理、归档、生成摘要的 agent。

## 使用

支持 `.md`、`.markdown`、`.txt`、`.docx`（旧版二进制 `.doc` 暂不支持）。

```powershell
python -m agent.cli ingest
python -m agent.cli search "关键词"
python -m agent.cli ask "我之前记过关于记忆的内容吗"
python -m agent.cli chat
```

## 密钥与隐私

- API Key 等敏感信息通过环境变量或 `.env` 提供，不要写进代码
- `.env`、`*.key`、`*.pem`、`secrets.*` 已被 `.gitignore` 忽略
- 提交前先检查 `git status` 和 `git diff`，避免把密钥带进提交

## 接入真实 API

设置环境变量后，检索会自动改用 OpenAI embedding，问答会改用 LLM 工具循环：

```powershell
$env:OPENAI_API_KEY="sk-..."
$env:EMBEDDING_PROVIDER="auto"
$env:OPENAI_EMBEDDING_MODEL="text-embedding-3-small"
$env:CHAT_MODEL="gpt-4o-mini"
$env:OPENAI_BASE_URL="https://api.openai.com/v1"
```

- `EMBEDDING_PROVIDER`：`auto`（有 key 用 API，否则本地）/ `local` / `openai`
- 没有配置 key 时自动回退到本地哈希向量和规则路由，项目依然完整可用
- 也可以换成任何 OpenAI 兼容服务（DeepSeek、本地 vLLM 等），只需改 `OPENAI_BASE_URL`
