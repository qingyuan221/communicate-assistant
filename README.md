# notes-agent

能检索你本地所有笔记和文档，回答“我之前记过关于 X 的内容”，并帮你整理、归档、生成摘要的 agent。

## 使用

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
