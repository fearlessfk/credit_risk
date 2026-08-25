# Project: credit_project (量化 / 数据科学)

> **继承**：[`C:\Users\86176\CLAUDE.md`](file:///C:/Users/86176/CLAUDE.md) 全局规则。冲突时以本文档为准。
> **首次创建**：2026-08-25

## 项目定位

- 量化研究 / 风控建模 / 数据科学项目。
- 工作流：ETL → 特征工程 → ML 建模 → Walk-Forward 回测 → 风险指标。
- **生产级** OOP Python 项目，不是 Notebook 草稿。

## 目录约定

```
credit_project/
├── CLAUDE.md                   # 本文件（项目级规则）
├── memory/                     # 记忆目录（必维护）
│   ├── MEMORY.md               # 索引
│   └── {项目代号}_{动作}_{日期}.md
└── ...
```

## 当前 MCP 配置

| Server | 来源 | 状态 |
|---|---|---|
| `word-document-server` | 全局 [mcp.json](file:///C:/Users/86176/AppData/Roaming/Trae%20CN/User/mcp.json) | ✅ |
| `context7` | 全局（同步自插件） | ✅ |
| `github-mcp` | 全局（同步自插件） | ✅ |
| `playwright-mcp` | 全局 + 项目级 + 插件 | ✅ |

## 常用命令

```bash
# 验证 Playwright MCP 包装
npx -y @playwright/mcp@latest --help
```

## 红线（继承全局 + 项目特化）

- **No Look-ahead Bias**：时序特征 / 回测改动前必须自检 shift(-1) 与 rolling 边界。
- **Vectorization First**：DataFrame 禁止 iterrows；Pandas/NumPy 向量化优先。
