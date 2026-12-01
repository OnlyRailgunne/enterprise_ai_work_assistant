# Enterprise AI Work Assistant

基于 Agent 的企业工作助手 MVP。它不只是 LLM Chatbot：应用会将用户目标规范化并路由到对话、企业知识、项目/任务工具或 Agent 执行路径，并通过持久化状态和人工审批处理任务变更。

> 当前定位为开发与演示用 MVP，不代表已具备生产身份认证、完整数据库初始化或生产部署能力。

## 核心功能

- **Conversation**：支持基于会话的多轮对话。
- **Enterprise Knowledge RAG**：检索企业知识文档并返回来源；知识数据需预先入库。
- **Project / Task Query**：查询项目、任务列表和任务详情。
- **Task Management**：创建、更新、完成、软取消和恢复任务；高风险字段变更要求审批。
- **Human-in-the-Loop Approval**：持久化任务审批；Email HITL 保留独立的 Graph interrupt/resume 流程。
- **Email Agent**：支持邮件草稿和审批流程；尚未接入真实邮件投递 Provider。

## 系统架构

```mermaid
flowchart TD
    U[用户] --> UI[Vue 前端]
    UI --> API[FastAPI Chat / Approval API]
    API --> GRAPH[LangGraph]
    GRAPH --> API
    API --> UI
    GRAPH --> NORMALIZER[Goal Normalizer]
    NORMALIZER --> COORDINATOR[Coordinator]
    COORDINATOR --> CONVERSATION[Conversation 响应]
    COORDINATOR --> KNOWLEDGE[Knowledge Tool]
    COORDINATOR --> PROJECT[Project Tool]
    COORDINATOR --> TASK_TOOL[Task Tool]
    KNOWLEDGE --> DB_ACCESS[PostgreSQL 数据访问]
    PROJECT --> DB_ACCESS
    TASK_TOOL --> TASK_SERVICE[Task Service：任务写操作与批准事务]
    TASK_SERVICE --> DB_ACCESS
    DB_ACCESS --> PG[(PostgreSQL)]
    COORDINATOR --> ROUTING[Agent Routing]
    ROUTING --> OTHER_AGENTS[Planning / Communication Agents]
    OTHER_AGENTS --> GRAPH
    ROUTING --> EMAIL_AGENT[Email Agent]
    COORDINATOR --> TASK_APPROVAL[Task HITL：审批快照]
    TASK_APPROVAL --> API
    API --> TASK_APPROVAL_DB[Task HITL：应用级审批持久化]
    TASK_APPROVAL_DB --> PG
    API --> TASK_APPROVAL_API[Task HITL：审批决策 API]
    TASK_APPROVAL_API --> TASK_SERVICE
    EMAIL_AGENT --> EMAIL_INTERRUPT[LangGraph interrupt]
    EMAIL_INTERRUPT --> API
    API --> EMAIL_APPROVAL_DB[Chat API：Email Approval 持久化]
    EMAIL_APPROVAL_DB --> PG
    UI --> APPROVAL_API[POST /approval：Email 决策]
    APPROVAL_API --> EMAIL_APPROVAL_DB
    APPROVAL_API --> RESUME[resume_agent]
    RESUME --> GRAPH
    GRAPH --> CHECKPOINT[PostgresSaver Checkpoint]
    CHECKPOINT --> PG
```

## 关键工程设计

- **Cross-turn State Isolation**：通过 `turn_id` / `result_turn_id` 校验结构化结果属于当前轮，避免复用上一轮结果。
- **Idempotency**：Task 写操作使用 `request_id` 幂等，并记录操作结果。
- **Task Approval Snapshot**：审批时使用持久化的任务版本和变更快照，不重新解释原始自然语言请求。
- **Transactional Approval**：批准任务变更时，将任务更新、操作记录和审批终态放在同一事务中。
- **Fail-closed Production Write Protection**：Task 写入只在 `APP_ENV=development` 或 `test` 下使用本地身份；其他环境没有可信身份 provider 时拒绝写入。客户端 actor ID 不作为可信身份。

## 技术栈

Python、FastAPI、PostgreSQL、pgvector、LangGraph、MCP、Vue、TypeScript、Groq。

## 测试与验证

以下均为项目文档记录的**历史验证结果**，原记录未注明执行日期和 commit；**本轮文档修改没有重新运行这些验证**。

| 验证类型 | 历史记录与范围 |
| --- | --- |
| 后端自动化测试 | `263 passed, 4 skipped`；跳过项记录为 opt-in 真实 LLM Normalizer 测试。 |
| 前端检查 | `npm run typecheck` 与 `npm run build` 曾报告通过。 |
| 浏览器联调 | 历史记录覆盖 Task 创建、普通字段修改、完成、取消、恢复、截止日期审批批准/拒绝及刷新后恢复；负责人和项目归属审批的浏览器级流程未覆盖。 |
| 真实 Groq Normalizer 抽样 | 30 条、10 类意图/能力；首轮 28 条通过，2 条遇到 429 TPM 限流，重试后通过。该抽样只评估 Normalizer 分类和关键实体，不是整个项目的端到端成功率。 |

详细测试命令、验证边界和本地使用说明见[中文开发指南](docs/task-management-and-project-guide.zh-CN.md)。

## 快速启动

### 后端

需要 Python、PostgreSQL，以及可用的 Groq API 凭据。应用读取以下环境变量：

- `DATABASE_URL`：PostgreSQL 连接地址。
- `GROQ_API_KEY`：Groq 客户端使用的 API 凭据。
- `APP_ENV`：Task 写入身份策略；本地演示使用 `development`。
- `GROQ_MODEL`：可选模型覆盖。
- `TASK_DEV_REQUESTER_ID`、`TASK_DEV_APPROVER_ID`：可选的本地 requester / approver ID 覆盖。

例如，在启动后端的同一个终端中通过进程环境变量提供配置（占位符需在本地替换；不要提交密钥）：

```bash
export DATABASE_URL="postgresql://<user>:<password>@<host>:<port>/<database>"
export GROQ_API_KEY="<your-groq-api-key>"
export APP_ENV="development"
```

此示例直接设置启动进程继承的 shell 环境变量，不依赖 `.env` 自动加载。

在项目根目录创建环境并安装后端依赖：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
APP_ENV=development .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

数据库必须先具备应用依赖的基础表。仓库没有完整的全新数据库初始化流程；Task 相关 SQL 的前置条件与顺序见[中文开发指南的数据库迁移说明](docs/task-management-and-project-guide.zh-CN.md#数据库迁移与初始化边界)。

FastAPI 启动时的 `PostgresSaver.setup()` 只初始化 LangGraph checkpoint 结构，不会执行 Task 业务 migration。

### 前端

另开终端：

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

默认开发地址为 `http://localhost:5173`。Vite 将 `/chat` 和 `/approval` 请求代理到 `http://localhost:8000`。生产部署配置目前不包含在仓库中。

## 当前限制与 Roadmap

以下是待完成事项，不代表已经实现：

- 提供可重复、完整的全新数据库初始化流程。
- 提供可复现的 RAG 文档导入与索引流程。
- 接入生产身份认证与授权。
- 接入并验证真实邮件 Provider。
- 增加尚未覆盖的负责人及项目归属审批浏览器验证。
- 补齐 Docker、Docker Compose、Nginx 与生产部署配置。
