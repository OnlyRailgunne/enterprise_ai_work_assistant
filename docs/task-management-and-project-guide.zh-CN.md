# 企业 AI 工作助手：项目说明与使用指南

本文面向本地开发、功能演示和代码导航，介绍项目当前主要能力、任务操作方式，以及请求在各层之间传递的数据。它描述的是当前 MVP，不代表生产环境已经具备完整身份认证或部署能力。

## 项目进度概览

当前代码包含 FastAPI、PostgreSQL、LangGraph、Groq LLM、企业知识检索和 Vue 前端。已实现的主要能力包括：

- 对话与多轮会话状态。
- 企业知识检索（RAG）。
- 项目读取和任务列表/详情查询。
- 创建、更新、完成、软取消和恢复任务。
- 对任务负责人、项目归属、截止日期修改实施审批。
- Email 草稿和既有 Email HITL 流程；尚未接入真实邮件投递 Provider。
- 任务操作记录、幂等请求、乐观锁和审批状态持久化。

既有验证记录报告了部分 Task Management 浏览器联调；未覆盖负责人和项目归属审批的浏览器流程。本指南后文会标明该记录的范围和历史性质；本轮文档修改没有重新运行测试或浏览器联调。

## 本地运行

### 后端

准备 Python 环境并安装后端依赖：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

应用使用以下环境变量；本指南只列变量名和用途，不包含任何密钥值：

- `DATABASE_URL`：PostgreSQL 连接地址。
- `GROQ_API_KEY`：Groq SDK 使用的 API 凭据。
- `GROQ_MODEL`：可选，覆盖默认模型。
- `APP_ENV`：Task 写入身份策略；未设置时按 production 处理。Task 写入仅在 `development` 或 `test` 下提供本地身份。
- `TASK_DEV_REQUESTER_ID`、`TASK_DEV_APPROVER_ID`：可选，覆盖开发/测试环境的本地 requester 和 approver ID。

`app/main.py` 调用 `load_dotenv()`；也可直接在启动进程的环境中提供这些变量。不要把客户端传入的 actor ID 当作身份凭据。启动命令：

```bash
APP_ENV=development .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

开发模式由服务端提供不同的本地申请人和审批人身份；可用上述两个 ID 变量覆盖默认值。生产环境尚未接入可信认证和授权 provider，任务写操作会 fail closed。

FastAPI 启动时会调用 `PostgresSaver.setup()` 初始化 LangGraph checkpoint 所需结构并编译图。它只负责 checkpoint，不会执行 `tasks`、`task_operations` 或业务审批 schema 的 migration；业务数据库迁移需另行审查和执行。

### 前端

另开终端，从 `frontend/` 安装 lockfile 锁定的依赖并运行开发服务器：

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

打开 `http://localhost:5173`。Vite 会将 `/chat` 和 `/approval` 请求代理到 `http://localhost:8000`，因此浏览器请求由开发服务器转发给 FastAPI。浏览器使用 `localStorage` 中的 session ID；“新建会话”会生成新的 session。刷新会恢复当前有效的 Task approval 卡片，但不会恢复完整聊天消息记录。

前端检查命令：

```bash
cd frontend
npm run typecheck
npm run build
```

### 数据库迁移与初始化边界

仓库没有完整的全新数据库初始化流程。当前 SQL 脚本只覆盖部分业务表和后续迁移；应用还依赖已有的 `employees`、`sessions`、`messages` 等基础表，RAG 还依赖 pgvector 及文档/chunk 数据结构。它们没有在仓库中形成一套可从空数据库完整执行的初始化方案。

对已有基础 schema 的 Task Management 迁移，执行前先核对目标数据库、当前 schema、备份和迁移历史。脚本之间的依赖顺序为：

1. 确认基础表已存在：至少包括 `employees`、`sessions`，以及应用消息存储所需的 `messages`；还需具备 Task、Project 和 Email HITL 所需的既有表依赖。
2. 在相应前置表已存在的数据库上，审查并执行 [create_projects_table.sql](../app/create_projects_table.sql)、[create_tasks_table.sql](../app/create_tasks_table.sql) 和 [create_hitl_approvals_table.sql](../app/create_hitl_approvals_table.sql)。其中 Task 表依赖 `employees`，HITL approvals 表依赖 `sessions`。
3. 确认 `projects` 和 `tasks` 已存在后，执行 [migrate_tasks_add_project.sql](../app/migrate_tasks_add_project.sql)。
4. 确认 `tasks.project_id`、`hitl_approvals`、`sessions` 等依赖均满足后，再执行 [migrate_task_management.sql](../app/migrate_task_management.sql)。它会增加任务版本、审批字段与约束，并创建 `task_operations`。

`migrate_tasks_add_project.sql` 中外键约束使用普通 `ADD CONSTRAINT`，重跑前必须确认该约束是否已存在，不能把它当作可无条件重复执行的初始化脚本。以上为代码依赖说明，不是数据库迁移操作；FastAPI 启动不会自动执行这些业务 DDL。`PostgresSaver.setup()` 与以上迁移互相独立。

## 用户功能说明

### 对话与知识查询

在聊天框输入自然语言。简单问候走 Conversation；企业信息问题走 Knowledge/RAG。例如：

```text
你好
What is our remote work policy?
What is our expense reimbursement policy?
```

检索未命中时，助手不应编造企业事实。

### 项目与任务只读查询

项目编号（例如 `P001`）用于项目或项目任务查询。可询问项目详情、列出项目任务或查询状态筛选。任务详情使用数据库 task UUID；`P001` 是 project ID，不能当作 task UUID。

只读查询保持现有 P3-1 语义，不会执行任务写操作。

### 任务写操作

所有写操作都要求明确意图、目标和参数。创建任务必须提供有效项目和标题；系统不猜项目。

```text
Create a task titled "Prepare quarterly report" in project P001.
Change the title of task <task UUID> to "Updated report".
Complete task <task UUID>.
Cancel task <task UUID>.
Restore task <task UUID>.
```

- 标题、描述、优先级等普通字段可以直接更新。
- 负责人、所属项目和截止日期变更要求审批。
- Update 不允许直接修改任务状态；状态变化必须使用专用操作。
- Cancel 是软取消，不物理删除记录。
- Restore 将已取消任务恢复到 `pending`。
- `completed` 是终态；第一版仅允许 `in_progress`（若历史数据存在）的任务完成或取消，不允许通过普通更新设置状态。
- 描述、负责人和截止日期允许显式清空；项目归属不允许清空。

### 审批

需要审批的修改会返回审批卡片，展示任务、字段前后值、版本、`approval_id` 和 `request_id`。审批者可以批准或拒绝。批准人必须来自服务端可信身份，且不能与申请人相同。

刷新页面时，前端调用 `GET /approval?session_id=...` 恢复该 session 当前有效的任务审批。该恢复接口不恢复完整聊天记录，也不提供 Email 审批列表。`processing` 不会仅因超时自动转为过期。

## 端到端数据流

```text
Vue App.vue
  → frontend/src/api/client.ts
  → FastAPI POST /chat (app/api/chat.py)
  → run_agent (app/agent/service.py)
  → LangGraph START → normalize node
      → Goal Normalizer (app/agent/goal.py)
  → Coordinator node (app/agent/coordinator.py)
      ├─ 直接响应：Conversation
      ├─ 直接调用工具：Knowledge / Project Read / Task Query / Task Write
      └─ 选择 Agent 并委派：Planning / Communication / Email
  → LangGraph end node → run_agent 输出
  → FastAPI 结构化响应 → Vue
```

Normalizer 不是 FastAPI 直接调用的独立 API 层。`POST /chat` 先保存用户消息并调用 `run_agent`；LangGraph 的 `normalize` 节点再调用 Goal Normalizer，将结果写入 Coordinator state，随后 Coordinator 作路由和业务分发决定。图的固定拓扑由 LangGraph 执行，具体分支由 Coordinator 的决策和路由函数控制。

### 各功能的实际路径

- **Conversation**：Normalizer 输出 `intent=conversation` → Coordinator 生成 `respond` action → Graph end node 生成问候语 → Chat API 返回。不会选择 SubAgent。
- **Knowledge/RAG**：Normalizer 输出 `intent=knowledge` → Coordinator 调用 `search_enterprise_knowledge` → `embed_text` 生成 embedding、数据库检索候选 chunks、过滤并附上 source → Coordinator 格式化为文本 → Graph end → API。Knowledge 不经过 task entity gate。仓库包含 `knowledge/*.md` 和加载函数，但未发现完整、可复现的文档入库与 chunk/embedding 索引命令；新环境需要先解决知识数据的准备和导入。
- **Project Read**：Coordinator 直接调用 `app/tools/project.py` 的 project lookup 并返回结构化 project 信息；不进入 Planning Agent。
- **Task Query**：`task.list` / `task.read` 在 Coordinator 直接调用 Task Tool → Task Service/DB 查询并验证结果；不进入 Planning Agent。列表查询要求明确 project ID，读取单个任务使用 task UUID。
- **Task Write**：Coordinator 在 `select_agent()` 前直接调用 `app/tools/task.py` → `app/task_service.py` → `app/db.py`。任务写操作不进入 Planning Agent。
- **Email Agent**：未由上述直接分支处理的请求，由 Coordinator 选择 Agent、构造 delegation，再由 LangGraph 调用 Email Agent。Email Agent 进入 awaiting-human 时，Graph 执行 `interrupt`；Chat API 将中断内容持久化到 `hitl_approvals`。Email 决策经 `/approval` 恢复 LangGraph 执行。

### Task HITL 审批流

```text
POST /chat
  → LangGraph normalize → Coordinator 识别高风险 task.update
  → Coordinator 返回 type=approval_required + 不可变审批快照
  → Chat API 校验可信 requester 并写入 hitl_approvals (pending)
  → ChatResponse(status=approval_required, approval=...)
  → 前端展示审批卡片

GET /approval?session_id=...
  → 查询当前有效 Task approval 并按 requester/approver 身份授权
  → 返回公开审批快照，不返回 execution_token

POST /approval {approval_id, approved}
  → 按精确 approval_id 读取并校验快照、身份、任务版本
  ├─ 拒绝：CAS pending → rejected；不写 task_operations、不改任务
  └─ 批准：CAS pending → processing 并签发 execution_token
       → Task Service / DB 在一个事务内校验 fencing/snapshot/version
       → 更新 task + 写 task_operations + 将 approval 更新为 approved
       → 返回结构化 Task Operation Result
```

Task HITL 不调用 LangGraph `interrupt` 或 `resume_agent`。审批快照和状态保存在应用数据库；重复批准时读取已提交的 operation 结果，执行中断或结果不确定时保留 processing 并要求恢复检查，而不是仅凭超时就盲目重放。每个 session 同时最多有一个 active Task approval。

Email HITL 与之不同：当前运行时 Email Agent 来自 [`app/agent/email_agent.py`](../app/agent/email_agent.py)，由 [`app/agent/service.py`](../app/agent/service.py) 导入并调用；它在图内产生 awaiting-human 状态，由 Graph `interrupt`；`POST /approval` 在识别到 Email approval 后走 legacy email 分支，通过 execution token/CAS 保护后调用 `resume_agent`。Email `sent` 指 Email 草稿表中的数据库业务状态，不是 Task approval 状态；当前 `send_email_draft` 没有调用真实邮件 Provider，因此该状态不代表邮件已投递。

LangGraph 使用 PostgreSQL checkpointer，`thread_id` 配置为当前 `session_id`。每次 `run_agent` 为新调用生成新的 `turn_id`；Coordinator 为当轮结果设置 `result_turn_id`，Graph end node 只在 token 匹配时复用 result。`agent_results` reducer 合并同一轮多个 Agent 的结果，并在新轮空更新时清空旧结果。Checkpoint 保存 Graph 执行状态；Task approval 的应用级状态另存在 `hitl_approvals`，二者不是同一份状态。

## 层间数据结构

### Chat 请求

```json
{
  "session_id": "frontend-generated session ID",
  "message": "用户原始请求",
  "request_id": "业务操作 UUID"
}
```

`ChatRequest.session_id` 在 API schema 中是字符串，当前前端生成 UUID。`request_id` 对一般 Chat 请求是可选的，前端会生成并发送；Task write 必须带有效的 `request_id`，重试同一业务操作时必须复用原值。它与审批记录标识 `approval_id` 不同。

### 标识符的用途

| 标识符 | 用途 |
| --- | --- |
| `session_id` | 应用会话 ID；当前前端生成 UUID，API schema 类型为字符串；用于 `sessions`、消息和业务记录关联，并作为 LangGraph `thread_id` 找到同一会话 checkpoint |
| `turn_id` | 每次 `run_agent` 调用生成的本轮执行 token |
| `result_turn_id` | Coordinator/end node 用于验证结构化结果属于当前轮，避免复用旧轮结果 |
| `task_id` | `tasks.id` 的 UUID，标识一个任务；与 `project_id` 不同 |
| `request_id` | 一次 Task 业务操作的幂等键；数据库按 payload hash 校验，同 ID 不同 payload 会冲突 |
| `operation_id` | 已落库 `task_operations` 操作记录的标识 |
| `approval_id` | `hitl_approvals` 审批记录标识；用于精确读取、批准或拒绝审批，不替代 request_id |

### Goal Normalizer 输出

Normalizer 将原始自然语言整理为结构化意图，例如：

```json
{
  "intent": "task",
  "capability": "task.create",
  "goal": "Create a task",
  "entities": {
    "project_id": "P001",
    "title": "Prepare quarterly report"
  }
}
```

`entities` 放提取出的业务参数，例如 `task_id`、`project_id`、`title`、`changes`。它是下游的解析结果，不是权限或可信身份来源。缺少必要参数时 Coordinator 返回结构化错误，不自行编造值。

### Task Operation 响应

```json
{
  "session_id": "session UUID",
  "status": "completed",
  "task_operation": {
    "type": "task_operation",
    "status": "completed",
    "action": "create",
    "request_id": "业务操作 UUID",
    "operation_id": "持久化操作 UUID",
    "task": {},
    "version": 1,
    "changes": {},
    "idempotent_replay": false
  }
}
```

上例是 Chat API 的成功响应形状示意。状态字段要按层解释：

- `ChatResponse.status`：本次 `/chat` 请求的结果，取 `completed`、`approval_required` 或 `failed`。
- `task_operation.status`（Pydantic `TaskOperationInfo`）：Task 写操作结果，取 `completed` 或 `failed`。
- `task_operation.task.status`：操作后数据库任务自身的业务状态，例如 `pending`、`in_progress`、`completed` 或 `cancelled`；它不表示 API 请求是否成功。
- `ApprovalInfo.state`：持久化审批状态。
- `ApprovalResponse.status`：审批 API 处理结果，取 `completed`、`processing` 或 `error`，不是数据库审批状态。

失败 Task Operation 使用 `task_operation.status: "failed"` 和 `error_code`。`idempotent_replay: true` 表示相同 request ID 对应的既有结果被复用，而非再次执行。

### Approval 数据

高风险修改包含审批快照：`approval_id`、`request_id`、`session_id`、申请人、任务 ID、原始任务版本、规范化变更和展示 diff。批准时执行此快照，不重新让 LLM 解析原请求。

Task approval 状态为 `pending`、`processing`、`approved`、`rejected`、`failed` 或 `expired`。批准任务只有在任务修改、task_operations 记录和审批终态在同一数据库事务提交时才进入 `approved`；拒绝不会生成 task operation。Email 复用 `hitl_approvals` 持久化层，但保留独立的 Email Graph resume 流程；Email 草稿的 `sent` 状态含义见上文，不属于 Task approval 状态。

## 主要文件与职责

| 路径 | 职责 |
| --- | --- |
| `app/main.py` | 创建 FastAPI 应用、数据库 checkpoint 生命周期和路由注册 |
| `app/api/chat.py` | Chat/Approval HTTP 入口、审批创建/决策/恢复、结构化响应 |
| `app/api/schemas.py` | 请求与响应的 Pydantic 契约 |
| `app/api/actor.py` | 开发/测试环境可信 requester 和 approver identity；生产环境 fail closed |
| `app/agent/service.py` | LangGraph 执行、checkpoint、interrupt/resume |
| `app/agent/goal.py` | LLM Goal Normalizer 和结构化 intent/capability/entities |
| `app/agent/coordinator.py` | 全局路由、直接 task write dispatch、审批快照和结构化结果 |
| `app/agent/routing.py`、`app/agent/profiles/` | 选定未被 Coordinator 直接处理的 Agent |
| `app/agent/email_agent.py` | 当前运行时 Email Agent；`app/agent/service.py` 导入并调用 `email_agent` / `resume_email_agent` |
| `app/agent/state.py`、`contracts.py` | Graph state 与结果契约/验证 |
| `app/tools/project.py` | 项目只读查询工具 |
| `app/tools/knowledge.py` | 企业知识检索工具入口 |
| `app/tools/task.py` | Task 参数适配和业务 ID 到数据库 ID 转换 |
| `app/task_service.py` | 任务校验、状态迁移、乐观锁/幂等调用 |
| `app/db.py` | PostgreSQL 持久化、事务、审批 CAS 与 fencing |
| `frontend/src/App.vue` | 对话 UI、任务操作卡、审批卡、恢复和重复提交保护 |
| `frontend/src/api/client.ts`、`types.ts` | HTTP client 和 TypeScript API contract |
| `app/migrate_task_management.sql` | 显式任务管理 schema migration |

任务数据主要存于 `tasks`；实际写操作历史存于 `task_operations`；审批请求及状态存于 `hitl_approvals`。被拒绝的审批不是任务操作，不写成已发生的任务变更。

## API 摘要

- `POST /chat`：传入 `session_id`、`message`；`request_id` 在一般 schema 中可选，但 Task write 必须提供。
- `GET /approval?session_id=<session ID>`：读取 session 当前有效的 Task approval；只返回 Task approval，不是 Email approval 列表。不存在的 session 返回 404；无活动 Task approval 返回 `approval: null`。
- `POST /approval`：请求需包含 `approved`，并至少提供 `approval_id` 或 `session_id`。Task approval 使用精确 `approval_id`；Email 的既有 session-based 审批兼容流程也仍在此 API 中。
- `GET /`：返回固定的基础存活响应；不检查 PostgreSQL、Groq 或其他依赖是否可用，不是 readiness 检查。

审批处理结果和任务操作结果通过结构化字段表达；前端不应解析自然语言判断任务或审批状态。

## 测试与验收

测试配置见 [pytest.ini](../pytest.ini)：默认发现 `tests/`，并声明 `integration` marker。当前 [requirements.txt](../requirements.txt) 未包含 `pytest`，仓库也没有独立的测试依赖清单；运行自动化测试前需确保所用开发环境已安装 pytest 和测试所需依赖。

常用命令：

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m pytest tests/test_task_management_service.py tests/test_task_management_api.py tests/test_task_approval_persistence.py tests/test_task_write_dispatch.py tests/test_goal_normalizer.py -q
.venv/bin/python -m pytest tests/test_task_query.py tests/test_intent_dispatch.py tests/test_same_thread_result_isolation.py tests/test_hitl_phase2_chat_api.py -q
RUN_TASK_QUERY_LLM_INTEGRATION=1 .venv/bin/python -m pytest tests/test_task_query_normalizer_integration.py -q
cd frontend && npm run typecheck && npm run build
```

### 历史验证记录

以下结果来自此前的项目验证记录，不是本轮文档修改期间重新执行的结果。原记录没有注明运行日期或 commit，因此不能据此判断它们是否覆盖当前工作区的每一项变更。

- 全量后端：`263 passed, 4 skipped`。这 4 个默认跳过的测试是 opt-in 真实 LLM Normalizer 测试。
- 显式启用 `RUN_TASK_QUERY_LLM_INTEGRATION=1` 后：4 个真实 LLM Normalizer 测试通过。
- 前端：`npm run typecheck` 和 `npm run build` 通过。
- 既有浏览器 + FastAPI + PostgreSQL smoke 记录覆盖任务创建、普通字段更新、完成、取消、恢复、截止日期审批批准/拒绝和刷新后恢复；负责人和项目归属审批的浏览器级流程未覆盖。该范围仅按历史记录列出，本轮未重做联调。
- 真实 Groq Normalizer 手工抽样共 30 条，覆盖 10 类意图/能力、每类 3 条。历史记录称首轮 28 条通过，2 条因 429 TPM 限流未完成，单独重试后均通过；在成功取得模型响应的样例中，分类与关键实体检查为 30/30。它只评估 Normalizer，不调用 Tools 执行业务，不是 Task、Project、Knowledge、Email 或整个应用的端到端成功率。

集成测试需要配置数据库和相应外部服务；使用真实 API/浏览器 smoke 时，应使用独立且可明确清理的测试数据。Mock 测试不能代替真实 PostgreSQL、API 或 opt-in LLM 验收。
