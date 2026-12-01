<script setup lang="ts">
import { onMounted, ref } from "vue";
import { getCurrentApproval, postApproval, postChat } from "./api/client";
import type {
  ApprovalInfo,
  ApprovalResponse,
  ChatRequest,
  ChatResponse,
  TaskOperationResult,
} from "./api/types";

const SESSION_STORAGE_KEY = "eaw.session_id";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  taskOperation?: TaskOperationResult;
}

interface ChangeRow {
  field: string;
  before: unknown;
  after: unknown;
}

interface RetryPayload extends ChatRequest {}

const TASK_ACTION_LABELS: Record<TaskOperationResult["action"], string> = {
  create: "创建任务",
  update: "修改任务",
  complete: "完成任务",
  cancel: "取消任务",
  restore: "恢复任务",
};

const APPROVAL_STATE_LABELS: Record<string, string> = {
  pending: "待审批",
  processing: "处理中",
  approved: "已批准并执行",
  rejected: "已拒绝",
  failed: "执行失败",
  expired: "已过期",
  sent: "已发送",
};

function loadOrCreateSessionId(): string {
  const existing = localStorage.getItem(SESSION_STORAGE_KEY);
  if (existing && existing.length > 0) {
    return existing;
  }
  const sessionId = crypto.randomUUID();
  localStorage.setItem(SESSION_STORAGE_KEY, sessionId);
  return sessionId;
}

const sessionId = ref<string>(loadOrCreateSessionId());
const messages = ref<ChatMessage[]>([]);
const input = ref<string>("");
const isSending = ref<boolean>(false);
const isApprovalSubmitting = ref<boolean>(false);
const errorMessage = ref<string | null>(null);
const currentApproval = ref<ApprovalInfo | null>(null);
const retryPayload = ref<RetryPayload | null>(null);
let activeRequestSequence = 0;

onMounted(() => {
  void restoreCurrentApproval();
});

async function restoreCurrentApproval(): Promise<void> {
  const sessionAtRequest = sessionId.value;
  try {
    const response = await getCurrentApproval(sessionAtRequest);
    if (sessionId.value === sessionAtRequest) {
      currentApproval.value = response.approval;
    }
  } catch (err) {
    if (sessionId.value === sessionAtRequest) {
      const detail = err instanceof Error ? err.message : String(err);
      errorMessage.value = `无法恢复审批状态：${detail}`;
    }
  }
}

function startNewSession(): void {
  activeRequestSequence += 1;
  const nextId = crypto.randomUUID();
  localStorage.setItem(SESSION_STORAGE_KEY, nextId);
  sessionId.value = nextId;
  messages.value = [];
  input.value = "";
  isSending.value = false;
  isApprovalSubmitting.value = false;
  errorMessage.value = null;
  currentApproval.value = null;
  retryPayload.value = null;
}

function appendMessage(
  role: ChatMessage["role"],
  content: string,
  taskOperation?: TaskOperationResult,
): void {
  messages.value.push({
    id: crypto.randomUUID(),
    role,
    content,
    taskOperation,
  });
}

function onEnterSend(): void {
  if (input.value.trim() === "" || isSending.value) {
    return;
  }
  void sendMessage();
}

async function sendMessage(): Promise<void> {
  const text = input.value.trim();
  if (!text || isSending.value) {
    return;
  }

  appendMessage("user", text);
  input.value = "";
  retryPayload.value = null;
  await submitChat({
    session_id: sessionId.value,
    message: text,
    request_id: crypto.randomUUID(),
  });
}

async function retryLastRequest(): Promise<void> {
  const pending = retryPayload.value;
  if (!pending || isSending.value) {
    return;
  }
  await submitChat(pending);
}

async function submitChat(payload: RetryPayload): Promise<void> {
  const sequence = ++activeRequestSequence;
  isSending.value = true;
  errorMessage.value = null;
  try {
    const data: ChatResponse = await postChat(payload);
    if (
      sequence !== activeRequestSequence ||
      sessionId.value !== payload.session_id
    ) {
      return;
    }
    retryPayload.value = null;

    if (data.status === "approval_required") {
      currentApproval.value = data.approval ?? null;
      appendMessage(
        "assistant",
        data.response || "此操作需要审批。",
      );
      return;
    }

    if (data.task_operation) {
      const operation = data.task_operation;
      const message =
        data.response ||
        operation.message ||
        (operation.status === "completed" ? "任务操作已完成。" : "任务操作失败。");
      appendMessage("assistant", message, operation);
      if (operation.status === "failed") {
        errorMessage.value =
          data.failure_reason || operation.error_code || message;
      }
      return;
    }

    if (data.status === "failed") {
      const reason =
        data.failure_reason || data.response || "任务未完成，请稍后重试。";
      appendMessage("assistant", `（失败）${reason}`);
      errorMessage.value = reason;
      return;
    }

    appendMessage("assistant", data.response || "任务已完成。");
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    if (
      sequence === activeRequestSequence &&
      sessionId.value === payload.session_id
    ) {
      errorMessage.value = `请求失败：${detail}`;
      retryPayload.value = payload;
    }
  } finally {
    if (sequence === activeRequestSequence) {
      isSending.value = false;
    }
  }
}

async function decideApproval(approved: boolean): Promise<void> {
  const approval = currentApproval.value;
  if (
    !approval ||
    approval.state !== "pending" ||
    isApprovalSubmitting.value
  ) {
    return;
  }

  const sessionAtSubmit = sessionId.value;
  isApprovalSubmitting.value = true;
  errorMessage.value = null;
  try {
    const response: ApprovalResponse = await postApproval({
      approval_id: approval.approval_id,
      approved,
    });
    if (sessionId.value !== sessionAtSubmit) {
      return;
    }
    if (response.approval) {
      currentApproval.value = response.approval;
    }
    if (response.task_operation) {
      const operation = response.task_operation;
      appendMessage(
        "assistant",
        response.response ||
          operation.message ||
          (operation.status === "completed"
            ? "任务变更已批准并执行。"
            : "任务变更执行失败。"),
        operation,
      );
    } else if (response.response || response.message) {
      appendMessage("assistant", response.response || response.message || "");
    }
    if (response.status === "error") {
      errorMessage.value =
        response.failure_reason ||
        response.message ||
        "审批操作未完成，请检查当前状态后重试。";
    }
  } catch (err) {
    if (sessionId.value === sessionAtSubmit) {
      const detail = err instanceof Error ? err.message : String(err);
      errorMessage.value = `审批请求失败：${detail}`;
    }
  } finally {
    if (sessionId.value === sessionAtSubmit) {
      isApprovalSubmitting.value = false;
    }
  }
}

function actionLabel(action: string | undefined): string {
  if (!action) {
    return "任务变更";
  }
  return TASK_ACTION_LABELS[action as TaskOperationResult["action"]] || action;
}

function statusLabel(status: string | null | undefined): string {
  if (!status) {
    return "状态未知";
  }
  return APPROVAL_STATE_LABELS[status] || status;
}

function displayValue(value: unknown): string {
  if (value === null || value === undefined || value === "") {
    return "（清空）";
  }
  if (typeof value === "object") {
    return JSON.stringify(value);
  }
  return String(value);
}

function changeRows(
  changes: Record<string, unknown> | null | undefined,
): ChangeRow[] {
  if (!changes) {
    return [];
  }
  return Object.entries(changes).map(([field, value]) => {
    if (
      value !== null &&
      typeof value === "object" &&
      "from" in value &&
      "to" in value
    ) {
      return {
        field,
        before: value.from,
        after: value.to,
      };
    }
    return { field, before: undefined, after: value };
  });
}
</script>

<template>
  <main class="page">
    <header class="page-header">
      <h1>Enterprise AI Work Assistant</h1>
      <p>
        通过结构化结果查看任务操作与审批进度。
      </p>
      <div class="header-row">
        <code class="session-id">session_id: {{ sessionId }}</code>
        <button type="button" class="new-session" @click="startNewSession">
          新建会话
        </button>
      </div>
    </header>

    <section class="chat-panel" aria-label="聊天区域">
      <div class="messages" :class="{ 'empty-state': messages.length === 0 }">
        <template v-if="messages.length === 0">
          <p>暂无消息。发送第一条消息后，会在这里展示对话与审批状态。</p>
        </template>
        <template v-else>
          <div
            v-for="msg in messages"
            :key="msg.id"
            class="message"
            :class="[`message-${msg.role}`]"
          >
            <span class="message-role">{{ msg.role }}</span>
            <p class="message-content">{{ msg.content }}</p>
            <section
              v-if="msg.taskOperation"
              class="task-operation-card"
              :class="`task-operation-${msg.taskOperation.status}`"
              aria-label="任务操作结果"
            >
              <div class="card-heading">
                <strong>{{ actionLabel(msg.taskOperation.action) }}</strong>
                <span class="status-badge">
                  {{ msg.taskOperation.status === "completed" ? "已完成" : "失败" }}
                </span>
              </div>
              <p v-if="msg.taskOperation.task" class="task-summary">
                {{ msg.taskOperation.task.title }}
                <span>· {{ msg.taskOperation.task.status }}</span>
              </p>
              <p v-if="msg.taskOperation.task" class="task-id">
                task_id: {{ msg.taskOperation.task.id }}
              </p>
              <p
                v-if="msg.taskOperation.idempotent_replay"
                class="replay-notice"
              >
                已复用相同 request_id 对应的既有操作结果；未重复执行。
              </p>
              <table
                v-if="changeRows(msg.taskOperation.changes).length"
                class="change-table"
              >
                <thead>
                  <tr>
                    <th>字段</th>
                    <th>变更前</th>
                    <th>变更后</th>
                  </tr>
                </thead>
                <tbody>
                  <tr
                    v-for="change in changeRows(msg.taskOperation.changes)"
                    :key="change.field"
                  >
                    <th>{{ change.field }}</th>
                    <td>{{ displayValue(change.before) }}</td>
                    <td>{{ displayValue(change.after) }}</td>
                  </tr>
                </tbody>
              </table>
              <p v-if="msg.taskOperation.error_code" class="operation-error">
                {{ msg.taskOperation.error_code }}
              </p>
              <p v-if="msg.taskOperation.request_id" class="task-id">
                request_id: {{ msg.taskOperation.request_id }}
              </p>
            </section>
          </div>
        </template>
      </div>

      <div class="error-banner" v-if="errorMessage" role="alert">
        {{ errorMessage }}
      </div>

      <div class="approval-slot" aria-label="审批区域">
        <p v-if="currentApproval === null" class="approval-placeholder">
          暂无审批卡片
        </p>
        <div v-else class="approval-card">
          <div class="card-heading">
            <h3 class="approval-card-title">
              {{ currentApproval.type === "task_operation"
                ? `${actionLabel(currentApproval.action)}审批`
                : currentApproval.subject || "邮件审批" }}
            </h3>
            <span class="status-badge" :class="`status-${currentApproval.state || 'unknown'}`">
              {{ statusLabel(currentApproval.state) }}
            </span>
          </div>
          <p v-if="currentApproval.message" class="approval-card-message">
            {{ currentApproval.message }}
          </p>
          <div v-if="currentApproval.type === 'task_operation'" class="task-approval">
            <p v-if="currentApproval.task" class="task-summary">
              {{ currentApproval.task.title }} · 当前状态：{{ currentApproval.task.status }}
            </p>
            <p v-if="currentApproval.task_id" class="task-id">
              task_id: {{ currentApproval.task_id }}
              <span v-if="currentApproval.task_version !== undefined">
                · version: {{ currentApproval.task_version }}
              </span>
            </p>
            <table
              v-if="changeRows(currentApproval.changes).length"
              class="change-table"
            >
              <thead>
                <tr>
                  <th>字段</th>
                  <th>变更前</th>
                  <th>变更后</th>
                </tr>
              </thead>
              <tbody>
                <tr
                  v-for="change in changeRows(currentApproval.changes)"
                  :key="change.field"
                >
                  <th>{{ change.field }}</th>
                  <td>{{ displayValue(change.before) }}</td>
                  <td>{{ displayValue(change.after) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <table class="approval-card-detail">
            <tbody>
              <tr>
                <th>approval_id</th>
                <td>{{ currentApproval.approval_id }}</td>
              </tr>
              <tr v-if="currentApproval.request_id">
                <th>request_id</th>
                <td>{{ currentApproval.request_id }}</td>
              </tr>
              <tr v-if="currentApproval.draft_id">
                <th>draft_id</th>
                <td>{{ currentApproval.draft_id }}</td>
              </tr>
              <tr v-if="currentApproval.type !== 'task_operation'">
                <th>recipients</th>
                <td>
                  <template v-if="currentApproval.recipients?.length">
                    {{ currentApproval.recipients.join(", ") }}
                  </template>
                  <template v-else>（无）</template>
                </td>
              </tr>
              <tr v-if="currentApproval.expires_at">
                <th>expires_at</th>
                <td>{{ currentApproval.expires_at }}</td>
              </tr>
              <tr v-if="currentApproval.reason">
                <th>reason</th>
                <td>{{ currentApproval.reason }}</td>
              </tr>
            </tbody>
          </table>
          <div v-if="currentApproval.state === 'pending'" class="approval-actions">
            <button
              type="button"
              class="reject-button"
              :disabled="isApprovalSubmitting"
              @click="decideApproval(false)"
            >
              {{ isApprovalSubmitting ? "提交中…" : "拒绝" }}
            </button>
            <button
              type="button"
              class="approve-button"
              :disabled="isApprovalSubmitting"
              @click="decideApproval(true)"
            >
              {{ isApprovalSubmitting ? "提交中…" : "批准" }}
            </button>
          </div>
          <p v-else-if="currentApproval.state === 'processing'" class="approval-card-waiting">
            审批正在处理中，暂不可重复提交。
          </p>
          <p v-else class="approval-card-waiting">
            此审批已结束，当前状态：{{ statusLabel(currentApproval.state) }}。
          </p>
        </div>
      </div>
    </section>

    <footer class="composer">
      <form class="composer-form" aria-label="消息输入" @submit.prevent="sendMessage">
        <textarea
          v-model="input"
          class="composer-input"
          rows="3"
          placeholder="输入消息，按 Enter 发送，Shift+Enter 换行"
          @keydown.enter.exact.prevent="onEnterSend"
        ></textarea>
        <div class="composer-actions">
          <button
            v-if="retryPayload"
            type="button"
            class="retry-button"
            :disabled="isSending"
            @click="retryLastRequest"
          >
            使用相同 request_id 重试
          </button>
          <button type="submit" :disabled="isSending || input.trim() === ''">
            {{ isSending ? "发送中…" : "发送" }}
          </button>
        </div>
      </form>
    </footer>
  </main>
</template>

<style scoped>
.page {
  height: 100vh;
  margin: 0;
  display: grid;
  grid-template-rows: auto 1fr auto;
  background: #f6f7fb;
  color: #1f2937;
  font-family: Inter, "PingFang SC", "Microsoft YaHei", sans-serif;
}

.page-header {
  padding: 20px 28px;
  background: #111827;
  color: #fff;
}

.page-header p {
  margin: 8px 0 0;
  color: #d1d5db;
}

.header-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-top: 12px;
}

.session-id {
  font-size: 12px;
  background: #1f2937;
  border: 1px solid #374151;
  border-radius: 8px;
  padding: 4px 10px;
  color: #93c5fd;
}

.new-session {
  border: 1px solid #60a5fa;
  background: transparent;
  color: #93c5fd;
  border-radius: 10px;
  padding: 8px 14px;
  cursor: pointer;
  font-size: 13px;
}

.new-session:hover {
  background: #1e293b;
}

.message {
  padding: 10px 12px;
  border-radius: 10px;
  max-width: 78%;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.message .message-role {
  display: block;
  font-size: 11px;
  color: #6b7280;
  margin-bottom: 4px;
}

.message .message-content {
  margin: 0;
  white-space: pre-wrap;
  word-break: break-word;
}

.messages:not(.empty-state) {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.message-user {
  background: #e0edff;
  align-self: flex-end;
}

.message-assistant {
  background: #f3f4f6;
  align-self: flex-start;
}

.card-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.status-badge {
  flex: none;
  border-radius: 999px;
  padding: 3px 9px;
  background: #e5e7eb;
  color: #374151;
  font-size: 11px;
  font-weight: 600;
}

.status-pending {
  background: #fef3c7;
  color: #92400e;
}

.status-processing {
  background: #dbeafe;
  color: #1d4ed8;
}

.status-approved,
.task-operation-completed .status-badge {
  background: #dcfce7;
  color: #166534;
}

.status-rejected,
.status-expired,
.status-failed,
.task-operation-failed .status-badge {
  background: #fee2e2;
  color: #991b1b;
}

.task-operation-card {
  width: min(100%, 560px);
  box-sizing: border-box;
  padding: 10px 12px;
  border: 1px solid #cbd5e1;
  border-radius: 10px;
  background: #fff;
}

.task-operation-completed {
  border-color: #86efac;
}

.task-operation-failed {
  border-color: #fca5a5;
}

.task-summary {
  margin: 4px 0;
  font-size: 13px;
  font-weight: 600;
}

.task-summary span,
.task-id {
  color: #6b7280;
  font-size: 11px;
  font-weight: 400;
}

.task-id {
  margin: 4px 0;
  overflow-wrap: anywhere;
}

.change-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
}

.change-table th,
.change-table td {
  padding: 6px 8px;
  border-bottom: 1px solid #e5e7eb;
  text-align: left;
  vertical-align: top;
  overflow-wrap: anywhere;
}

.change-table th {
  color: #4b5563;
  font-weight: 600;
}

.operation-error {
  margin: 6px 0 0;
  color: #991b1b;
  font-size: 12px;
}

.replay-notice {
  margin: 6px 0;
  color: #1d4ed8;
  font-size: 12px;
}

.error-banner {
  margin: 0;
  padding: 10px 12px;
  border-radius: 10px;
  border: 1px solid #fca5a5;
  background: #fef2f2;
  color: #991b1b;
  font-size: 13px;
}

.approval-placeholder {
  margin: 0;
  padding: 12px;
  color: #9ca3af;
  font-size: 13px;
}

.approval-card {
  margin-top: 8px;
  padding: 12px 14px;
  border-radius: 12px;
  border: 1px solid #fbbf24;
  background: #fffbeb;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.approval-card-title {
  margin: 0;
  font-size: 14px;
  font-weight: 600;
  color: #92400e;
}

.approval-card-message {
  margin: 0;
  font-size: 13px;
  color: #78350f;
  white-space: pre-wrap;
  word-break: break-word;
}

.approval-card-detail {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
}

.approval-card-detail th,
.approval-card-detail td {
  text-align: left;
  padding: 6px 8px;
  border-bottom: 1px solid #fde68a;
  vertical-align: top;
}

.approval-card-detail th {
  width: 120px;
  font-weight: 600;
  color: #92400e;
}

.approval-card-detail td {
  color: #451a03;
  word-break: break-all;
}

.approval-card-waiting {
  margin: 0;
  font-size: 12px;
  color: #92400e;
}

.approval-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
}

.approval-actions button,
.composer-actions button {
  border: none;
  border-radius: 9px;
  padding: 9px 16px;
  font: inherit;
  cursor: pointer;
}

.approval-actions button:disabled,
.composer-actions button:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

.approve-button {
  background: #15803d;
  color: #fff;
}

.reject-button {
  background: #fff;
  color: #991b1b;
  border: 1px solid #fca5a5 !important;
}

.chat-panel {
  display: flex;
  flex-direction: column;
  min-height: 0;
  padding: 20px 28px;
  gap: 16px;
  overflow-y: auto;
}

.messages {
  flex: 1;
  min-height: 120px;
  overflow: auto;
  border: 1px solid #e5e7eb;
  border-radius: 12px;
  background: #fff;
  padding: 18px;
}

.empty-state {
  color: #6b7280;
}

.approval-slot {
  min-height: 96px;
  border: 1px dashed #cbd5e1;
  border-radius: 12px;
  background: #fbfdff;
}

.composer {
  padding: 16px 28px 24px;
  background: #fff;
  border-top: 1px solid #e5e7eb;
}

.composer-input {
  width: 100%;
  resize: none;
  border: 1px solid #d1d5db;
  border-radius: 10px;
  padding: 12px;
  font: inherit;
}

.composer-actions {
  display: flex;
  gap: 8px;
  justify-content: flex-end;
  margin-top: 10px;
}

.composer-actions button {
  background: #2563eb;
  color: #fff;
}

.composer-actions .retry-button {
  background: #475569;
}
</style>