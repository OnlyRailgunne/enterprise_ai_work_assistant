export type ChatStatus = "completed" | "approval_required" | "failed";

export type ApprovalOperationStatus = "completed" | "processing" | "error";

export type ApprovalDbStatus =
  | "pending"
  | "processing"
  | "approved"
  | "sent"
  | "rejected"
  | "failed"
  | "expired";

export type EmailOutcomeStatus =
  | "sent"
  | "failed"
  | "rejected"
  | "cancelled"
  | "unknown";

export type EmailOutcomeSource = "structured" | "legacy";

export interface ChatRequest {
  session_id: string;
  message: string;
  request_id: string;
}

export interface ApprovalRequest {
  session_id?: string;
  approval_id: string;
  approved: boolean;
}

export interface ApprovalInfo {
  approval_id: string;
  type: string;
  state: ApprovalDbStatus | null;
  draft_id: string | null;
  subject: string | null;
  recipients: unknown[] | null;
  expires_at: string | null;
  message: string | null;
  reason: string | null;
  request_id?: string;
  action?: string;
  task_id?: string;
  task_version?: number;
  task?: TaskInfo | null;
  changes?: Record<string, unknown> | null;
}

export interface TaskInfo {
  id: string;
  title: string;
  description: string | null;
  status: string;
  priority: string;
  employee_id: string | null;
  project_id: string | null;
  due_date: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface TaskOperationResult {
  type: "task_operation";
  status: "completed" | "failed";
  action: "create" | "update" | "complete" | "cancel" | "restore";
  request_id?: string | null;
  operation_id?: string | null;
  task?: TaskInfo | null;
  version?: number | null;
  changes?: Record<string, unknown>;
  idempotent_replay?: boolean;
  error_code?: string | null;
  message?: string | null;
}

export interface EmailOutcome {
  status: EmailOutcomeStatus;
  reason: string | null;
  source: EmailOutcomeSource;
}

export interface ChatResponse {
  session_id: string;
  status: ChatStatus;
  approval?: ApprovalInfo | null;
  email_outcome?: EmailOutcome | null;
  task_operation?: TaskOperationResult | null;
  response?: string | null;
  failure_reason?: string | null;
}

export interface ApprovalResponse {
  session_id: string;
  status: ApprovalOperationStatus;
  approved?: boolean | null;
  approval?: ApprovalInfo | null;
  email_outcome?: EmailOutcome | null;
  task_operation?: TaskOperationResult | null;
  response?: string | null;
  message?: string | null;
  failure_reason?: string | null;
}

export interface ApprovalRecoveryResponse {
  session_id: string;
  approval: ApprovalInfo | null;
}