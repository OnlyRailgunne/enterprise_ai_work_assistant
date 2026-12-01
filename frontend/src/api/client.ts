import type {
  ApprovalRecoveryResponse,
  ApprovalRequest,
  ApprovalResponse,
  ChatRequest,
  ChatResponse,
} from "./types";

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    throw new Error(`Request to ${path} failed with status ${response.status}`);
  }

  return (await response.json()) as T;
}

export function postChat(payload: ChatRequest): Promise<ChatResponse> {
  return postJson<ChatResponse>("/chat", payload);
}

export function postApproval(payload: ApprovalRequest): Promise<ApprovalResponse> {
  return postJson<ApprovalResponse>("/approval", payload);
}

export async function getCurrentApproval(
  sessionId: string,
): Promise<ApprovalRecoveryResponse> {
  const response = await fetch(
    `/approval?session_id=${encodeURIComponent(sessionId)}`,
  );
  if (response.status === 404) {
    const error = (await response.json()) as { detail?: unknown };
    if (error.detail === "Session was not found.") {
      return { session_id: sessionId, approval: null };
    }
  }
  if (!response.ok) {
    throw new Error(
      `Request to /approval failed with status ${response.status}`,
    );
  }
  return (await response.json()) as ApprovalRecoveryResponse;
}