CREATE TABLE IF NOT EXISTS hitl_approvals (
    approval_id UUID PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    draft_id TEXT,
    status VARCHAR(20) NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending','processing','sent','rejected','failed','expired')),
    payload JSONB NOT NULL,
    execution_token UUID,
    failure_reason TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP NOT NULL DEFAULT (CURRENT_TIMESTAMP + INTERVAL '30 minutes'),
    claimed_at TIMESTAMP,
    completed_at TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_hitl_approvals_session_status
    ON hitl_approvals (session_id, status);
CREATE INDEX IF NOT EXISTS idx_hitl_approvals_pending_expiry
    ON hitl_approvals (expires_at) WHERE status = 'pending';
