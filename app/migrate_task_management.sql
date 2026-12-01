-- Apply after tasks, projects, sessions, hitl_approvals, and the existing
-- migrate_tasks_add_project.sql migration are present. Do not run at startup.
DO $$
BEGIN
    IF to_regclass('tasks') IS NULL OR to_regclass('hitl_approvals') IS NULL THEN
        RAISE EXCEPTION
            'Task management migration requires tasks and hitl_approvals tables';
    END IF;
    IF NOT EXISTS (
        SELECT 1
        FROM information_schema.columns
        WHERE table_schema = current_schema()
          AND table_name = 'tasks'
          AND column_name = 'project_id'
    ) THEN
        RAISE EXCEPTION
            'Apply migrate_tasks_add_project.sql before task management migration';
    END IF;
END
$$;

ALTER TABLE tasks
    ADD COLUMN IF NOT EXISTS version INTEGER NOT NULL DEFAULT 1;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'tasks_version_positive'
          AND conrelid = 'tasks'::regclass
    ) THEN
        ALTER TABLE tasks
            ADD CONSTRAINT tasks_version_positive CHECK (version > 0);
    END IF;
END
$$;

ALTER TABLE hitl_approvals
    ADD COLUMN IF NOT EXISTS request_id UUID,
    ADD COLUMN IF NOT EXISTS decision VARCHAR(10),
    ADD COLUMN IF NOT EXISTS requested_by TEXT,
    ADD COLUMN IF NOT EXISTS decided_by TEXT,
    ADD COLUMN IF NOT EXISTS decided_at TIMESTAMP,
    ADD COLUMN IF NOT EXISTS recovery_state VARCHAR(32) NOT NULL DEFAULT 'normal';

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'hitl_approvals_decision_check'
          AND conrelid = 'hitl_approvals'::regclass
    ) THEN
        ALTER TABLE hitl_approvals
            ADD CONSTRAINT hitl_approvals_decision_check
            CHECK (decision IS NULL OR decision IN ('approve', 'reject'));
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'hitl_approvals_recovery_state_check'
          AND conrelid = 'hitl_approvals'::regclass
    ) THEN
        ALTER TABLE hitl_approvals
            ADD CONSTRAINT hitl_approvals_recovery_state_check
            CHECK (recovery_state IN ('normal', 'recovery_required'));
    END IF;
END
$$;

ALTER TABLE hitl_approvals
    DROP CONSTRAINT IF EXISTS hitl_approvals_status_check;

ALTER TABLE hitl_approvals
    ADD CONSTRAINT hitl_approvals_status_check
    CHECK (
        status IN (
            'pending',
            'processing',
            'approved',
            'sent',
            'rejected',
            'failed',
            'expired'
        )
    );

DO $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM hitl_approvals
        WHERE status IN ('pending', 'processing')
        GROUP BY session_id
        HAVING COUNT(*) > 1
    ) THEN
        RAISE EXCEPTION
            'Cannot enforce one active approval per session: duplicate active approvals exist';
    END IF;
END
$$;

CREATE UNIQUE INDEX IF NOT EXISTS
    uq_hitl_approvals_one_active_per_session
    ON hitl_approvals (session_id)
    WHERE status IN ('pending', 'processing');

CREATE UNIQUE INDEX IF NOT EXISTS
    uq_hitl_approvals_request_id
    ON hitl_approvals (request_id)
    WHERE request_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS task_operations (
    operation_id UUID PRIMARY KEY,
    request_id UUID NOT NULL,
    request_hash CHAR(64) NOT NULL,
    task_id UUID NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,
    session_id UUID REFERENCES sessions(id) ON DELETE SET NULL,
    actor_id TEXT NOT NULL,
    approval_id UUID UNIQUE
        REFERENCES hitl_approvals(approval_id) ON DELETE SET NULL,
    operation_type VARCHAR(16) NOT NULL
        CHECK (
            operation_type IN (
                'create',
                'update',
                'complete',
                'cancel',
                'restore'
            )
        ),
    version_before INTEGER,
    version_after INTEGER NOT NULL,
    from_status VARCHAR(20),
    to_status VARCHAR(20) NOT NULL,
    changes JSONB NOT NULL DEFAULT '{}'::jsonb,
    result JSONB NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT task_operations_request_id_key UNIQUE (request_id),
    CONSTRAINT task_operations_version_check
        CHECK (
            version_after > 0
            AND (version_before IS NULL OR version_after > version_before)
        )
);

CREATE INDEX IF NOT EXISTS idx_task_operations_task_created
    ON task_operations (task_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_task_operations_session_created
    ON task_operations (session_id, created_at DESC);
