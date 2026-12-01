"""
Unit tests for _resolve_email_outcome — the Option A structured_first
email-outcome mapper added to app/api/chat.py.

These tests exercise the function directly (no graph, no Postgres) to
verify all 6 behaviour contracts:

  1. email_status="sent"     → ("sent", None), regardless of display text
  2. email_status="cancelled"+reason → ("failed", reason)
  3. email_status missing     → legacy _map_email_outcome fallback (sent)
  4. email_status="queued"    → ("failed", "Unrecognized ...") — NOT misread
  5. approved=False, no email_status → ("rejected", None) [rejected path preserved]
  6. approved=True, email_status="cancelled" → still ("failed", msg) even though approved
"""

from __future__ import annotations

import pytest

from app.api.chat import (
    _map_email_outcome,
    _resolve_email_outcome,
)


# ============================================================================
# 1. Structured "sent" — display text is irrelevant
# ============================================================================

def test_structured_sent_ignores_display_text():
    """email_status="sent" wins even if display text does not contain
    any positive marker.  This is the whole point of Option A."""
    result = {
        "result": "邮件已送达。",  # does NOT match any _POSITIVE_OUTCOME_MARKERS entry
        "email_status": "sent",
    }
    status, reason = _resolve_email_outcome(result, approved=True)
    assert status == "sent", f"expected sent, got {status}"
    assert reason is None, f"reason should be None for sent, got {reason!r}"


def test_structured_sent_with_unexpected_no_negative_markers():
    """email_status="sent" wins even when display text has negative markers
    that would normally override it in the legacy path."""
    result = {
        "result": "[failed] Send failed: connection timeout",
        "email_status": "sent",
    }
    status, _ = _resolve_email_outcome(result, approved=True)
    assert status == "sent"


# ============================================================================
# 2. Structured "cancelled" preserves reason
# ============================================================================

def test_structured_cancelled_preserves_reason():
    result = {
        "result": "[failed] MCP timeout",
        "email_status": "cancelled",
        "email_reason": "MCP timeout after 30s",
    }
    status, reason = _resolve_email_outcome(result, approved=True)
    assert status == "failed"
    assert reason == "MCP timeout after 30s", f"reason not preserved: {reason!r}"


def test_structured_cancelled_without_reason_uses_default():
    result = {
        "result": "[failed] Send failed",
        "email_status": "cancelled",
    }
    status, reason = _resolve_email_outcome(result, approved=True)
    assert status == "failed"
    assert reason == "Send cancelled.", f"expected default msg, got: {reason!r}"


# ============================================================================
# 3. Missing email_status → legacy _map_email_outcome fallback
# ============================================================================

def test_missing_email_status_legacy_fallback_sent():
    """When email_status is absent (legacy checkpoint / pre-Option-A
    resume_graph output), the existing text-marker logic still
    classifies positive display text as 'sent'."""
    result = {
        "result": "邮件发送已完成。",
    }
    status, reason = _resolve_email_outcome(result, approved=True)
    assert status == "sent", f"legacy fallback should still detect sent; got {status}"
    assert reason is None


def test_missing_email_status_legacy_fallback_failed():
    """Missing email_status + negative display text → 'failed' via legacy path."""
    result = {
        "result": "发送失败: network error",
    }
    status, reason = _resolve_email_outcome(result, approved=True)
    assert status == "failed"
    assert reason is not None and "发送失败" in reason


# ============================================================================
# 4. Unknown email_status → safe failure, NOT misread from display text
# ============================================================================

def test_unknown_email_status_not_silently_sent():
    """email_status='queued' is not a known value.  _resolve_email_outcome
    must NOT fall through to text-marker matching (which might find a
    positive marker and wrongly declare 'sent')."""
    result = {
        "result": "邮件发送已完成。",  # positive marker IS present in display text
        "email_status": "queued",     # unknown: must force 'failed'
    }
    status, reason = _resolve_email_outcome(result, approved=True)
    assert status == "failed", (
        f"unknown email_status must not be re-interpreted via text markers; "
        f"got {status}"
    )
    assert reason is not None
    assert "queued" in reason, f"reason should mention the unknown value: {reason!r}"


def test_unknown_email_status_empty_string_falls_to_legacy():
    """email_status='' (empty string) is falsy — the structured value is
    treated as absent, so the legacy fallback (text markers) is used.
    This is the backward-compat escape hatch."""
    result = {
        "result": "邮件发送已完成。",
        "email_status": "",
    }
    status, _ = _resolve_email_outcome(result, approved=True)
    # '邮件发送已完成。' contains "邮件发送已完成" → legacy classifies as sent
    assert status == "sent"


# ============================================================================
# 5. approved=False + no email_status → rejected (short-circuit preserved)
# ============================================================================

def test_rejection_preserved_when_no_structured_status():
    """When the user rejects AND there is no structured status, the
    approved=False short-circuit in _map_email_outcome is preserved."""
    result = {
        "result": "some display text",
    }
    status, reason = _resolve_email_outcome(result, approved=False)
    assert status == "rejected"
    assert reason is None


def test_approval_false_with_structured_sent_still_uses_structured():
    """Edge: user says reject but the structured status says sent (a
    possible internal inconsistency).  _resolve_email_outcome follows
    the structured signal.  This documents the chosen contract:
    structured status takes authority over the approved flag."""
    result = {
        "result": "邮件发送已完成。",
        "email_status": "sent",
    }
    status, _ = _resolve_email_outcome(result, approved=False)
    assert status == "sent"


# ============================================================================
# 6. approved=True + email_status="cancelled" → failed (not rejected)
# ============================================================================

def test_approved_true_cancelled_gives_failed_not_rejected():
    """User approves, email proceeds, but the MCP send hits a 'cancelled'
    gate (e.g. draft already processed).  The outcome is 'failed'
    (operational failure), NOT 'rejected' (user decision)."""
    result = {
        "result": "[failed] Draft already in state 'sent'",
        "email_status": "cancelled",
        "email_reason": "Draft already in state 'sent'; not re-sending.",
    }
    status, reason = _resolve_email_outcome(result, approved=True)
    assert status == "failed"
    assert "not re-sending" in reason


# ============================================================================
# Regression: _map_email_outcome itself is unchanged (legacy behaviour)
# ============================================================================

def test_map_email_outcome_legacy_rejection_shortcircuit():
    """_map_email_outcome still short-circuits to 'rejected' when
    approved=False, regardless of display text."""
    result = {"result": "邮件发送已完成。"}
    status, _ = _map_email_outcome(result, approved=False)
    assert status == "rejected"


def test_map_email_outcome_legacy_positive_marker():
    result = {"result": "邮件发送已完成。"}
    status, _ = _map_email_outcome(result, approved=True)
    assert status == "sent"


def test_map_email_outcome_legacy_conservative_default():
    """Unrecognised text → 'failed' (the documented safe recovery path)."""
    result = {"result": "something completely unrecognised"}
    status, _ = _map_email_outcome(result, approved=True)
    assert status == "failed"


# ============================================================================
# Non-dict input safety
# ============================================================================

def test_non_dict_input_does_not_crash():
    """A string or None (defensive: an unexpected graph return shape)
    must not raise; it falls back to _map_email_outcome."""

    status, _ = _resolve_email_outcome("raw string", approved=True)
    # 'raw string' has no markers → 'failed'
    assert status == "failed"


def test_none_input_does_not_crash():
    status, _ = _resolve_email_outcome(None, approved=True)
    assert status == "failed"
