"""Security primitives with lazy exports to prevent circular imports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent_team.security.approvals import (
        ApprovalError,
        ApprovalExpiredError,
        ApprovalNotFoundError,
        ApprovalService,
        ApprovalStateError,
        ApprovalValidationError,
    )
    from agent_team.security.sandbox import PathSandbox, SandboxViolationError
    from agent_team.security.secrets import SecretScanner

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "PathSandbox": ("agent_team.security.sandbox", "PathSandbox"),
    "SandboxViolationError": ("agent_team.security.sandbox", "SandboxViolationError"),
    "SecretScanner": ("agent_team.security.secrets", "SecretScanner"),
    "ApprovalService": ("agent_team.security.approvals", "ApprovalService"),
    "ApprovalError": ("agent_team.security.approvals", "ApprovalError"),
    "ApprovalNotFoundError": ("agent_team.security.approvals", "ApprovalNotFoundError"),
    "ApprovalValidationError": ("agent_team.security.approvals", "ApprovalValidationError"),
    "ApprovalStateError": ("agent_team.security.approvals", "ApprovalStateError"),
    "ApprovalExpiredError": ("agent_team.security.approvals", "ApprovalExpiredError"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(_LAZY_EXPORTS.keys()))


__all__ = list(_LAZY_EXPORTS.keys())
