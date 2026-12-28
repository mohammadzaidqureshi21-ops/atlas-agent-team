"""Workspace path jail with explicit symlink walking and protected-path guards.

Known POSIX limitations (to be considered alongside M3 file/subprocess tools):
- Path checks are subject to TOCTOU races between ``resolve()`` and a subsequent
  ``open()`` unless callers reopen with ``O_NOFOLLOW`` / directory file descriptors.
- Hardlinks pointing inside the workspace to an inode outside the workspace share
  no symlink chain and cannot be detected solely from path names.
"""

from __future__ import annotations

import fnmatch
import os
import re
from collections import deque
from pathlib import Path

MAX_SYMLINK_DEPTH = 32

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")

_PROTECTED_SINGLE_SEGMENTS: frozenset[str] = frozenset({".git", ".ssh", ".aws"})
_PROTECTED_SEGMENT_PAIRS: tuple[tuple[str, str], ...] = ((".agents", "teamwork"),)
_PROTECTED_NAME_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "id_dsa*",
    ".netrc",
    ".npmrc",
    ".pypirc",
)


class SandboxViolationError(PermissionError):
    """Raised when a path escapes the workspace jail or violates protected-path policy."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str,
        raw_path: str,
        write: bool,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.raw_path = raw_path
        self.write = write


def _normalize_extra_pattern(pattern: str) -> str:
    return pattern.replace("\\", "/").strip().strip("/").lower()


def _has_glob(pattern: str) -> bool:
    return any(ch in pattern for ch in ("*", "?", "["))


class PathSandbox:
    """Confines filesystem paths to a canonical workspace root and guards sensitive paths."""

    def __init__(
        self,
        workspace_root: str | Path,
        extra_protected: tuple[str, ...] = (),
        *,
        deny_protected_reads: bool = False,
    ) -> None:
        raw_root = os.fspath(workspace_root)
        if not isinstance(raw_root, str):
            raise TypeError("workspace_root must be a str or os.PathLike[str].")
        if "\x00" in raw_root:
            raise ValueError("workspace_root must not contain null bytes.")
        self._lexical_root = Path(os.path.normpath(os.path.abspath(raw_root)))
        self._workspace_root = Path(raw_root).resolve(strict=False)
        self._extra_protected = tuple(
            normalized for p in extra_protected if (normalized := _normalize_extra_pattern(p))
        )
        self._deny_protected_reads = deny_protected_reads
        self._protected_patterns = (
            ".git",
            ".agents/teamwork",
            ".ssh",
            ".aws",
            *_PROTECTED_NAME_GLOBS,
            *self._extra_protected,
        )

    @property
    def workspace_root(self) -> Path:
        """Return the canonical resolved workspace root directory."""
        return self._workspace_root

    @property
    def protected_patterns(self) -> tuple[str, ...]:
        """Return the configured protected path patterns."""
        return self._protected_patterns

    def is_protected(self, rel_path: Path) -> bool:
        """Return True if a workspace-relative path matches any protected rule."""
        parts_lower = tuple(part.lower() for part in rel_path.parts if part not in ("", ".", ".."))
        if not parts_lower:
            return False

        for part in parts_lower:
            if part in _PROTECTED_SINGLE_SEGMENTS:
                return True
            for glob_pattern in _PROTECTED_NAME_GLOBS:
                if fnmatch.fnmatchcase(part, glob_pattern):
                    return True

        for first, second in _PROTECTED_SEGMENT_PAIRS:
            for idx in range(len(parts_lower) - 1):
                if parts_lower[idx] == first and parts_lower[idx + 1] == second:
                    return True

        posix_lower = "/".join(parts_lower)
        for pattern in self._extra_protected:
            if "/" in pattern:
                if (
                    posix_lower == pattern
                    or posix_lower.startswith(pattern + "/")
                    or fnmatch.fnmatchcase(posix_lower, pattern)
                    or fnmatch.fnmatchcase(posix_lower, pattern + "/*")
                ):
                    return True
            elif _has_glob(pattern):
                if any(fnmatch.fnmatchcase(part, pattern) for part in parts_lower):
                    return True
            elif pattern in parts_lower:
                return True

        return False

    def _reject(self, raw_path: str, reason_code: str, message: str, write: bool) -> SandboxViolationError:
        return SandboxViolationError(
            message,
            reason_code=reason_code,
            raw_path=raw_path,
            write=write,
        )

    def _walk_resolve(self, start_path: Path, raw_str: str, write: bool) -> tuple[Path, bool]:
        anchor = Path(start_path.anchor or "/")
        current = anchor
        pending: deque[str] = deque(start_path.parts[1:])
        hops = 0
        saw_symlink = False
        seen_states: set[tuple[Path, tuple[str, ...]]] = set()

        while pending:
            part = pending.popleft()
            if part in ("", "."):
                continue
            if part == "..":
                if current != anchor:
                    current = current.parent
                continue

            next_path = current / part
            try:
                is_link = next_path.is_symlink()
            except OSError as exc:
                raise self._reject(
                    raw_str,
                    "os_error",
                    f"Unable to inspect path component {part!r}: {exc}",
                    write,
                ) from exc

            if not is_link:
                current = next_path
                continue

            saw_symlink = True
            state = (next_path, tuple(pending))
            if state in seen_states:
                raise self._reject(
                    raw_str,
                    "symlink_loop",
                    f"Symlink loop detected while resolving {raw_str!r}.",
                    write,
                )
            seen_states.add(state)

            hops += 1
            if hops > MAX_SYMLINK_DEPTH:
                raise self._reject(
                    raw_str,
                    "symlink_depth",
                    f"Symlink chain exceeded maximum depth of {MAX_SYMLINK_DEPTH} for {raw_str!r}.",
                    write,
                )

            try:
                target = os.readlink(next_path)
            except OSError as exc:
                raise self._reject(
                    raw_str,
                    "os_error",
                    f"Unable to read symlink {next_path}: {exc}",
                    write,
                ) from exc

            if "\x00" in target:
                raise self._reject(
                    raw_str,
                    "null_byte",
                    "Symlink target contains a null byte.",
                    write,
                )
            if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in target):
                raise self._reject(
                    raw_str,
                    "control_char",
                    "Symlink target contains control characters.",
                    write,
                )

            target_path = Path(target)
            if target_path.is_absolute():
                current = Path(target_path.anchor or "/")
                target_parts = target_path.parts[1:]
            else:
                target_parts = target_path.parts

            for item in reversed(target_parts):
                pending.appendleft(item)

        return current, saw_symlink

    def _lexical_relative_if_inside(self, raw_str: str) -> Path | None:
        if os.path.isabs(raw_str):
            norm_candidate = Path(os.path.normpath(raw_str))
            for root in (self._workspace_root, self._lexical_root):
                if norm_candidate.is_relative_to(root):
                    return norm_candidate.relative_to(root)
            return None
        norm_rel = Path(os.path.normpath(raw_str))
        if norm_rel.parts and norm_rel.parts[0] == "..":
            return None
        return norm_rel

    def resolve(self, path: str | Path, write: bool = False) -> Path:
        """Resolve ``path`` inside ``workspace_root`` or raise ``SandboxViolationError``."""
        if not isinstance(path, (str, os.PathLike)):
            raise self._reject(
                repr(path),
                "invalid_type",
                "Path must be a str or os.PathLike[str].",
                write,
            )

        raw_value = os.fspath(path)
        if not isinstance(raw_value, str):
            raise self._reject(
                repr(raw_value),
                "invalid_type",
                "Path must resolve to a str, not bytes.",
                write,
            )

        if "\x00" in raw_value:
            raise self._reject(raw_value, "null_byte", "Path must not contain null bytes.", write)
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_value):
            raise self._reject(
                raw_value,
                "control_char",
                "Path must not contain ASCII control characters.",
                write,
            )
        if "\\" in raw_value:
            raise self._reject(
                raw_value,
                "backslash_not_allowed",
                "Backslashes are not allowed in sandboxed paths.",
                write,
            )
        if _WINDOWS_DRIVE_RE.match(raw_value):
            raise self._reject(
                raw_value,
                "windows_drive_path",
                "Windows drive-prefixed paths are not allowed.",
                write,
            )

        if raw_value in ("", "."):
            if write:
                raise self._reject(
                    raw_value,
                    "root_write",
                    "Writes targeting the workspace root directory are forbidden.",
                    write,
                )
            return self._workspace_root

        if os.path.isabs(raw_value):
            candidate = Path(raw_value)
        else:
            candidate = self._workspace_root / raw_value

        walked, saw_symlink = self._walk_resolve(candidate, raw_value, write)

        try:
            resolved = walked.resolve(strict=False)
        except (RuntimeError, OSError, ValueError) as exc:
            reason = "symlink_loop" if "loop" in str(exc).lower() else "os_error"
            raise self._reject(
                raw_value,
                reason,
                f"Failed to resolve path {raw_value!r}: {exc}",
                write,
            ) from exc

        if not resolved.is_relative_to(self._workspace_root):
            reason = "symlink_escape" if saw_symlink else "outside_workspace"
            raise self._reject(
                raw_value,
                reason,
                f"Path {raw_value!r} resolves outside workspace root.",
                write,
            )

        rel = resolved.relative_to(self._workspace_root)
        if write and rel == Path("."):
            raise self._reject(
                raw_value,
                "root_write",
                "Writes targeting the workspace root directory are forbidden.",
                write,
            )

        if write or self._deny_protected_reads:
            if self.is_protected(rel):
                raise self._reject(
                    raw_value,
                    "protected_path",
                    f"Access to protected path {rel.as_posix()!r} is forbidden.",
                    write,
                )
            lexical_rel = self._lexical_relative_if_inside(raw_value)
            if lexical_rel is not None and self.is_protected(lexical_rel):
                raise self._reject(
                    raw_value,
                    "protected_path",
                    f"Access via protected path alias {lexical_rel.as_posix()!r} is forbidden.",
                    write,
                )

        return resolved


__all__ = [
    "MAX_SYMLINK_DEPTH",
    "PathSandbox",
    "SandboxViolationError",
]
