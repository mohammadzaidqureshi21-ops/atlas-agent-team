"""Regex and entropy secret detection and idempotent redaction without storing raw secrets."""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections import Counter
from typing import Any

from agent_team.schemas import FindingSeverity, SecretDetector, SecretFinding

_PEM_BEGIN_RE = re.compile(r"-----BEGIN ([A-Z0-9 ]{0,40}PRIVATE KEY)-----")
_PEM_BODY_LINE_RE = re.compile(
    r"^(?:[A-Za-z0-9-]+: [^\r\n]{0,120}|[A-Za-z0-9+/=]{4,120})$"
)

_PROVIDER_PATTERNS: tuple[tuple[str, FindingSeverity, re.Pattern[str]], ...] = (
    (
        "aws_access_key",
        "critical",
        re.compile(
            r"(?<![A-Z0-9])"
            r"(?:A3T[A-Z0-9]|AKIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA|ASIA)[A-Z0-9]{16}"
            r"(?![A-Z0-9])"
        ),
    ),
    (
        "gcp_api_key",
        "critical",
        re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}(?![A-Za-z0-9_-])"),
    ),
    (
        "anthropic_key",
        "critical",
        re.compile(
            r"(?<![A-Za-z0-9_-])sk-ant-(?:api\d{2}-)?[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"
        ),
    ),
    (
        "openai_key",
        "critical",
        re.compile(
            r"(?<![A-Za-z0-9_-])sk-(?:proj-|svcacct-|admin-)?(?!ant-)[A-Za-z0-9_-]{20,}"
            r"(?![A-Za-z0-9_-])"
        ),
    ),
    (
        "groq_key",
        "high",
        re.compile(r"(?<![A-Za-z0-9_-])gsk_[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"),
    ),
    (
        "hf_token",
        "high",
        re.compile(r"(?<![A-Za-z0-9_-])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9])"),
    ),
    (
        "github_token",
        "critical",
        re.compile(
            r"(?<![A-Za-z0-9_-])"
            r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,})"
            r"(?![A-Za-z0-9_])"
        ),
    ),
    (
        "slack_token",
        "high",
        re.compile(
            r"(?<![A-Za-z0-9_-])"
            r"(?:xox[baprs]-[A-Za-z0-9-]{10,}|xapp-[A-Za-z0-9-]{10,})"
            r"(?![A-Za-z0-9-])"
        ),
    ),
    (
        "stripe_key",
        "critical",
        re.compile(
            r"(?<![A-Za-z0-9_-])"
            r"(?:sk_live_|sk_test_|rk_live_|rk_test_|whsec_|pk_live_)[A-Za-z0-9]{16,}"
            r"(?![A-Za-z0-9])"
        ),
    ),
)

_JWT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])"
    r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r"(?![A-Za-z0-9_-])"
)

_URL_CRED_RE = re.compile(
    r"\b[a-zA-Z][a-zA-Z0-9+.-]{0,31}://[^\s:@/\"'\\]{1,128}:([^\s@/\"'\\]{1,512})@"
)

_BEARER_RE = re.compile(r"(?i)\bBearer[ \t]+([^\s\"'\\,;]{8,512})")

_AWS_SECRET_KV_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])aws[_-]?secret[_-]?access[_-]?key(?![A-Za-z0-9_-])"
    r"(?:\\?[\"'])?[ \t]*[:=][ \t]*"
    r"(?:\\(?P<esc_q>\")(?P<esc_val>[^\\\"\r\n]{1,512})\\\""
    r"|\"(?P<dq_val>[^\"\\\r\n]{1,512})\""
    r"|'(?P<sq_val>[^'\\\r\n]{1,512})'"
    r"|(?P<uq_val>[^\s\"'\\,;}{)\]]{1,512}))"
)

_GENERIC_KEYS = (
    r"password|passwd|pwd|client[_-]secret|api[_-]?key|access[_-]token|"
    r"auth[_-]token|refresh[_-]token|id[_-]token|private[_-]key|"
    r"encryption[_-]key|signing[_-]key|db[_-]password|secret|token"
)

_GENERIC_KV_RE = re.compile(
    rf"(?i)(?<![A-Za-z0-9_-])(?:{_GENERIC_KEYS})(?![A-Za-z0-9_-])"
    r"(?:\\?[\"'])?[ \t]*[:=][ \t]*"
    r"(?:\\(?P<esc_q>\")(?P<esc_val>[^\\\"\r\n]{1,512})\\\""
    r"|\"(?P<dq_val>[^\"\\\r\n]{1,512})\""
    r"|'(?P<sq_val>[^'\\\r\n]{1,512})'"
    r"|(?P<uq_val>[^\s\"'\\,;&}\])]{1,512}))"
)

_ENTROPY_TOKEN_RE = re.compile(r"[A-Za-z0-9+/=_-]+")
_REDACTED_MARKER_RE = re.compile(r"^\[REDACTED:[a-z0-9_]+\]$")
_ENV_VAR_REF_RE = re.compile(r"^\$[A-Za-z_][A-Za-z0-9_]*$")
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_SRI_PREFIX_RE = re.compile(r"sha(?:256|384|512)-$")
_PATH_PREFIX_RE = re.compile(
    r"^(?:usr|var|etc|tmp|opt|home|src|lib|bin|app|api|web|tests|docs|root|mnt|proc|sys)/"
)

_SKIP_EXACT_LOWER: frozenset[str] = frozenset({"none", "null", "true", "false", "redacted"})

_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "secret",
        "client_secret",
        "api_key",
        "apikey",
        "access_token",
        "auth_token",
        "refresh_token",
        "bearer_token",
        "id_token",
        "private_key",
        "signing_key",
        "encryption_key",
        "aws_secret_access_key",
        "authorization",
        "proxy_authorization",
        "cookie",
        "set_cookie",
        "x_api_key",
        "credential",
        "credentials",
        "token",
    }
)

_METADATA_KEY_SUFFIXES: tuple[str, ...] = (
    "_tokens",
    "_count",
    "_budget",
    "_limit",
    "_used",
    "_configured",
    "_source",
    "_hint",
    "_len",
    "_length",
    "_sha256",
    "_env",
    "_var",
    "_status",
    "_required",
    "_enabled",
    "_present",
    "_masked",
    "_redacted",
    "_mode",
    "_type",
)

_DSN_KEYS: frozenset[str] = frozenset(
    {
        "dsn",
        "database_url",
        "connection_string",
        "db_url",
        "conn_str",
    }
)


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return -sum((cnt / length) * math.log2(cnt / length) for cnt in counts.values())


def _should_skip_value(raw_value: str) -> bool:
    stripped = raw_value.strip()
    if not stripped:
        return True
    if _REDACTED_MARKER_RE.match(stripped):
        return True
    if stripped.startswith("<") and stripped.endswith(">"):
        return True
    if stripped.startswith("${") and stripped.endswith("}"):
        return True
    if _ENV_VAR_REF_RE.match(stripped):
        return True
    if set(stripped) == {"*"}:
        return True
    lower = stripped.lower()
    if lower in _SKIP_EXACT_LOWER:
        return True
    return lower.startswith(("os.environ", "os.getenv", "process.env."))


def _extract_kv_value(match: re.Match[str]) -> tuple[int, int, str] | None:
    for group_name in ("esc_val", "dq_val", "sq_val", "uq_val"):
        val = match.group(group_name)
        if val is not None:
            return match.start(group_name), match.end(group_name), val
    return None


def _is_normal_path(token: str, text: str, end: int) -> bool:
    if "/" not in token:
        return False
    if token.startswith("/") and text[end : end + 1] == ".":
        return True
    if _PATH_PREFIX_RE.match(token):
        return True
    if token.count("/") >= 2 and "+" not in token and "=" not in token:
        segments = token.split("/")
        if all(seg == "" or seg.isalpha() or seg.isdigit() for seg in segments):
            return True
    return False


def _line_starts(text: str) -> list[int]:
    starts = [0]
    idx = text.find("\n")
    while idx != -1:
        starts.append(idx + 1)
        idx = text.find("\n", idx + 1)
    return starts


def _is_dsn_key(key: str) -> bool:
    return key.strip().lower().replace("-", "_") in _DSN_KEYS


def _is_sensitive_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    if normalized.endswith(_METADATA_KEY_SUFFIXES):
        return False
    return normalized in _SENSITIVE_KEYS


def _decode_input(value: str | bytes | bytearray | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return bytes(value).decode("utf-8", errors="replace")


type _Candidate = tuple[int, int, int, str, FindingSeverity, SecretDetector, float | None]


class SecretScanner:
    """Scans and redacts secrets from text and nested Python objects."""

    def __init__(
        self,
        *,
        entropy_threshold: float = 4.5,
        enable_entropy: bool = True,
        max_depth: int = 32,
    ) -> None:
        self._entropy_threshold = entropy_threshold
        self._enable_entropy = enable_entropy
        self._max_depth = max_depth

    def _scan_pem(self, text: str, candidates: list[_Candidate]) -> None:
        pos = 0
        limit = len(text)
        while pos < limit:
            match = _PEM_BEGIN_RE.search(text, pos)
            if match is None:
                break
            start = match.start()
            label = match.group(1)
            end_marker = f"-----END {label}-----"
            end_idx = text.find(end_marker, match.end())
            if end_idx != -1:
                span_end = end_idx + len(end_marker)
                candidates.append((start, span_end, 100, "pem_private_key", "critical", "regex", None))
                pos = span_end
                continue

            # Handle truncated PEM blocks (real newlines or escaped \n sequences).
            cursor = match.end()
            scan_cap = min(limit, cursor + 16384)
            body_end = cursor
            body_chars = 0
            while cursor < scan_cap:
                if text.startswith("\\r\\n", cursor):
                    cursor += 4
                    continue
                if text.startswith("\\n", cursor):
                    cursor += 2
                    continue
                if text[cursor] in ("\r", "\n"):
                    cursor += 1
                    continue

                line_end = scan_cap
                for sep in ("\\r\\n", "\\n", "\r", "\n"):
                    sep_idx = text.find(sep, cursor, scan_cap)
                    if sep_idx != -1 and sep_idx < line_end:
                        line_end = sep_idx
                line = text[cursor:line_end].strip()
                if not line:
                    break
                if _PEM_BODY_LINE_RE.match(line):
                    body_end = line_end
                    body_chars += len(line)
                    cursor = line_end
                    continue
                break

            if body_chars >= 16:
                candidates.append((start, body_end, 100, "pem_private_key", "critical", "regex", None))
                pos = body_end
            else:
                pos = match.end()

    def _scan_entropy(self, text: str, candidates: list[_Candidate]) -> None:
        for match in _ENTROPY_TOKEN_RE.finditer(text):
            token = match.group(0)
            tok_len = len(token)
            if tok_len < 24 or tok_len > 256:
                continue
            start = match.start()
            end = match.end()
            # Skip tokens immediately inside an existing [REDACTED:...] marker.
            if text[max(0, start - 10) : start].endswith("[REDACTED:") and text[end : end + 1] == "]":
                continue
            if _HEX_RE.match(token) or _UUID_RE.match(token):
                continue
            if token.startswith(("sha256-", "sha384-", "sha512-")):
                continue
            if _SRI_PREFIX_RE.search(text[max(0, start - 7) : start]):
                continue
            if _is_normal_path(token, text, end):
                continue

            has_lower = any("a" <= ch <= "z" for ch in token)
            has_upper = any("A" <= ch <= "Z" for ch in token)
            has_digit = any("0" <= ch <= "9" for ch in token)
            has_b64_special = any(ch in "+/=" for ch in token)
            has_special = has_b64_special or any(ch in "_-" for ch in token)
            if not has_digit or not (has_lower or has_upper):
                continue

            classes = int(has_lower) + int(has_upper) + int(has_digit) + int(has_special)
            if classes < 3:
                continue
            min_len = 24 if (has_b64_special or classes == 4) else 28
            if tok_len < min_len:
                continue

            entropy = _shannon_entropy(token)
            if entropy >= self._entropy_threshold:
                candidates.append(
                    (start, end, 30, "high_entropy", "medium", "entropy", round(entropy, 4))
                )

    def _collect_merged(self, text: str) -> list[_Candidate]:
        if not text:
            return []
        candidates: list[_Candidate] = []

        self._scan_pem(text, candidates)

        for kind, severity, pattern in _PROVIDER_PATTERNS:
            for match in pattern.finditer(text):
                candidates.append((match.start(), match.end(), 90, kind, severity, "regex", None))

        for match in _JWT_RE.finditer(text):
            candidates.append((match.start(), match.end(), 85, "jwt", "high", "regex", None))

        for match in _URL_CRED_RE.finditer(text):
            val = match.group(1)
            if _should_skip_value(val):
                continue
            candidates.append(
                (match.start(1), match.end(1), 80, "url_credential", "high", "regex", None)
            )

        for match in _BEARER_RE.finditer(text):
            val = match.group(1)
            if _should_skip_value(val):
                continue
            if text.startswith("[REDACTED:", match.start(1)):
                continue
            candidates.append(
                (match.start(1), match.end(1), 75, "bearer_token", "high", "regex", None)
            )

        for match in _AWS_SECRET_KV_RE.finditer(text):
            extracted = _extract_kv_value(match)
            if extracted is None:
                continue
            val_start, val_end, val = extracted
            if text.startswith("[REDACTED:", val_start):
                continue
            check_val = val + "}" if val.startswith("${") and text[val_end : val_end + 1] == "}" else val
            if len(val.strip()) < 16 or _should_skip_value(check_val):
                continue
            candidates.append(
                (val_start, val_end, 70, "aws_secret_access_key", "critical", "regex", None)
            )

        for match in _GENERIC_KV_RE.finditer(text):
            extracted = _extract_kv_value(match)
            if extracted is None:
                continue
            val_start, val_end, val = extracted
            if text.startswith("[REDACTED:", val_start):
                continue
            check_val = val + "}" if val.startswith("${") and text[val_end : val_end + 1] == "}" else val
            if len(val.strip()) < 4 or _should_skip_value(check_val):
                continue
            candidates.append(
                (val_start, val_end, 60, "generic_secret", "high", "regex", None)
            )

        if self._enable_entropy:
            self._scan_entropy(text, candidates)

        if not candidates:
            return []

        candidates.sort(key=lambda item: (-item[2], -(item[1] - item[0]), item[0]))
        accepted: list[_Candidate] = []
        starts: list[int] = []
        ends: list[int] = []
        for cand in candidates:
            c_start, c_end = cand[0], cand[1]
            idx = bisect_right(starts, c_start)
            if idx > 0 and ends[idx - 1] > c_start:
                continue
            if idx < len(starts) and starts[idx] < c_end:
                continue
            starts.insert(idx, c_start)
            ends.insert(idx, c_end)
            accepted.append(cand)
        accepted.sort(key=lambda item: item[0])
        return accepted

    def _to_findings(self, text: str, spans: list[_Candidate]) -> list[SecretFinding]:
        if not spans:
            return []
        starts = _line_starts(text)
        findings: list[SecretFinding] = []
        for start, end, _prio, kind, severity, detector, entropy in spans:
            line = bisect_right(starts, start)
            findings.append(
                SecretFinding(
                    kind=kind,
                    severity=severity,
                    start=start,
                    end=end,
                    length=end - start,
                    line=line,
                    detector=detector,
                    marker=f"[REDACTED:{kind}]",
                    entropy=entropy,
                )
            )
        return findings

    def scan(self, text: str | bytes | bytearray | None) -> list[SecretFinding]:
        """Return metadata findings for secrets in ``text`` without storing raw values."""
        decoded = _decode_input(text)
        spans = self._collect_merged(decoded)
        return self._to_findings(decoded, spans)

    def redact(self, text: str | bytes | bytearray | None) -> tuple[str, list[SecretFinding]]:
        """Replace detected secrets in ``text`` with ``[REDACTED:<kind>]`` markers."""
        decoded = _decode_input(text)
        spans = self._collect_merged(decoded)
        if not spans:
            return decoded, []

        chunks: list[str] = []
        cursor = 0
        for start, end, _prio, kind, _severity, _detector, _entropy in spans:
            chunks.append(decoded[cursor:start])
            chunks.append(f"[REDACTED:{kind}]")
            cursor = end
        chunks.append(decoded[cursor:])
        return "".join(chunks), self._to_findings(decoded, spans)

    def _redact_obj_inner(self, obj: Any, depth: int, active_ids: set[int]) -> tuple[Any, int]:
        if depth > self._max_depth:
            return "[MAX_DEPTH_EXCEEDED]", 0

        if obj is None or isinstance(obj, (bool, int, float)):
            return obj, 0

        if isinstance(obj, str):
            redacted, findings = self.redact(obj)
            return redacted, len(findings)

        if isinstance(obj, (bytes, bytearray)):
            decoded = obj.decode("utf-8", errors="replace")
            redacted_str, findings = self.redact(decoded)
            if not findings:
                return (bytes(obj) if isinstance(obj, bytes) else bytearray(obj)), 0
            encoded = redacted_str.encode("utf-8")
            return (encoded if isinstance(obj, bytes) else bytearray(encoded)), len(findings)

        if isinstance(obj, dict):
            obj_id = id(obj)
            if obj_id in active_ids:
                return "[CIRCULAR_REF]", 0
            active_ids.add(obj_id)
            try:
                out_dict: dict[Any, Any] = {}
                total = 0
                for key, value in obj.items():
                    new_key, key_count = self._redact_obj_inner(key, depth + 1, active_ids)
                    total += key_count

                    if isinstance(key, str) and _is_dsn_key(key):
                        new_val, val_count = self._redact_obj_inner(value, depth + 1, active_ids)
                        total += val_count
                    elif isinstance(key, str) and _is_sensitive_key(key):
                        if isinstance(value, str) and value.strip():
                            if _should_skip_value(value):
                                new_val = value
                            else:
                                new_val = "[REDACTED:sensitive_key]"
                                total += 1
                        elif isinstance(value, (bytes, bytearray)) and value:
                            decoded_val = value.decode("utf-8", errors="replace")
                            if _should_skip_value(decoded_val):
                                new_val = (
                                    bytes(value) if isinstance(value, bytes) else bytearray(value)
                                )
                            else:
                                marker_bytes = b"[REDACTED:sensitive_key]"
                                new_val = (
                                    marker_bytes
                                    if isinstance(value, bytes)
                                    else bytearray(marker_bytes)
                                )
                                total += 1
                        else:
                            new_val, val_count = self._redact_obj_inner(
                                value, depth + 1, active_ids
                            )
                            total += val_count
                    else:
                        new_val, val_count = self._redact_obj_inner(value, depth + 1, active_ids)
                        total += val_count
                    out_dict[new_key] = new_val
                return out_dict, total
            finally:
                active_ids.remove(obj_id)

        if isinstance(obj, (list, tuple, set, frozenset)):
            obj_id = id(obj)
            if obj_id in active_ids:
                return "[CIRCULAR_REF]", 0
            active_ids.add(obj_id)
            try:
                items: list[Any] = []
                total = 0
                for item in obj:
                    new_item, item_count = self._redact_obj_inner(item, depth + 1, active_ids)
                    items.append(new_item)
                    total += item_count
                if isinstance(obj, list):
                    return items, total
                if isinstance(obj, tuple):
                    return tuple(items), total
                if isinstance(obj, set):
                    return set(items), total
                return frozenset(items), total
            finally:
                active_ids.remove(obj_id)

        return obj, 0

    def redact_obj(self, obj: Any) -> tuple[Any, int]:
        """Recursively redact a copy of ``obj`` without mutating the input."""
        return self._redact_obj_inner(obj, 0, set())


__all__ = ["SecretScanner"]
