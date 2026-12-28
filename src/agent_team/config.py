"""Application configuration loaded strictly from environment and explicit args."""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit, urlunsplit

CONFIG_ENV_VARS: tuple[str, ...] = (
    "AGENT_TEAM_NAME",
    "AGENT_TEAM_WORKSPACE",
    "AGENT_TEAM_DATA_DIR",
    "PORT",
    "K_SERVICE",
    "AGENT_TEAM_HOST",
    "AGENT_TEAM_API_TOKEN",
    "AGENT_TEAM_ENGINE",
    "AGENT_TEAM_PROVIDER",
    "AGENT_TEAM_AUTONOMY",
    "AGENT_TEAM_STRICT_PROVIDER",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_COMPAT_API_KEY",
    "OPENAI_COMPAT_BASE_URL",
    "OLLAMA_HOST",
)

_SENSITIVE_ENV_VARS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_COMPAT_API_KEY",
    "OPENAI_COMPAT_BASE_URL",
    "OLLAMA_HOST",
)

_ENDPOINT_ENV_VARS: frozenset[str] = frozenset(
    {
        "OPENAI_COMPAT_BASE_URL",
        "OLLAMA_HOST",
    }
)

_VALID_ENGINES: frozenset[str] = frozenset({"auto", "local-deterministic", "live-llm"})
_VALID_PROVIDERS: frozenset[str] = frozenset(
    {"auto", "none", "gemini", "openai", "anthropic", "openai-compatible"}
)
_VALID_AUTONOMY: frozenset[str] = frozenset({"read-only", "standard", "trusted-workspace"})
_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSY_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})


def _reject_null_bytes(value: str, label: str) -> str:
    if "\x00" in value:
        raise ValueError(f"{label} must not contain null bytes.")
    return value


def _parse_port(raw_port: str | None) -> int:
    if raw_port is None:
        return 8080
    stripped = raw_port.strip()
    if not stripped:
        return 8080
    if "\x00" in stripped:
        raise ValueError("PORT must not contain null bytes.")
    try:
        port = int(stripped, 10)
    except ValueError as exc:
        raise ValueError(f"PORT must be an integer between 1 and 65535, got {stripped!r}.") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"PORT must be between 1 and 65535, got {port}.")
    return port


def _parse_bool(raw_value: str | None, *, default: bool, label: str) -> bool:
    if raw_value is None:
        return default
    stripped = raw_value.strip().lower()
    if not stripped:
        return default
    if stripped in _TRUTHY_VALUES:
        return True
    if stripped in _FALSY_VALUES:
        return False
    raise ValueError(f"{label} must be a boolean value (true/false/1/0), got {raw_value!r}.")


def _resolve_path(raw: str | Path, label: str) -> Path:
    text = os.fspath(raw)
    _reject_null_bytes(text, label)
    return Path(text).expanduser().resolve(strict=False)


def _default_data_dir(workspace_dir: Path) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "pyproject.toml").is_file():
        return (repo_root / ".atlas").resolve(strict=False)
    return (workspace_dir / ".atlas").resolve(strict=False)


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` resolves strictly to a loopback hostname or IP address."""
    cleaned = host.strip()
    if not cleaned:
        return False
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _mask_secret(value: str) -> str:
    if len(value) < 16:
        return "***"
    return f"****{value[-4:]}"


def _mask_endpoint(value: str) -> str:
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        return "***"
    try:
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.hostname:
            return "***"
        port = parts.port
    except ValueError:
        return "***"

    hostname = parts.hostname
    if ":" in hostname and not hostname.startswith("["):
        netloc = f"[{hostname}]"
    else:
        netloc = hostname
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _status_entry(configured: bool, source: str | None, hint: str | None) -> dict[str, Any]:
    return {"configured": configured, "source": source, "hint": hint}


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Immutable runtime configuration without exposing raw secrets in repr or public dicts."""

    app_name: str
    workspace_dir: Path
    data_dir: Path
    host: str
    port: int
    is_cloud_run: bool
    default_engine: str
    default_provider: str
    default_autonomy: str
    strict_provider: bool
    _api_token: str | None = field(default=None, repr=False)
    _env_secrets: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({}),
        repr=False,
    )

    @classmethod
    def from_env(
        cls,
        workspace_dir: str | Path | None = None,
        data_dir: str | Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> AppConfig:
        """Build an ``AppConfig`` from explicit arguments and an environment mapping."""
        source_env = os.environ if env is None else env

        app_name_raw = source_env.get("AGENT_TEAM_NAME", "").strip()
        app_name = app_name_raw or "Atlas Agent Team"

        env_workspace = source_env.get("AGENT_TEAM_WORKSPACE")
        if workspace_dir is not None:
            resolved_workspace = _resolve_path(workspace_dir, "workspace_dir")
        elif env_workspace and env_workspace.strip():
            resolved_workspace = _resolve_path(env_workspace.strip(), "AGENT_TEAM_WORKSPACE")
        else:
            resolved_workspace = Path.cwd().resolve(strict=False)

        env_data_dir = source_env.get("AGENT_TEAM_DATA_DIR")
        if data_dir is not None:
            resolved_data_dir = _resolve_path(data_dir, "data_dir")
        elif env_data_dir and env_data_dir.strip():
            resolved_data_dir = _resolve_path(env_data_dir.strip(), "AGENT_TEAM_DATA_DIR")
        else:
            resolved_data_dir = _default_data_dir(resolved_workspace)

        port = _parse_port(source_env.get("PORT"))
        is_cloud_run = bool(source_env.get("K_SERVICE", "").strip())

        host_raw = source_env.get("AGENT_TEAM_HOST", "").strip()
        if host_raw:
            _reject_null_bytes(host_raw, "AGENT_TEAM_HOST")
            host = host_raw
        elif is_cloud_run:
            host = "0.0.0.0"
        else:
            host = "127.0.0.1"

        engine = source_env.get("AGENT_TEAM_ENGINE", "").strip().lower() or "auto"
        if engine not in _VALID_ENGINES:
            raise ValueError(
                f"AGENT_TEAM_ENGINE must be one of {sorted(_VALID_ENGINES)}, got {engine!r}."
            )

        provider = source_env.get("AGENT_TEAM_PROVIDER", "").strip().lower() or "auto"
        if provider not in _VALID_PROVIDERS:
            raise ValueError(
                f"AGENT_TEAM_PROVIDER must be one of {sorted(_VALID_PROVIDERS)}, got {provider!r}."
            )

        autonomy = source_env.get("AGENT_TEAM_AUTONOMY", "").strip().lower() or "standard"
        if autonomy not in _VALID_AUTONOMY:
            raise ValueError(
                f"AGENT_TEAM_AUTONOMY must be one of {sorted(_VALID_AUTONOMY)}, got {autonomy!r}."
            )

        strict_provider = _parse_bool(
            source_env.get("AGENT_TEAM_STRICT_PROVIDER"),
            default=True,
            label="AGENT_TEAM_STRICT_PROVIDER",
        )

        token_raw = source_env.get("AGENT_TEAM_API_TOKEN", "")
        api_token = token_raw.strip() if token_raw and token_raw.strip() else None

        collected_secrets: dict[str, str] = {}
        for var_name in _SENSITIVE_ENV_VARS:
            raw_val = source_env.get(var_name, "")
            if raw_val and raw_val.strip():
                collected_secrets[var_name] = raw_val.strip()

        return cls(
            app_name=app_name,
            workspace_dir=resolved_workspace,
            data_dir=resolved_data_dir,
            host=host,
            port=port,
            is_cloud_run=is_cloud_run,
            default_engine=engine,
            default_provider=provider,
            default_autonomy=autonomy,
            strict_provider=strict_provider,
            _api_token=api_token,
            _env_secrets=MappingProxyType(collected_secrets),
        )

    @property
    def db_path(self) -> Path:
        """Return the SQLite database path inside ``data_dir``."""
        return self.data_dir / "agent_team.db"

    @property
    def artifacts_dir(self) -> Path:
        """Return the artifact export directory inside ``data_dir``."""
        return self.data_dir / "artifacts"

    @property
    def log_url(self) -> str:
        """Return the local HTTP URL logged for server startup."""
        return f"http://localhost:{self.port}"

    @property
    def is_loopback(self) -> bool:
        """Return True when the configured bind host is loopback-only."""
        return is_loopback_host(self.host)

    def validate_server_binding(self) -> None:
        """Require ``AGENT_TEAM_API_TOKEN`` when binding to any non-loopback host."""
        if not self.is_loopback and not self._api_token:
            raise ValueError(
                f"Binding to non-loopback host {self.host!r} requires "
                "AGENT_TEAM_API_TOKEN to be configured."
            )

    def get_api_token(self) -> str | None:
        """Return the configured bearer API token for trusted internal server auth."""
        return self._api_token

    def get_provider_key(self, provider: str) -> str | None:
        """Return the raw API key for ``provider`` for trusted internal adapter calls."""
        normalized = provider.strip().lower()
        if normalized == "gemini":
            return self._env_secrets.get("GEMINI_API_KEY") or self._env_secrets.get(
                "GOOGLE_API_KEY"
            )
        if normalized == "openai":
            return self._env_secrets.get("OPENAI_API_KEY")
        if normalized == "anthropic":
            return self._env_secrets.get("ANTHROPIC_API_KEY")
        if normalized == "openai-compatible":
            return self._env_secrets.get("OPENAI_COMPAT_API_KEY")
        return None

    def get_provider_endpoint(self, provider: str) -> str | None:
        """Return the configured custom endpoint URL for ``openai-compatible`` providers."""
        if provider.strip().lower() == "openai-compatible":
            return self._env_secrets.get("OPENAI_COMPAT_BASE_URL") or self._env_secrets.get(
                "OLLAMA_HOST"
            )
        return None

    def api_token_status(self) -> dict[str, Any]:
        """Return masked status for ``AGENT_TEAM_API_TOKEN``."""
        if self._api_token is None:
            return _status_entry(False, None, None)
        return _status_entry(True, "AGENT_TEAM_API_TOKEN", _mask_secret(self._api_token))

    def provider_status(self) -> dict[str, dict[str, Any]]:
        """Return masked configuration status for each supported LLM provider."""
        gemini_source: str | None = None
        gemini_val: str | None = None
        if "GEMINI_API_KEY" in self._env_secrets:
            gemini_source = "GEMINI_API_KEY"
            gemini_val = self._env_secrets["GEMINI_API_KEY"]
        elif "GOOGLE_API_KEY" in self._env_secrets:
            gemini_source = "GOOGLE_API_KEY"
            gemini_val = self._env_secrets["GOOGLE_API_KEY"]

        compat_entry = _status_entry(False, None, None)
        if "OPENAI_COMPAT_API_KEY" in self._env_secrets:
            compat_entry = _status_entry(
                True,
                "OPENAI_COMPAT_API_KEY",
                _mask_secret(self._env_secrets["OPENAI_COMPAT_API_KEY"]),
            )
        elif "OPENAI_COMPAT_BASE_URL" in self._env_secrets:
            compat_entry = _status_entry(
                True,
                "OPENAI_COMPAT_BASE_URL",
                _mask_endpoint(self._env_secrets["OPENAI_COMPAT_BASE_URL"]),
            )
        elif "OLLAMA_HOST" in self._env_secrets:
            compat_entry = _status_entry(
                True,
                "OLLAMA_HOST",
                _mask_endpoint(self._env_secrets["OLLAMA_HOST"]),
            )

        openai_val = self._env_secrets.get("OPENAI_API_KEY")
        anthropic_val = self._env_secrets.get("ANTHROPIC_API_KEY")
        return {
            "gemini": _status_entry(
                gemini_val is not None,
                gemini_source,
                _mask_secret(gemini_val) if gemini_val is not None else None,
            ),
            "openai": _status_entry(
                openai_val is not None,
                "OPENAI_API_KEY" if openai_val is not None else None,
                _mask_secret(openai_val) if openai_val is not None else None,
            ),
            "anthropic": _status_entry(
                anthropic_val is not None,
                "ANTHROPIC_API_KEY" if anthropic_val is not None else None,
                _mask_secret(anthropic_val) if anthropic_val is not None else None,
            ),
            "openai-compatible": compat_entry,
        }

    def env_status(self) -> dict[str, dict[str, Any]]:
        """Return masked status for all security-sensitive configuration environment variables."""
        result: dict[str, dict[str, Any]] = {
            "AGENT_TEAM_API_TOKEN": self.api_token_status(),
        }
        for var_name in _SENSITIVE_ENV_VARS:
            raw_val = self._env_secrets.get(var_name)
            if raw_val is None:
                result[var_name] = _status_entry(False, None, None)
            elif var_name in _ENDPOINT_ENV_VARS:
                result[var_name] = _status_entry(True, var_name, _mask_endpoint(raw_val))
            else:
                result[var_name] = _status_entry(True, var_name, _mask_secret(raw_val))
        return result

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize non-secret configuration fields and masked status entries."""
        return {
            "app_name": self.app_name,
            "workspace_dir": str(self.workspace_dir),
            "data_dir": str(self.data_dir),
            "db_path": str(self.db_path),
            "artifacts_dir": str(self.artifacts_dir),
            "host": self.host,
            "port": self.port,
            "log_url": self.log_url,
            "is_loopback": self.is_loopback,
            "is_cloud_run": self.is_cloud_run,
            "default_engine": self.default_engine,
            "default_provider": self.default_provider,
            "default_autonomy": self.default_autonomy,
            "strict_provider": self.strict_provider,
            "api_token": self.api_token_status(),
            "providers": self.provider_status(),
            "env": self.env_status(),
        }


__all__ = [
    "AppConfig",
    "CONFIG_ENV_VARS",
    "is_loopback_host",
]
