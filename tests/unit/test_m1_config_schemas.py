"""Unit tests for M1 AppConfig, __main__ entry point, schemas, and import DAG."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from agent_team import __app_name__, __main__, __version__
from agent_team.config import CONFIG_ENV_VARS, AppConfig, is_loopback_host
from agent_team.schemas import (
    ApprovalRecord,
    Citation,
    ExecutionEnvelope,
    SecretFinding,
)


class TestAppConfig(unittest.TestCase):
    def test_defaults_and_env_var_catalog(self) -> None:
        self.assertIn("AGENT_TEAM_API_TOKEN", CONFIG_ENV_VARS)
        self.assertIn("GEMINI_API_KEY", CONFIG_ENV_VARS)
        self.assertIn("OLLAMA_HOST", CONFIG_ENV_VARS)
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            cfg = AppConfig.from_env(workspace_dir=ws, env={})
            self.assertEqual(cfg.app_name, "Atlas Agent Team")
            self.assertEqual(cfg.workspace_dir, ws.resolve())
            self.assertEqual(cfg.port, 8080)
            self.assertEqual(cfg.host, "127.0.0.1")
            self.assertTrue(cfg.is_loopback)
            self.assertFalse(cfg.is_cloud_run)
            self.assertEqual(cfg.log_url, "http://localhost:8080")
            self.assertEqual(cfg.db_path, cfg.data_dir / "agent_team.db")
            self.assertEqual(cfg.artifacts_dir, cfg.data_dir / "artifacts")
            self.assertEqual(cfg.default_engine, "auto")
            self.assertEqual(cfg.default_provider, "auto")
            self.assertEqual(cfg.default_autonomy, "standard")
            self.assertTrue(cfg.strict_provider)
            cfg.validate_server_binding()

    def test_overrides_and_data_dir_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "workspace"
            data = Path(tmp) / "data"
            cfg = AppConfig.from_env(
                workspace_dir=ws,
                data_dir=data,
                env={
                    "AGENT_TEAM_NAME": "Custom Atlas",
                    "PORT": "9091",
                    "AGENT_TEAM_ENGINE": "live-llm",
                    "AGENT_TEAM_PROVIDER": "gemini",
                    "AGENT_TEAM_AUTONOMY": "read-only",
                    "AGENT_TEAM_STRICT_PROVIDER": "false",
                },
            )
            self.assertEqual(cfg.app_name, "Custom Atlas")
            self.assertEqual(cfg.data_dir, data.resolve())
            self.assertEqual(cfg.port, 9091)
            self.assertEqual(cfg.log_url, "http://localhost:9091")
            self.assertEqual(cfg.default_engine, "live-llm")
            self.assertEqual(cfg.default_provider, "gemini")
            self.assertEqual(cfg.default_autonomy, "read-only")
            self.assertFalse(cfg.strict_provider)

    def test_port_validation(self) -> None:
        blank_cfg = AppConfig.from_env(env={"PORT": "   "})
        self.assertEqual(blank_cfg.port, 8080)
        for bad_port in ("0", "-1", "65536", "abc", "8080.5", "8080\x00"):
            with self.subTest(port=bad_port), self.assertRaises(ValueError):
                AppConfig.from_env(env={"PORT": bad_port})

    def test_k_service_and_loopback_binding_validation(self) -> None:
        self.assertTrue(is_loopback_host("127.0.0.1"))
        self.assertTrue(is_loopback_host("127.0.0.2"))
        self.assertTrue(is_loopback_host("::1"))
        self.assertTrue(is_loopback_host("[::1]"))
        self.assertTrue(is_loopback_host("localhost"))
        self.assertTrue(is_loopback_host("LOCALHOST"))
        self.assertFalse(is_loopback_host("0.0.0.0"))
        self.assertFalse(is_loopback_host("192.168.1.10"))
        self.assertFalse(is_loopback_host("example.com"))
        self.assertFalse(is_loopback_host(""))

        cfg_cloud = AppConfig.from_env(env={"K_SERVICE": "atlas-api"})
        self.assertTrue(cfg_cloud.is_cloud_run)
        self.assertEqual(cfg_cloud.host, "0.0.0.0")
        self.assertFalse(cfg_cloud.is_loopback)
        with self.assertRaises(ValueError):
            cfg_cloud.validate_server_binding()

        cfg_cloud_auth = AppConfig.from_env(
            env={"K_SERVICE": "atlas-api", "AGENT_TEAM_API_TOKEN": "tok-1234567890abcdef"}
        )
        cfg_cloud_auth.validate_server_binding()
        self.assertEqual(cfg_cloud_auth.get_api_token(), "tok-1234567890abcdef")

    def test_null_bytes_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AppConfig.from_env(workspace_dir="bad\x00ws", env={})
        with self.assertRaises(ValueError):
            AppConfig.from_env(data_dir="bad\x00data", env={})
        with self.assertRaises(ValueError):
            AppConfig.from_env(env={"AGENT_TEAM_WORKSPACE": "/tmp/a\x00b"})
        with self.assertRaises(ValueError):
            AppConfig.from_env(env={"AGENT_TEAM_DATA_DIR": "/tmp/a\x00b"})

    def test_secret_masking_and_zero_leak_in_repr_and_public_dict(self) -> None:
        short_secret = "shortkey9"
        long_secret = "super-long-synthetic-key-value-WXYZ"
        endpoint_with_creds = "https://alice:hunter2pw@example.internal:8443/v1?token=abc#frag"
        api_token = "bearer-tok-value-9876"

        cfg = AppConfig.from_env(
            env={
                "AGENT_TEAM_API_TOKEN": api_token,
                "GOOGLE_API_KEY": short_secret,
                "OPENAI_API_KEY": long_secret,
                "OPENAI_COMPAT_BASE_URL": endpoint_with_creds,
                "OLLAMA_HOST": "http://user:pw@127.0.0.1:11434/api?x=1#y",
            }
        )

        # Trusted getters still return raw values internally.
        self.assertEqual(cfg.get_provider_key("gemini"), short_secret)
        self.assertEqual(cfg.get_provider_key("openai"), long_secret)
        self.assertIsNone(cfg.get_provider_key("anthropic"))
        self.assertEqual(cfg.get_api_token(), api_token)

        # repr() and to_public_dict() must contain zero raw secret values.
        cfg_repr = repr(cfg)
        public = cfg.to_public_dict()
        public_json = json.dumps(public)
        for leaked in (short_secret, long_secret, "hunter2pw", "alice", api_token, "token=abc"):
            self.assertNotIn(leaked, cfg_repr)
            self.assertNotIn(leaked, public_json)

        # Exact 3-key shape on all status entries.
        expected_keys = {"configured", "source", "hint"}
        self.assertEqual(set(cfg.api_token_status().keys()), expected_keys)
        self.assertEqual(cfg.api_token_status()["hint"], "****9876")
        for status in cfg.provider_status().values():
            self.assertEqual(set(status.keys()), expected_keys)
        for status in cfg.env_status().values():
            self.assertEqual(set(status.keys()), expected_keys)

        # Short secret leaks zero chars; long secret shows only last 4.
        self.assertEqual(
            cfg.provider_status()["gemini"],
            {"configured": True, "source": "GOOGLE_API_KEY", "hint": "***"},
        )
        self.assertEqual(
            cfg.provider_status()["openai"],
            {"configured": True, "source": "OPENAI_API_KEY", "hint": "****WXYZ"},
        )
        self.assertEqual(
            cfg.env_status()["OPENAI_COMPAT_BASE_URL"],
            {
                "configured": True,
                "source": "OPENAI_COMPAT_BASE_URL",
                "hint": "https://example.internal:8443/v1",
            },
        )
        self.assertEqual(
            cfg.env_status()["OLLAMA_HOST"],
            {
                "configured": True,
                "source": "OLLAMA_HOST",
                "hint": "http://127.0.0.1:11434/api",
            },
        )

    def test_gemini_prefers_gemini_api_key_over_google_api_key(self) -> None:
        cfg = AppConfig.from_env(
            env={
                "GEMINI_API_KEY": "gemini-primary-1234567890",
                "GOOGLE_API_KEY": "google-fallback-1234567890",
            }
        )
        self.assertEqual(cfg.get_provider_key("gemini"), "gemini-primary-1234567890")
        self.assertEqual(cfg.provider_status()["gemini"]["source"], "GEMINI_API_KEY")

    def test_invalid_endpoint_url_masked_safely(self) -> None:
        cfg = AppConfig.from_env(env={"OLLAMA_HOST": "not-a-valid-url"})
        self.assertEqual(cfg.env_status()["OLLAMA_HOST"]["hint"], "***")


class TestMainEntryPoint(unittest.TestCase):
    def test_version_flags(self) -> None:
        for flag in ("--version", "-V"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = __main__.main([flag])
            self.assertEqual(rc, 0)
            self.assertIn(__app_name__, buf.getvalue())
            self.assertIn(__version__, buf.getvalue())

    def test_missing_m5_cli_message_and_unrelated_import_error_propagates(self) -> None:
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            real_rc = __main__.main([])
        self.assertEqual(real_rc, 2)

        missing_cli = ModuleNotFoundError("No module named 'agent_team.cli'", name="agent_team.cli")
        err_buf2 = io.StringIO()
        with (
            mock.patch.object(__main__.importlib, "import_module", side_effect=missing_cli),
            redirect_stderr(err_buf2),
        ):
            rc = __main__.main([])
        self.assertEqual(rc, 1)
        self.assertIn("Milestone M5", err_buf2.getvalue())

        unrelated = ModuleNotFoundError("No module named 'some_other_dep'", name="some_other_dep")
        with (
            mock.patch.object(__main__.importlib, "import_module", side_effect=unrelated),
            self.assertRaises(ModuleNotFoundError) as ctx,
        ):
            __main__.main([])
        self.assertEqual(ctx.exception.name, "some_other_dep")


class TestSchemas(unittest.TestCase):
    def test_execution_envelope_strict_false_and_json_schema(self) -> None:
        env = ExecutionEnvelope(
            execution_engine="local-deterministic",
            provider="none",
            model="deterministic-v1",
        )
        self.assertIs(env.is_simulated, False)
        self.assertEqual(env.output_language, "en")

        schema = ExecutionEnvelope.model_json_schema()
        is_sim_prop = schema["properties"]["is_simulated"]
        self.assertIs(is_sim_prop["const"], False)

        for bad_value in (True, 0, 1, "false", "False", None, []):
            with self.subTest(is_simulated=bad_value), self.assertRaises(ValidationError):
                ExecutionEnvelope(
                    execution_engine="local-deterministic",
                    provider="none",
                    model="deterministic-v1",
                    is_simulated=bad_value,  # type: ignore[arg-type]
                )

        # Frozen model blocks mutation.
        with self.assertRaises(ValidationError):
            env.is_simulated = True  # type: ignore[misc]

    def test_execution_envelope_language_fallback_and_provider_rules(self) -> None:
        with self.assertRaises(ValidationError):
            ExecutionEnvelope(
                execution_engine="local-deterministic",
                provider="none",
                model="deterministic-v1",
                output_language="en ",  # type: ignore[arg-type]
            )
        with self.assertRaises(ValidationError):
            ExecutionEnvelope(
                execution_engine="local-deterministic",
                provider="none",
                model="deterministic-v1",
                fallback_used=True,
                fallback_reason="   ",
            )
        with self.assertRaises(ValidationError):
            ExecutionEnvelope(
                execution_engine="local-deterministic",
                provider="openai",
                model="gpt-4o",
            )
        with self.assertRaises(ValidationError):
            ExecutionEnvelope(
                execution_engine="live-llm",
                provider="none",
                model="gpt-4o",
            )

        valid_fallback = ExecutionEnvelope(
            execution_engine="local-deterministic",
            provider="none",
            model="deterministic-v1",
            fallback_used=True,
            fallback_reason="No API key configured; switched to local deterministic mode.",
        )
        self.assertTrue(valid_fallback.fallback_used)

    def test_citation_and_secret_finding_validators(self) -> None:
        with self.assertRaises(ValidationError):
            Citation(source_type="workspace_file", source="a.py", line_start=10, line_end=5)

        finding = SecretFinding(
            kind="openai_key",
            severity="critical",
            start=5,
            end=25,
            length=20,
            line=1,
            detector="regex",
            marker="[REDACTED:openai_key]",
        )
        fields = set(SecretFinding.model_fields.keys())
        self.assertNotIn("raw", fields)
        self.assertNotIn("value", fields)
        self.assertNotIn("secret", fields)
        self.assertNotIn("fingerprint", fields)
        self.assertNotIn("sha256", fields)
        self.assertEqual(finding.length, 20)

        with self.assertRaises(ValidationError):
            SecretFinding(
                kind="openai_key",
                severity="critical",
                start=5,
                end=25,
                length=10,
                detector="regex",
                marker="[REDACTED:openai_key]",
            )

    def test_approval_record_assignment_validation(self) -> None:
        record = ApprovalRecord(
            approval_id="apr_1",
            run_id=None,
            step_id=None,
            agent_id="software_engineer",
            tool_name="code.apply_patch",
            risk_tier="write_local",
            args_preview={"path": "a.py"},
            args_sha256=None,
            reason="Apply patch",
            created_at="2026-12-22T00:00:00.000000Z",
        )
        record.status = "approved"
        self.assertEqual(record.status, "approved")
        with self.assertRaises(ValidationError):
            record.status = "bogus"  # type: ignore[assignment]


class TestZeroCircularImports(unittest.TestCase):
    def test_import_orders_in_fresh_subprocesses(self) -> None:
        src_dir = str(Path(__file__).resolve().parents[2] / "src")
        env = {"PYTHONPATH": src_dir, "PATH": "/usr/bin:/bin"}
        import_commands = [
            "import agent_team.security.secrets; import agent_team.db; import agent_team.security.approvals",
            "import agent_team.db; import agent_team.security; import agent_team.security.approvals",
            "import agent_team.security.approvals; import agent_team.config; import agent_team.schemas",
            "from agent_team.security import PathSandbox, SecretScanner, ApprovalService",
        ]
        for cmd in import_commands:
            with self.subTest(cmd=cmd):
                proc = subprocess.run(
                    [sys.executable, "-c", cmd],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
