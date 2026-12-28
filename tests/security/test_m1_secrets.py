"""Security tests for M1 SecretScanner detection, redaction, idempotency, and ReDoS resistance."""

from __future__ import annotations

import base64
import hashlib
import time
import unittest
from typing import Any

from agent_team.security.secrets import SecretScanner


def _make_jwt() -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
    pay = base64.urlsafe_b64encode(b'{"sub":"user123","role":"admin"}').decode().rstrip("=")
    sig = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    return f"{hdr}.{pay}.{sig}"


class TestSecretScanner(unittest.TestCase):
    def setUp(self) -> None:
        self.scanner = SecretScanner()

    def test_detects_all_categories_and_is_idempotent(self) -> None:
        pem_header = "-----BEGIN " + "RSA PRIVATE KEY-----"
        pem_footer = "-----END " + "RSA PRIVATE KEY-----"
        pem_body = "MIIEowIBAAKCAQEAv7N0ExampleKeyBodyLine1234567890"
        aws_key = "AKIA" + "IOSFODNN7EXAMPLE"
        gcp_key = "AIza" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q"
        anth_key = "sk-ant-" + "api03-1234567890abcdefghijklmnopQRST"
        oai_key = "sk-proj-" + "1234567890abcdefghijklmnopQRST"
        groq_key = "gsk_" + "1234567890abcdefghijklmnop"
        hf_key = "hf_" + "1234567890abcdefghijklmnop"
        gh_key = "ghp_" + "1234567890abcdefghijklmnop"
        slack_key = "xoxb-" + "1234567890-abcdef"
        stripe_key = "sk_live_" + "1234567890abcdef1234"
        jwt_tok = _make_jwt()
        aws_secret_val = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"

        samples = [
            ("pem_private_key", f"{pem_header}\n{pem_body}\n{pem_footer}"),
            ("pem_private_key", f"{pem_header}\\n{pem_body}\\n{pem_footer}"),
            ("pem_private_key", f"{pem_header}\n{pem_body}"),
            ("aws_access_key", f"aws={aws_key}"),
            ("gcp_api_key", f"gcp={gcp_key}"),
            ("anthropic_key", f"anth={anth_key}"),
            ("openai_key", f"oai={oai_key}"),
            ("groq_key", f"groq={groq_key}"),
            ("hf_token", f"hf={hf_key}"),
            ("github_token", f"gh={gh_key}"),
            ("slack_token", f"slack={slack_key}"),
            ("stripe_key", f"stripe={stripe_key}"),
            ("jwt", f"tok={jwt_tok}"),
            ("url_credential", "postgres://admin:SuperPass123@db.local:5432/atlas"),
            ("bearer_token", "Authorization: Bearer opaque-session-token-98765"),
            ("aws_secret_access_key", f'aws_secret_access_key="{aws_secret_val}"'),
            ("generic_secret", 'password="example-password-123"'),
            ("generic_secret", '{\\"client_secret\\": \\"test-client-secret-99\\"}'),
            ("high_entropy", f"raw={aws_secret_val}"),
        ]

        for expected_kind, text in samples:
            with self.subTest(kind=expected_kind, sample=text[:40]):
                redacted, findings = self.scanner.redact(text)
                self.assertTrue(findings, f"Expected finding for {expected_kind}")
                self.assertIn(expected_kind, [f.kind for f in findings])
                self.assertIn(f"[REDACTED:{expected_kind}]", redacted)

                # Zero raw secret leakage inside SecretFinding objects.
                for finding in findings:
                    finding_json = finding.model_dump_json()
                    self.assertNotIn(aws_secret_val, finding_json)
                    self.assertNotIn(oai_key, finding_json)
                    self.assertNotIn(jwt_tok, finding_json)
                    self.assertNotIn("SuperPass123", finding_json)

                # Idempotency: second pass produces zero new findings and unchanged text.
                redacted2, findings2 = self.scanner.redact(redacted)
                self.assertEqual(redacted2, redacted)
                self.assertEqual(findings2, [])

        # URL redaction preserves scheme, user, host, port, and db name.
        url_redacted, _ = self.scanner.redact("postgres://admin:SuperPass123@db.local:5432/atlas")
        self.assertEqual(
            url_redacted,
            "postgres://admin:[REDACTED:url_credential]@db.local:5432/atlas",
        )

    def test_zero_false_positives_on_safe_inputs(self) -> None:
        cert = (
            "-----BEGIN CERTIFICATE-----\n"
            "MIIDXTCCAkWgAwIBAgIJALa8\n"
            "-----END CERTIFICATE-----"
        )
        sha256_hex = hashlib.sha256(b"atlas-audit-row").hexdigest()
        git_sha = hashlib.sha1(b"commit").hexdigest()
        safe_texts = [
            cert,
            sha256_hex,
            git_sha,
            "550e8400-e29b-41d4-a716-446655440000",
            "sha256-AbCdEf1234567890+/GhIjKlMnOpQrStUvWxYz1234=",
            "src/agent_team/security/secrets.py",
            "/home/antigravity/agent-team/src/agent_team/db.py",
            "task-12345678901234567890",
            "risk_live_1234567890abcdef",
            "यह परियोजना समीक्षा और सुरक्षा परीक्षण की जानकारी है।",
            "password=${DB_PASSWORD}",
            "api_key=<YOUR_API_KEY>",
            "token=$API_TOKEN",
            "password=***",
            "password=os.environ['DB_PASS']",
            "token=process.env.TOKEN",
            "password=none",
            "secret=null",
            "max_tokens=4096",
        ]
        for text in safe_texts:
            with self.subTest(text=text):
                redacted, findings = self.scanner.redact(text)
                self.assertEqual(findings, [], f"Unexpected false positive on {text!r}: {findings}")
                self.assertEqual(redacted, text)

    def test_redact_obj_edge_cases_and_non_mutation(self) -> None:
        oai_key = "sk-proj-" + "1234567890abcdefghijklmnopQRST"
        cyclic: dict[str, Any] = {"name": "root"}
        cyclic["self"] = cyclic

        deep: dict[str, Any] = {"leaf": "ok"}
        for _ in range(45):
            deep = {"next": deep}

        raw_bytes_no_secret = b"\x80\xff\x00\xfe"
        payload: dict[str, Any] = {
            "password": "my-actual-password",
            "max_tokens": 2048,
            "token_count": "17",
            "api_key_configured": True,
            "api_key_hint": "****QRST",
            "dsn": "postgres://u:pw1234@localhost:5432/app",
            oai_key: "secret-as-key",
            "empty": "",
            "none": None,
            "unicode": "कृपया जांच करें",
            "binary_clean": raw_bytes_no_secret,
            "binary_secret": f"token={oai_key}".encode(),
            "cycle": cyclic,
            "deep": deep,
        }

        redacted, count = self.scanner.redact_obj(payload)
        self.assertGreaterEqual(count, 4)
        # Original input was not mutated.
        self.assertEqual(payload["password"], "my-actual-password")
        self.assertEqual(redacted["password"], "[REDACTED:sensitive_key]")
        self.assertEqual(redacted["max_tokens"], 2048)
        self.assertEqual(redacted["token_count"], "17")
        self.assertIs(redacted["api_key_configured"], True)
        self.assertEqual(redacted["api_key_hint"], "****QRST")
        self.assertEqual(
            redacted["dsn"], "postgres://u:[REDACTED:url_credential]@localhost:5432/app"
        )
        self.assertIn("[REDACTED:openai_key]", redacted)
        self.assertEqual(redacted["binary_clean"], raw_bytes_no_secret)
        self.assertIsInstance(redacted["binary_secret"], bytes)
        self.assertNotIn(oai_key.encode(), redacted["binary_secret"])
        self.assertEqual(redacted["cycle"]["self"], "[CIRCULAR_REF]")
        self.assertIn("MAX_DEPTH_EXCEEDED", str(redacted["deep"]))

        # None / empty / bytes inputs to scan() and redact() never crash.
        self.assertEqual(self.scanner.scan(None), [])
        self.assertEqual(self.scanner.redact(None), ("", []))
        self.assertEqual(self.scanner.scan(""), [])
        self.assertEqual(self.scanner.scan(b"\x80\xff\x00"), [])

    def test_redos_latency_under_500ms_on_200kb_adversarial_inputs(self) -> None:
        adversarial_inputs = [
            "A" * 200_000,
            ("password=" + " " * 200) * 900,
            ("http://" + "u" * 100 + ":") * 1500,
            ("-----BEGIN RSA PRIVATE KEY-----\n" + "x" * 2000) * 80,
            ("Bearer " + "a" * 50 + " ") * 3500,
        ]
        for idx, text in enumerate(adversarial_inputs):
            with self.subTest(case=idx):
                t0 = time.monotonic()
                _ = self.scanner.redact(text)
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                self.assertLess(elapsed_ms, 500.0, f"Adversarial case {idx} took {elapsed_ms:.1f}ms")


if __name__ == "__main__":
    unittest.main()
