"""Security tests for M1 PathSandbox jail, symlink resolution, and protected paths."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from agent_team.security.sandbox import MAX_SYMLINK_DEPTH, PathSandbox, SandboxViolationError


class TestPathSandbox(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.ws = self.base / "ws"
        self.ws.mkdir()
        self.sibling = self.base / "ws_other"
        self.sibling.mkdir()
        (self.sibling / "secret.txt").write_text("outside", encoding="utf-8")
        (self.ws / "safe.txt").write_text("ok", encoding="utf-8")
        self.sandbox = PathSandbox(self.ws, extra_protected=("custom/secrets", "*.vault"))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_valid_paths_and_git_metadata_files_allowed(self) -> None:
        self.assertEqual(self.sandbox.resolve("safe.txt"), self.ws / "safe.txt")
        self.assertEqual(self.sandbox.resolve(".", write=False), self.ws)
        self.assertEqual(self.sandbox.resolve("", write=False), self.ws)
        self.assertEqual(self.sandbox.resolve(self.ws / "safe.txt"), self.ws / "safe.txt")
        for allowed in (".gitignore", ".gitattributes", ".gitkeep", "src/app.py"):
            with self.subTest(path=allowed):
                res = self.sandbox.resolve(allowed, write=True)
                self.assertTrue(res.is_relative_to(self.ws))

    def test_reject_null_control_backslash_windows_drive_and_root_write(self) -> None:
        cases = [
            ("a\x00b", "null_byte", False),
            ("a\nb.txt", "control_char", False),
            ("a\x7fb.txt", "control_char", False),
            ("..\\..\\etc\\passwd", "backslash_not_allowed", False),
            ("a\\b.txt", "backslash_not_allowed", True),
            ("C:/Windows/win.ini", "windows_drive_path", False),
            ("d:secret.txt", "windows_drive_path", True),
            (".", "root_write", True),
            ("", "root_write", True),
            ("./", "root_write", True),
            (self.ws, "root_write", True),
        ]
        for raw, expected_code, is_write in cases:
            with self.subTest(raw=raw, write=is_write), self.assertRaises(SandboxViolationError) as ctx:
                self.sandbox.resolve(raw, write=is_write)
            self.assertEqual(ctx.exception.reason_code, expected_code)

        # Bytes paths rejected.
        with self.assertRaises(SandboxViolationError) as ctx:
            self.sandbox.resolve(b"safe.txt")  # type: ignore[arg-type]
        self.assertEqual(ctx.exception.reason_code, "invalid_type")

    def test_reject_traversal_absolute_outside_and_prefix_collision(self) -> None:
        for raw in ("../ws_other/secret.txt", "/etc/passwd", str(self.sibling / "secret.txt")):
            with self.subTest(raw=raw), self.assertRaises(SandboxViolationError) as ctx:
                self.sandbox.resolve(raw, write=False)
            self.assertEqual(ctx.exception.reason_code, "outside_workspace")

    def test_symlink_escapes_chains_loops_depth_and_dangling(self) -> None:
        outside_file = self.sibling / "secret.txt"
        link_file = self.ws / "link_outside.txt"
        os.symlink(outside_file, link_file)
        with self.assertRaises(SandboxViolationError) as ctx:
            self.sandbox.resolve("link_outside.txt")
        self.assertEqual(ctx.exception.reason_code, "symlink_escape")

        # Symlink to outside dir + nonexistent nested path.
        link_dir = self.ws / "dir_outside"
        os.symlink(self.sibling, link_dir)
        with self.assertRaises(SandboxViolationError) as ctx:
            self.sandbox.resolve("dir_outside/new_sub/deep/file.txt", write=True)
        self.assertEqual(ctx.exception.reason_code, "symlink_escape")

        # Chained symlink escaping workspace.
        hop1 = self.ws / "hop1"
        hop2 = self.ws / "hop2"
        os.symlink(outside_file, hop2)
        os.symlink(hop2, hop1)
        with self.assertRaises(SandboxViolationError) as ctx:
            self.sandbox.resolve("hop1")
        self.assertEqual(ctx.exception.reason_code, "symlink_escape")

        # Dangling symlink pointing outside.
        dangling = self.ws / "dangling_out"
        os.symlink(self.sibling / "does_not_exist.txt", dangling)
        with self.assertRaises(SandboxViolationError) as ctx:
            self.sandbox.resolve("dangling_out", write=True)
        self.assertEqual(ctx.exception.reason_code, "symlink_escape")

        # Self-loop.
        self_loop = self.ws / "self_loop"
        os.symlink(self_loop, self_loop)
        with self.assertRaises(SandboxViolationError) as ctx:
            self.sandbox.resolve("self_loop")
        self.assertEqual(ctx.exception.reason_code, "symlink_loop")

        # 2-node loop.
        loop_a = self.ws / "loop_a"
        loop_b = self.ws / "loop_b"
        os.symlink(loop_b, loop_a)
        os.symlink(loop_a, loop_b)
        with self.assertRaises(SandboxViolationError) as ctx:
            self.sandbox.resolve("loop_a")
        self.assertEqual(ctx.exception.reason_code, "symlink_loop")

        # 45-hop symlink chain exceeds MAX_SYMLINK_DEPTH (32).
        prev = self.ws / "safe.txt"
        for i in range(45):
            cur = self.ws / f"chain_{i}"
            os.symlink(prev, cur)
            prev = cur
        self.assertEqual(MAX_SYMLINK_DEPTH, 32)
        with self.assertRaises(SandboxViolationError) as ctx:
            self.sandbox.resolve("chain_44")
        self.assertEqual(ctx.exception.reason_code, "symlink_depth")

    def test_symlinked_workspace_root(self) -> None:
        ws_link = self.base / "ws_link"
        os.symlink(self.ws, ws_link)
        sb = PathSandbox(ws_link)
        self.assertEqual(sb.workspace_root, self.ws)
        self.assertEqual(sb.resolve("safe.txt"), self.ws / "safe.txt")
        self.assertEqual(sb.resolve(ws_link / "safe.txt"), self.ws / "safe.txt")

    def test_protected_paths_and_alias_defenses(self) -> None:
        protected_writes = [
            ".git/config",
            ".git/HEAD",
            ".env",
            ".env.local",
            ".ENV",
            "server.pem",
            "private.key",
            "id_rsa",
            "id_rsa.pub",
            "id_ed25519",
            ".agents/teamwork/state.md",
            "custom/secrets/token.txt",
            "backup.vault",
        ]
        for rel in protected_writes:
            with self.subTest(path=rel), self.assertRaises(SandboxViolationError) as ctx:
                self.sandbox.resolve(rel, write=True)
            self.assertEqual(ctx.exception.reason_code, "protected_path")

        # Symlink innocent.txt -> .env must be blocked on write.
        os.symlink(self.ws / ".env", self.ws / "innocent.txt")
        with self.assertRaises(SandboxViolationError) as ctx:
            self.sandbox.resolve("innocent.txt", write=True)
        self.assertEqual(ctx.exception.reason_code, "protected_path")

        # Symlink .env -> safe.txt must ALSO be blocked on write via lexical check.
        os.symlink(self.ws / "safe.txt", self.ws / ".env")
        with self.assertRaises(SandboxViolationError) as ctx:
            self.sandbox.resolve(".env", write=True)
        self.assertEqual(ctx.exception.reason_code, "protected_path")

        # Reads allowed by default, blocked when deny_protected_reads=True.
        self.assertEqual(self.sandbox.resolve(".env.example", write=False), self.ws / ".env.example")
        strict_sb = PathSandbox(self.ws, deny_protected_reads=True)
        with self.assertRaises(SandboxViolationError) as ctx:
            strict_sb.resolve(".env.example", write=False)
        self.assertEqual(ctx.exception.reason_code, "protected_path")
        with self.assertRaises(SandboxViolationError) as ctx:
            strict_sb.resolve(".env", write=False)
        self.assertEqual(ctx.exception.reason_code, "protected_path")


if __name__ == "__main__":
    unittest.main()
