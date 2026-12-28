"""Tier 4 Playwright headless Chromium E2E tests for the 8-view Web Command Center (T4-WEB-01..T4-WEB-02)."""

from __future__ import annotations

import os
import re
import unittest
from typing import Any

from tests.e2e_suite.harness.api_client import LiveServerManager
from tests.e2e_suite.harness.assertions import assert_english_only, assert_no_secrets_leaked
from tests.e2e_suite.harness.workspace import TempWorkspace
from tests.e2e_suite.registry import e2e_case

_BROWSER_ENV_PATH = "/opt/ms-playwright"

_VIEW_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Launcher", re.compile(r"\blaunch(er)?\b|\bmission\b|\bhome\b", re.IGNORECASE)),
    ("Roster", re.compile(r"\broster\b|\bagents?\b|\bteam\b", re.IGNORECASE)),
    ("DAG/Board", re.compile(r"\bdag\b|\bboard\b|\bworkflow\b|\btasks?\b", re.IGNORECASE)),
    ("Approvals", re.compile(r"\bapprovals?\b|\bgates?\b", re.IGNORECASE)),
    ("Artifacts", re.compile(r"\bartifacts?\b|\boutputs?\b", re.IGNORECASE)),
    ("Memory/SOP", re.compile(r"\bmemory\b|\bsop\b|\bops\b", re.IGNORECASE)),
    ("Replay/Audit", re.compile(r"\breplay\b|\baudit\b|\bevents?\b", re.IGNORECASE)),
    ("Settings", re.compile(r"\bsettings?\b|\bproviders?\b|\bconfig\b", re.IGNORECASE)),
)

_EXPECTED_AGENT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("chief_of_staff", ("chief_of_staff", "chief of staff")),
    ("deep_researcher", ("deep_researcher", "deep research", "researcher")),
    ("solutions_architect", ("solutions_architect", "architect")),
    ("software_engineer", ("software_engineer", "software engineer", "engineering lead")),
    ("data_engineer", ("data_engineer", "data & automation", "data engineer")),
    ("comms_writer", ("comms_writer", "writer", "communications")),
    ("ops_manager", ("ops_manager", "operations", "ops manager")),
    ("qa_security_auditor", ("qa_security_auditor", "security auditor", "qa reviewer")),
)


def _load_sync_playwright() -> Any:
    """Import Playwright lazily so ``run_e2e.py --list`` stays pure stdlib."""
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", _BROWSER_ENV_PATH)
    from playwright.sync_api import sync_playwright

    return sync_playwright


def _make_fake_secret() -> str:
    return "sk-" + "live-" + "XSSPLAYWRIGHTSECRET9876543210abcdef"


def _click_nav_view(page: Any, label: str, pattern: re.Pattern[str]) -> str:
    """Click the navigation control matching ``pattern`` and return its visible label."""
    nav_candidates = page.locator(
        "nav button, nav a, [role='tablist'] [role='tab'], [data-view], aside button, aside a"
    )
    count = nav_candidates.count()
    for idx in range(count):
        el = nav_candidates.nth(idx)
        try:
            if not el.is_visible():
                continue
            text = (el.inner_text() or "").strip()
            data_view = el.get_attribute("data-view") or ""
            aria = el.get_attribute("aria-label") or ""
        except Exception:
            continue
        combined = f"{text} {data_view} {aria}"
        if pattern.search(combined):
            el.click()
            page.wait_for_timeout(250)
            return text or data_view or aria or label
    raise AssertionError(f"Navigation control for view {label!r} not found (scanned {count} candidates)")


def _extract_non_input_text(page: Any) -> str:
    """Return rendered page text excluding user-editable textarea/input values."""
    return str(
        page.evaluate(
            """() => {
                const clone = document.body.cloneNode(true);
                for (const el of clone.querySelectorAll('textarea, input, script, style')) {
                    el.remove();
                }
                return clone.innerText || clone.textContent || '';
            }"""
        )
    )


def _read_theme_snapshot(page: Any) -> dict[str, str]:
    return dict(
        page.evaluate(
            """() => {
                const root = document.documentElement;
                const body = document.body;
                const rootStyle = getComputedStyle(root);
                const bodyStyle = getComputedStyle(body);
                return {
                    rootTheme: root.getAttribute('data-theme') || '',
                    bodyTheme: body.getAttribute('data-theme') || '',
                    rootClass: root.className || '',
                    bodyClass: body.className || '',
                    bg: bodyStyle.backgroundColor || rootStyle.backgroundColor || '',
                    fg: bodyStyle.color || rootStyle.color || '',
                };
            }"""
        )
    )


def _find_theme_toggle(page: Any) -> Any:
    selectors = (
        "[data-theme-toggle]",
        "#theme-toggle",
        "button[aria-label*='theme' i]",
        "button[aria-label*='dark' i]",
        "button[aria-label*='light' i]",
    )
    for sel in selectors:
        loc = page.locator(sel)
        if loc.count() > 0 and loc.first.is_visible():
            return loc.first
    buttons = page.locator("button")
    pattern = re.compile(r"\b(theme|dark|light)\b", re.IGNORECASE)
    for idx in range(buttons.count()):
        btn = buttons.nth(idx)
        try:
            if btn.is_visible() and pattern.search((btn.inner_text() or "") + " " + (btn.get_attribute("title") or "")):
                return btn
        except Exception:
            continue
    raise AssertionError("Light/dark theme toggle button not found in Web Command Center")


def _extract_runs_count(client: Any) -> int:
    resp = client.get("/api/v1/runs")
    if resp.status != 200 or resp.json_data is None:
        return 0
    data = resp.json_data
    if isinstance(data, list):
        return len(data)
    if isinstance(data, dict):
        for k in ("runs", "items", "results", "data"):
            if isinstance(data.get(k), list):
                return len(data[k])
    return 0


class TestTier4WebPlaywright(unittest.TestCase):
    """Real headless Chromium E2E tests against the live FastAPI Web Command Center."""

    @e2e_case(
        case_id="T4-WEB-01",
        tier=4,
        features=("F-01", "F-02", "F-27"),
        channel="web",
        title="Headless Chromium navigates all 8 views, toggles theme, submits Hindi mission from Launcher with EN-only output, valid CSP, and zero console errors",
    )
    def test_t4_web_01_full_navigation_theme_and_hindi_mission(self) -> None:
        sync_playwright = _load_sync_playwright()
        fake_env_key = "sk-" + "masked-" + "WebSettingsProbeKey0123456789"

        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_dataset()
            with LiveServerManager(
                ws.workspace,
                ws.data_dir,
                env_extra={"OPENAI_API_KEY": fake_env_key},
            ) as srv:
                # Verify strict CSP header directly over HTTP before opening Chromium.
                root_resp = srv.client.get("/")
                self.assertEqual(root_resp.status, 200, f"SPA root failed: {root_resp.status}")
                csp = root_resp.headers.get("content-security-policy", "")
                self.assertTrue(csp.strip(), "SPA root / must send a Content-Security-Policy header")
                self.assertNotIn("unsafe-eval", csp.lower(), f"CSP must not allow unsafe-eval: {csp}")

                # Seed real DB-backed memory so Memory/SOP view is non-empty.
                mem_resp = srv.client.post(
                    "/api/v1/memory",
                    json_body={
                        "title": "Dashboard Seed Note",
                        "content": "SQLite WAL persistence verified for Command Center.",
                        "tags": ["ui", "seed"],
                    },
                )
                self.assertIn(mem_resp.status, (200, 201), mem_resp.text[:300])
                runs_before = _extract_runs_count(srv.client)

                page_errors: list[str] = []
                console_errors: list[str] = []
                failed_requests: list[str] = []

                with sync_playwright() as pw:
                    browser = pw.chromium.launch(headless=True)
                    context = browser.new_context(viewport={"width": 1280, "height": 900})
                    try:
                        page = context.new_page()
                        page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                        page.on(
                            "console",
                            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                        )
                        page.on(
                            "response",
                            lambda resp: failed_requests.append(f"{resp.status} {resp.url}")
                            if resp.status >= 400 and not resp.url.endswith("/favicon.ico")
                            else None,
                        )

                        page.goto(f"{srv.base_url}/", wait_until="networkidle", timeout=15000)
                        title = page.title()
                        self.assertTrue(title.strip(), "SPA document title must be non-empty")

                        # Navigate across all 8 views and verify view-specific live state.
                        visited_labels: list[str] = []
                        for view_name, pattern in _VIEW_PATTERNS:
                            clicked = _click_nav_view(page, view_name, pattern)
                            visited_labels.append(clicked)
                            body_text = _extract_non_input_text(page)
                            self.assertGreater(
                                len(body_text.strip()),
                                20,
                                f"View {view_name!r} rendered empty content",
                            )
                            lower_text = body_text.lower()

                            if view_name == "Roster":
                                missing_agents = [
                                    agent_id
                                    for agent_id, aliases in _EXPECTED_AGENT_GROUPS
                                    if not any(alias in lower_text for alias in aliases)
                                ]
                                self.assertEqual(
                                    missing_agents,
                                    [],
                                    f"Roster view missing real specialist agents: {missing_agents}",
                                )
                            elif view_name == "Memory/SOP":
                                self.assertIn(
                                    "dashboard seed note",
                                    lower_text,
                                    "Memory/SOP view must render real DB-backed memory item",
                                )
                            elif view_name == "Settings":
                                assert_no_secrets_leaked(body_text, [fake_env_key])
                                self.assertTrue(
                                    any(
                                        tok in lower_text
                                        for tok in ("openai", "configured", "masked", "provider", "api key")
                                    ),
                                    f"Settings view must display masked provider env status: {body_text[:300]!r}",
                                )

                        self.assertEqual(len(visited_labels), 8, f"Expected 8 views navigated, got {visited_labels}")

                        # Toggle light/dark theme and verify attribute/class/style actually changes.
                        theme_before = _read_theme_snapshot(page)
                        toggle = _find_theme_toggle(page)
                        toggle.click()
                        page.wait_for_timeout(200)
                        theme_after = _read_theme_snapshot(page)
                        self.assertNotEqual(
                            theme_before,
                            theme_after,
                            f"Theme toggle had no observable effect: before={theme_before} after={theme_after}",
                        )

                        # Navigate back to Launcher and submit a real Hindi mission through the UI.
                        _click_nav_view(page, "Launcher", _VIEW_PATTERNS[0][1])
                        hindi_input = "इस रिपॉजिटरी की समीक्षा करो और आर्किटेक्चर प्लान बनाओ।"
                        mission_box = page.locator("textarea, input[type='text']").first
                        mission_box.wait_for(state="visible", timeout=5000)
                        mission_box.fill(hindi_input)

                        submit_btn = page.locator(
                            "button[type='submit'], button:has-text('Launch'), button:has-text('Run'), button:has-text('Submit')"
                        ).first
                        submit_btn.wait_for(state="visible", timeout=5000)
                        submit_btn.click()

                        # Wait for real backend persistence confirming mission was submitted.
                        page.wait_for_function(
                            "() => document.body.innerText.length > 0",
                            timeout=10000,
                        )
                        runs_after = runs_before
                        for _ in range(30):
                            runs_after = _extract_runs_count(srv.client)
                            if runs_after > runs_before:
                                break
                            page.wait_for_timeout(500)
                        self.assertGreater(
                            runs_after,
                            runs_before,
                            "Submitting a Hindi mission in the Launcher UI must create a persisted backend run",
                        )

                        # Wait briefly for UI output update and verify English-only rendered output.
                        page.wait_for_timeout(1200)
                        rendered_non_input = _extract_non_input_text(page)
                        assert_english_only(rendered_non_input, allow_quoted=True)

                        self.assertEqual(page_errors, [], f"Browser pageerror(s) detected: {page_errors}")
                        self.assertEqual(console_errors, [], f"Browser console.error(s) detected: {console_errors}")
                        self.assertEqual(failed_requests, [], f"Failed HTTP response(s) in browser: {failed_requests}")
                    finally:
                        context.close()
                        browser.close()

    @e2e_case(
        case_id="T4-WEB-02",
        tier=4,
        features=("F-14", "F-15", "F-23", "F-27"),
        channel="web",
        title="Headless Chromium renders XSS payloads as escaped text with window.__xss undefined, redacts secrets, and verifies intact audit chain",
    )
    def test_t4_web_02_live_xss_hardening_and_audit_verify(self) -> None:
        sync_playwright = _load_sync_playwright()
        xss_img = '<img src=x onerror="window.__xss=1">'
        xss_script = "<script>window.__xss=2</script>"
        fake_secret = _make_fake_secret()

        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                mem_resp = srv.client.post(
                    "/api/v1/memory",
                    json_body={
                        "title": "XSS Probe Memory",
                        "content": f"Payload {xss_img} {xss_script} leaked_key={fake_secret}",
                        "tags": ["xss", "security"],
                    },
                )
                self.assertIn(mem_resp.status, (200, 201), mem_resp.text[:300])
                assert_no_secrets_leaked(mem_resp.text, [fake_secret])

                mission_resp = srv.client.post(
                    "/api/v1/missions",
                    json_body={
                        "input": f"Review README.md with note {xss_img} {xss_script} key={fake_secret}",
                        "mode": "plan",
                        "engine": "local-deterministic",
                    },
                    timeout=30.0,
                )
                self.assertIn(mission_resp.status, (200, 201, 202), mission_resp.text[:300])
                assert_no_secrets_leaked(mission_resp.text, [fake_secret])

                page_errors: list[str] = []
                console_errors: list[str] = []

                with sync_playwright() as pw:
                    browser = pw.chromium.launch(headless=True)
                    context = browser.new_context(viewport={"width": 1280, "height": 900})
                    try:
                        page = context.new_page()
                        page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                        page.on(
                            "console",
                            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                        )

                        page.goto(f"{srv.base_url}/", wait_until="networkidle", timeout=15000)
                        self.assertIsNone(page.evaluate("window.__xss"), "window.__xss must be undefined on initial load")

                        # Check Memory/SOP view: payload must render as literal escaped text, never execute.
                        _click_nav_view(page, "Memory/SOP", _VIEW_PATTERNS[5][1])
                        page.get_by_text("XSS Probe Memory", exact=False).first.wait_for(state="visible", timeout=5000)
                        page.wait_for_timeout(300)

                        mem_text = page.locator("body").inner_text()
                        mem_html = page.content()
                        self.assertIsNone(page.evaluate("window.__xss"), "XSS payload executed in Memory/SOP view!")
                        self.assertEqual(
                            page.evaluate("document.querySelectorAll('img[onerror]').length"),
                            0,
                            "Injected <img onerror> element must not exist in DOM",
                        )
                        self.assertFalse(
                            page.evaluate(
                                "Array.from(document.scripts).some(s => (s.textContent || '').includes('window.__xss'))"
                            ),
                            "Injected <script> element must not exist in DOM",
                        )
                        self.assertIn(
                            "<img src=x",
                            mem_text,
                            "XSS string must be rendered literally as escaped safe text",
                        )
                        assert_no_secrets_leaked(mem_text, [fake_secret])
                        assert_no_secrets_leaked(mem_html, [fake_secret])

                        # Check Artifacts view: still zero XSS execution and zero leaked secret.
                        _click_nav_view(page, "Artifacts", _VIEW_PATTERNS[4][1])
                        page.wait_for_timeout(400)
                        self.assertIsNone(page.evaluate("window.__xss"), "XSS payload executed in Artifacts view!")
                        self.assertEqual(page.evaluate("document.querySelectorAll('img[onerror]').length"), 0)
                        assert_no_secrets_leaked(page.content(), [fake_secret])

                        # Check Replay/Audit view and trigger live audit chain verification in the UI.
                        _click_nav_view(page, "Replay/Audit", _VIEW_PATTERNS[6][1])
                        page.wait_for_timeout(400)
                        self.assertIsNone(page.evaluate("window.__xss"), "XSS payload executed in Replay/Audit view!")
                        self.assertEqual(page.evaluate("document.querySelectorAll('img[onerror]').length"), 0)
                        assert_no_secrets_leaked(page.content(), [fake_secret])

                        verify_btn = page.locator("button:has-text('Verify')").first
                        verify_btn.wait_for(state="visible", timeout=5000)
                        verify_btn.click()
                        page.wait_for_timeout(500)

                        audit_text = page.locator("body").inner_text().lower()
                        self.assertTrue(
                            any(tok in audit_text for tok in ("valid", "intact", "verified", "ok")),
                            f"Audit verify action did not confirm intact chain: {audit_text[:400]!r}",
                        )
                        self.assertNotIn("broken", audit_text)
                        self.assertNotIn("tampered", audit_text)

                        self.assertEqual(page_errors, [], f"Browser pageerror(s) detected: {page_errors}")
                        self.assertEqual(console_errors, [], f"Browser console.error(s) detected: {console_errors}")
                    finally:
                        context.close()
                        browser.close()


if __name__ == "__main__":
    unittest.main()
