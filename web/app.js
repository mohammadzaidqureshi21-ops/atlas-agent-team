import { api, clear, showToast } from "/dom.js";
import { renderLauncher } from "/views/launcher.js";
import { renderRoster } from "/views/roster.js";
import { renderDagBoard } from "/views/dag_board.js";
import { renderApprovals } from "/views/approvals.js";
import { renderArtifacts } from "/views/artifacts.js";
import { renderMemoryOps } from "/views/memory_ops.js";
import { renderReplayAudit } from "/views/replay_audit.js";
import { renderSettings } from "/views/settings.js";

const VIEWS = {
  launcher: { title: "Mission Launcher", sub: "Submit tasks in English, Hindi, or Hinglish; responses always return in English.", fn: renderLauncher },
  roster: { title: "Agents Roster", sub: "Eight specialized agents with least-privilege tool boundaries and live routing preview.", fn: renderRoster },
  dag: { title: "Runs & DAG Board", sub: "Inspect execution steps, dependency flow, controls, and honest engine labels.", fn: renderDagBoard },
  approvals: { title: "Approval Queue", sub: "Review and approve or deny gated write and test execution requests.", fn: renderApprovals },
  artifacts: { title: "Artifacts", sub: "Browse and download generated briefs, drafts, diagrams, and summaries.", fn: renderArtifacts },
  memory: { title: "Memory & Operations", sub: "Persistent memory search, SOPs, goals, tasks, and record-only schedules.", fn: renderMemoryOps },
  audit: { title: "Replay & Audit", sub: "Inspect ordered run event logs and verify the tamper-evident audit hash chain.", fn: renderReplayAudit },
  settings: { title: "Settings & Providers", sub: "Masked environment status only — raw secrets are never displayed.", fn: renderSettings },
};

const state = { activeView: "launcher", selectedRunId: null };

async function refreshHeader() {
  try {
    const [health, approvals] = await Promise.all([
      api("/api/v1/health"),
      api("/api/v1/approvals"),
    ]);
    document.getElementById("brandName").textContent = health.app_name || "Atlas Agent Team";
    document.getElementById("healthIndicator").textContent = health.db_ok ? "System healthy" : "Database error";
    document.getElementById("engineChip").textContent = `Default: ${health.engine_default}`;
    const badge = document.getElementById("pendingBadge");
    badge.textContent = String(approvals.length);
    badge.className = approvals.length > 0 ? "badge warn" : "badge";
  } catch (err) {
    document.getElementById("healthIndicator").textContent = `Offline: ${err.message}`;
  }
}

export async function navigate(viewKey, opts = {}) {
  if (!VIEWS[viewKey]) viewKey = "launcher";
  state.activeView = viewKey;
  if (opts.runId) state.selectedRunId = opts.runId;
  for (const btn of document.querySelectorAll(".nav-btn")) {
    btn.classList.toggle("active", btn.dataset.view === viewKey);
  }
  const meta = VIEWS[viewKey];
  document.getElementById("viewTitle").textContent = meta.title;
  document.getElementById("viewSubtitle").textContent = meta.sub;
  const root = document.getElementById("viewRoot");
  clear(root);
  try {
    await meta.fn(root, { navigate, refreshHeader, state, showToast });
  } catch (err) {
    const p = document.createElement("div");
    p.className = "panel";
    p.textContent = `Failed to load view: ${err.message}`;
    root.appendChild(p);
  }
}

function initTheme() {
  const saved = localStorage.getItem("atlas_theme") || "light";
  document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("themeToggle").addEventListener("click", () => {
    const curr = document.documentElement.getAttribute("data-theme") || "light";
    const next = curr === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("atlas_theme", next);
  });
}

for (const btn of document.querySelectorAll(".nav-btn")) {
  btn.addEventListener("click", () => navigate(btn.dataset.view));
}

initTheme();
refreshHeader();
navigate("launcher");
