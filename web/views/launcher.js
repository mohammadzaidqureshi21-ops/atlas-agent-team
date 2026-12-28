import { api, clear, el } from "/dom.js";

export async function renderLauncher(root, { navigate, refreshHeader, showToast }) {
  const inputEl = el("textarea", {
    id: "missionInput",
    placeholder: "Describe any task in English, Hindi, or Hinglish… e.g. 'Audit workspace security and draft a summary'",
  });
  const modeEl = el("select", { id: "missionMode" }, [
    el("option", { value: "team", text: "Team Execution (DAG)" }),
    el("option", { value: "plan", text: "Plan Blueprint (read-only)" }),
    el("option", { value: "grill", text: "Clarifying Interview (read-only)" }),
    el("option", { value: "goal", text: "Goal Loop (QA-gated)" }),
  ]);
  const engineEl = el("select", { id: "missionEngine" }, [
    el("option", { value: "auto", text: "Auto (live if configured, else local)" }),
    el("option", { value: "local-deterministic", text: "Local deterministic (no API key)" }),
    el("option", { value: "live-llm", text: "Live LLM (strict)" }),
  ]);
  const autonomyEl = el("select", { id: "missionAutonomy" }, [
    el("option", { value: "standard", text: "Standard (gate writes & tests)" }),
    el("option", { value: "read-only", text: "Read-only (gate all mutations)" }),
    el("option", { value: "trusted-workspace", text: "Trusted workspace (gate tests/external)" }),
  ]);

  const resultBox = el("div", { class: "stack" });

  const launchBtn = el("button", {
    class: "btn-primary",
    type: "submit",
    text: "Run Mission",
  });

  async function runMissionSubmit(ev) {
      if (ev) ev.preventDefault();
      const text = inputEl.value.trim();
      if (!text) {
        showToast("Enter a mission request first.");
        return;
      }
      launchBtn.disabled = true;
      launchBtn.textContent = "Running…";
      clear(resultBox);
      try {
        const res = await api("/api/v1/missions", {
          method: "POST",
          body: {
            input: text,
            mode: modeEl.value,
            engine: engineEl.value,
            autonomy: autonomyEl.value,
          },
        });
        await refreshHeader();
        showToast(`Run ${res.run_id} finished (${res.status}).`);
        const metaRow = el("div", { class: "row" }, [
          el("span", { class: `pill ${res.status === "completed" ? "ok" : "warn"}`, text: `status: ${res.status}` }),
          el("span", { class: "pill accent", text: `engine: ${res.execution_engine}` }),
          el("span", { class: "pill", text: `provider: ${res.provider}` }),
          el("span", { class: "pill", text: `input: ${res.input_language} -> output: ${res.output_language}` }),
        ]);
        const openDagBtn = el("button", {
          class: "btn-secondary",
          type: "button",
          text: "Inspect DAG & Steps",
          onclick: () => navigate("dag", { runId: res.run_id }),
        });
        const firstArtifact = (res.artifacts || []).find((a) => a.name === "mission-summary.md") || (res.artifacts || [])[0];
        const card = el("div", { class: "panel stack" }, [
          el("div", { class: "row", style: "justify-content: space-between;" }, [
            el("h2", { text: `Run Result: ${res.run_id}` }),
            openDagBtn,
          ]),
          metaRow,
          el("p", { text: res.summary }),
          firstArtifact ? el("pre", { class: "mono-pre", text: firstArtifact.content }) : null,
          res.limitations && res.limitations.length
            ? el("div", { class: "muted", text: `Limitations: ${res.limitations.join(" | ")}` })
            : null,
        ]);
        resultBox.appendChild(card);
      } catch (err) {
        resultBox.appendChild(el("div", { class: "panel" }, [
          el("strong", { text: "Mission failed: " }),
          el("span", { text: err.message }),
        ]));
      } finally {
        launchBtn.disabled = false;
        launchBtn.textContent = "Run Mission";
      }
  }

  const routeBtn = el("button", {
    class: "btn-secondary",
    type: "button",
    text: "Preview Routing",
    onclick: async () => {
      const text = inputEl.value.trim();
      if (!text) return showToast("Enter a request to preview routing.");
      clear(resultBox);
      const data = await api("/api/v1/agents/route", { method: "POST", body: { input: text } });
      const rows = (data.scores || []).map((s) =>
        el("tr", {}, [
          el("td", { text: s.display_name }),
          el("td", { text: String(s.score) }),
          el("td", { text: s.rationale }),
        ])
      );
      resultBox.appendChild(
        el("div", { class: "panel stack" }, [
          el("h2", { text: `Routing Preview (Detected: ${data.intake.input_language})` }),
          el("p", { class: "muted", text: `Normalized intent text: ${data.intake.normalized_text}` }),
          el("div", { class: "table-wrap" }, [
            el("table", {}, [
              el("thead", {}, [el("tr", {}, [el("th", { text: "Agent" }), el("th", { text: "Score" }), el("th", { text: "Rationale" })])]),
              el("tbody", {}, rows),
            ]),
          ]),
        ])
      );
    },
  });

  const form = el("form", { class: "panel stack", onsubmit: runMissionSubmit }, [
    el("div", {}, [el("label", { for: "missionInput", text: "Request" }), inputEl]),
    el("div", { class: "grid-3" }, [
      el("div", {}, [el("label", { for: "missionMode", text: "Workflow Mode" }), modeEl]),
      el("div", {}, [el("label", { for: "missionEngine", text: "Execution Engine" }), engineEl]),
      el("div", {}, [el("label", { for: "missionAutonomy", text: "Autonomy Policy" }), autonomyEl]),
    ]),
    el("div", { class: "row" }, [launchBtn, routeBtn]),
  ]);

  root.appendChild(form);
  root.appendChild(resultBox);
}
