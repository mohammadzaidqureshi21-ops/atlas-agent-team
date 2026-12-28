import { api, clear, el, svgEl } from "/dom.js";

function buildDagSvg(steps) {
  const width = Math.max(620, steps.length * 165 + 40);
  const svg = svgEl("svg", {
    viewBox: `0 0 ${width} 120`,
    width: String(width),
    height: "120",
    role: "img",
    "aria-label": "Execution step flow",
  });
  steps.forEach((step, idx) => {
    const x = 20 + idx * 160;
    const fill = step.status === "completed" ? "#e8f7ee" : step.status === "failed" ? "#fdecec" : "#e8eefc";
    const stroke = step.status === "completed" ? "#15803d" : step.status === "failed" ? "#b91c1c" : "#1d4ed8";
    svg.appendChild(svgEl("rect", { x: String(x), y: "26", width: "136", height: "64", rx: "8", fill, stroke, "stroke-width": "1.5" }));
    svg.appendChild(svgEl("text", { x: String(x + 68), y: "52", "text-anchor": "middle", "font-size": "11", "font-weight": "600", fill: "#161b22" }, step.agent_id));
    svg.appendChild(svgEl("text", { x: String(x + 68), y: "72", "text-anchor": "middle", "font-size": "10", fill: "#525f73" }, `${step.status} · ${step.duration_ms}ms`));
    if (idx < steps.length - 1) {
      svg.appendChild(svgEl("line", { x1: String(x + 136), y1: "58", x2: String(x + 160), y2: "58", stroke: "#64748b", "stroke-width": "1.5" }));
    }
  });
  return svg;
}

export async function renderDagBoard(root, { state, showToast }) {
  const runs = await api("/api/v1/runs");
  const detailBox = el("div", { class: "stack" });

  async function loadRun(runId) {
    state.selectedRunId = runId;
    clear(detailBox);
    const data = await api(`/api/v1/runs/${encodeURIComponent(runId)}`);
    const steps = data.steps || [];
    const controls = el("div", { class: "row" }, [
      el("button", {
        class: "btn-secondary",
        type: "button",
        text: "Retry Run",
        onclick: async () => {
          await api(`/api/v1/runs/${encodeURIComponent(runId)}/retry`, { method: "POST" });
          showToast(`Retried ${runId}`);
          await loadRun(runId);
        },
      }),
      el("button", {
        class: "btn-danger",
        type: "button",
        text: "Cancel Run",
        onclick: async () => {
          await api(`/api/v1/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" });
          showToast(`Cancelled ${runId}`);
          await loadRun(runId);
        },
      }),
    ]);

    const stepRows = steps.map((s) =>
      el("tr", {}, [
        el("td", { text: s.agent_id }),
        el("td", { text: s.task_id || "-" }),
        el("td", {}, [el("span", { class: `pill ${s.status === "completed" ? "ok" : "warn"}`, text: s.status })]),
        el("td", { text: (s.output_payload && s.output_payload.summary) || "-" }),
        el("td", { text: `${s.duration_ms} ms` }),
      ])
    );

    detailBox.appendChild(
      el("div", { class: "panel stack" }, [
        el("div", { class: "row", style: "justify-content: space-between;" }, [
          el("h2", { text: `Run ${data.run_id}`, style: "margin:0;" }),
          controls,
        ]),
        el("div", { class: "row" }, [
          el("span", { class: `pill ${data.status === "completed" ? "ok" : "warn"}`, text: data.status }),
          el("span", { class: "pill accent", text: data.execution_engine }),
          el("span", { class: "pill", text: `mode: ${data.mode}` }),
          el("span", { class: "pill", text: `cycles: ${data.current_cycle}/${data.max_cycles}` }),
        ]),
        el("p", { text: data.summary, style: "margin:0;" }),
        steps.length ? el("div", { class: "dag-svg-wrap" }, [buildDagSvg(steps)]) : el("div", { class: "muted", text: "Preview run (no specialist step nodes)." }),
        steps.length
          ? el("div", { class: "table-wrap" }, [
              el("table", {}, [
                el("thead", {}, [el("tr", {}, [el("th", { text: "Agent" }), el("th", { text: "Task" }), el("th", { text: "Status" }), el("th", { text: "Summary" }), el("th", { text: "Time" })])]),
                el("tbody", {}, stepRows),
              ]),
            ])
          : null,
      ])
    );
  }

  const runListRows = runs.map((r) =>
    el("tr", {}, [
      el("td", {}, [el("button", { class: "btn-secondary", type: "button", text: r.run_id, onclick: () => loadRun(r.run_id) })]),
      el("td", { text: r.mode }),
      el("td", {}, [el("span", { class: `pill ${r.status === "completed" ? "ok" : "warn"}`, text: r.status })]),
      el("td", { text: r.execution_engine }),
      el("td", { text: r.input_language }),
      el("td", { text: r.summary.slice(0, 80) }),
    ])
  );

  root.appendChild(
    el("div", { class: "panel" }, [
      el("h2", { text: "Recent Runs" }),
      runs.length
        ? el("div", { class: "table-wrap" }, [
            el("table", {}, [
              el("thead", {}, [el("tr", {}, [el("th", { text: "Run ID" }), el("th", { text: "Mode" }), el("th", { text: "Status" }), el("th", { text: "Engine" }), el("th", { text: "Lang" }), el("th", { text: "Summary" })])]),
              el("tbody", {}, runListRows),
            ]),
          ])
        : el("p", { class: "muted", text: "No missions have been executed yet. Launch one from the Launcher tab." }),
    ])
  );
  root.appendChild(detailBox);

  const initialId = state.selectedRunId || (runs[0] && runs[0].run_id);
  if (initialId) await loadRun(initialId);
}
