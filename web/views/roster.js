import { api, el } from "/dom.js";

export async function renderRoster(root) {
  const agents = await api("/api/v1/agents");
  const grid = el("div", { class: "grid-2" });
  for (const agent of agents) {
    const tools = (agent.allowed_tools || []).map((t) => el("span", { class: "pill", text: t }));
    grid.appendChild(
      el("div", { class: "panel stack" }, [
        el("div", { class: "row", style: "justify-content: space-between;" }, [
          el("h2", { text: agent.display_name, style: "margin:0;" }),
          el("span", { class: `pill ${agent.risk_ceiling === "exec_local" ? "warn" : "accent"}`, text: agent.risk_ceiling }),
        ]),
        el("div", { class: "muted", text: agent.role }),
        el("p", { text: agent.summary, style: "margin:0;" }),
        el("div", { class: "row" }, tools),
      ])
    );
  }
  root.appendChild(grid);
}
