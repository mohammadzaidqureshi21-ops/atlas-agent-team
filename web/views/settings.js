import { api, el } from "/dom.js";

export async function renderSettings(root) {
  const [settings, providers] = await Promise.all([
    api("/api/v1/settings"),
    api("/api/v1/providers"),
  ]);

  root.appendChild(
    el("div", { class: "panel stack" }, [
      el("h2", { text: "Provider Status (Environment Variables Only)" }),
      el("p", { class: "muted", text: "No API keys are required for local deterministic mode. Configure keys via environment variables only — never paste secrets into chat or UI." }),
      el("div", { class: "table-wrap" }, [
        el("table", {}, [
          el("thead", {}, [el("tr", {}, [el("th", { text: "Provider" }), el("th", { text: "Status" }), el("th", { text: "Default Model" }), el("th", { text: "Source" }), el("th", { text: "Hint" })])]),
          el("tbody", {}, providers.map((p) => el("tr", {}, [
            el("td", { text: p.provider }),
            el("td", {}, [el("span", { class: `pill ${p.configured ? "ok" : "warn"}`, text: p.configured ? "Ready" : "Not configured" })]),
            el("td", { text: p.model }),
            el("td", { text: p.source || "-" }),
            el("td", { text: p.hint || "-" }),
          ]))),
        ]),
      ]),
    ])
  );

  const pairs = [
    ["Application Name", settings.app_name],
    ["Default Engine", settings.default_engine],
    ["Default Provider", settings.default_provider],
    ["Default Autonomy", settings.default_autonomy],
    ["Strict Provider Mode", String(settings.strict_provider)],
    ["Bind Address", `${settings.host}:${settings.port}`],
    ["Loopback Only", String(settings.is_loopback)],
    ["Workspace Directory", settings.workspace_dir],
  ];
  root.appendChild(
    el("div", { class: "panel" }, [
      el("h2", { text: "Runtime Policy" }),
      ...pairs.map(([k, v]) => el("div", { class: "kv" }, [el("span", { class: "muted", text: k }), el("span", { text: v })])),
    ])
  );
}
