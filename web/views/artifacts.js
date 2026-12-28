import { api, clear, el } from "/dom.js";

export async function renderArtifacts(root) {
  const items = await api("/api/v1/artifacts");
  const viewer = el("div", { class: "stack" });

  function showItem(item) {
    clear(viewer);
    const dlLink = el("a", {
      class: "btn-secondary",
      href: `/api/v1/artifacts/${encodeURIComponent(item.artifact_id)}/download`,
      text: "Download",
    });
    viewer.appendChild(
      el("div", { class: "panel stack" }, [
        el("div", { class: "row", style: "justify-content: space-between;" }, [
          el("h2", { text: item.name, style: "margin:0;" }),
          dlLink,
        ]),
        el("div", { class: "row" }, [
          el("span", { class: "pill accent", text: item.kind }),
          el("span", { class: "pill", text: `${item.size_bytes} bytes` }),
          el("span", { class: "pill", text: item.agent_id || "system" }),
        ]),
        el("pre", { class: "mono-pre", text: item.content }),
      ])
    );
  }

  const rows = items.map((a) =>
    el("tr", {}, [
      el("td", {}, [el("button", { class: "btn-secondary", type: "button", text: a.name, onclick: () => showItem(a) })]),
      el("td", { text: a.kind }),
      el("td", { text: a.agent_id || "system" }),
      el("td", { text: `${a.size_bytes} B` }),
      el("td", { text: a.created_at }),
    ])
  );

  root.appendChild(
    el("div", { class: "panel" }, [
      el("h2", { text: "Generated Artifacts" }),
      items.length
        ? el("div", { class: "table-wrap" }, [
            el("table", {}, [
              el("thead", {}, [el("tr", {}, [el("th", { text: "Name" }), el("th", { text: "Kind" }), el("th", { text: "Agent" }), el("th", { text: "Size" }), el("th", { text: "Created" })])]),
              el("tbody", {}, rows),
            ]),
          ])
        : el("p", { class: "muted", text: "No artifacts generated yet." }),
    ])
  );
  root.appendChild(viewer);
  if (items[0]) showItem(items[0]);
}
