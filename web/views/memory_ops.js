import { api, clear, el } from "/dom.js";

export async function renderMemoryOps(root, { navigate, showToast }) {
  const [memories, sops, goals, schedules] = await Promise.all([
    api("/api/v1/memory"),
    api("/api/v1/sops"),
    api("/api/v1/goals"),
    api("/api/v1/schedules"),
  ]);

  const memTitle = el("input", { placeholder: "Memory title" });
  const memContent = el("textarea", { placeholder: "Content to store persistently…" });
  const memSearch = el("input", { placeholder: "Search persistent memory…" });
  const searchOut = el("div", { class: "stack" });

  root.appendChild(
    el("div", { class: "grid-2" }, [
      el("div", { class: "panel stack" }, [
        el("h2", { text: "Add Memory" }),
        memTitle,
        memContent,
        el("button", {
          class: "btn-primary",
          type: "button",
          text: "Save Memory",
          onclick: async () => {
            if (!memTitle.value.trim() || !memContent.value.trim()) return showToast("Title and content required.");
            await api("/api/v1/memory", {
              method: "POST",
              body: { title: memTitle.value.trim(), content: memContent.value.trim(), tags: ["ui"] },
            });
            showToast("Memory saved.");
            await navigate("memory");
          },
        }),
      ]),
      el("div", { class: "panel stack" }, [
        el("h2", { text: "Search Memory" }),
        el("div", { class: "row" }, [
          memSearch,
          el("button", {
            class: "btn-secondary",
            type: "button",
            text: "Search",
            onclick: async () => {
              const q = memSearch.value.trim();
              if (!q) return;
              clear(searchOut);
              const hits = await api(`/api/v1/memory/search?q=${encodeURIComponent(q)}`);
              if (!hits.length) searchOut.appendChild(el("div", { class: "muted", text: "No matches." }));
              for (const h of hits) {
                searchOut.appendChild(el("div", { class: "kv" }, [
                  el("strong", { text: h.title }),
                  el("span", { class: "muted", text: h.snippet }),
                ]));
              }
            },
          }),
        ]),
        searchOut,
        el("hr", { class: "divider" }),
        el("div", { class: "muted", text: `${memories.length} memories · ${sops.length} SOPs · ${goals.length} goals · ${schedules.length} record-only schedules` }),
      ]),
    ])
  );

  root.appendChild(
    el("div", { class: "panel" }, [
      el("h2", { text: "Stored Memories" }),
      memories.length
        ? el("div", { class: "table-wrap" }, [
            el("table", {}, [
              el("thead", {}, [el("tr", {}, [el("th", { text: "Title" }), el("th", { text: "Tags" }), el("th", { text: "Content" })])]),
              el("tbody", {}, memories.map((m) => el("tr", {}, [
                el("td", { text: m.title }),
                el("td", { text: (m.tags || []).join(", ") }),
                el("td", { text: m.content.slice(0, 120) }),
              ]))),
            ]),
          ])
        : el("p", { class: "muted", text: "No memories stored yet." }),
    ])
  );

  const gTitle = el("input", { placeholder: "New goal title" });
  root.appendChild(
    el("div", { class: "panel stack" }, [
      el("h2", { text: "Goals" }),
      el("div", { class: "row" }, [
        gTitle,
        el("button", {
          class: "btn-secondary",
          type: "button",
          text: "Add Goal",
          onclick: async () => {
            if (!gTitle.value.trim()) return;
            await api("/api/v1/goals", { method: "POST", body: { title: gTitle.value.trim() } });
            showToast("Goal added.");
            await navigate("memory");
          },
        }),
      ]),
      goals.length
        ? el("div", { class: "stack" }, goals.map((g) => el("div", { class: "kv" }, [
            el("span", { text: g.title }),
            el("span", { class: "pill ok", text: g.status }),
          ])))
        : el("p", { class: "muted", text: "No goals recorded yet." }),
    ])
  );
}
