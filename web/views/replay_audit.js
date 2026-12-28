import { api, el } from "/dom.js";

export async function renderReplayAudit(root, { showToast } = {}) {
  const [verify, logs] = await Promise.all([
    api("/api/v1/audit/verify"),
    api("/api/v1/audit?limit=100"),
  ]);

  const statusPill = el("span", {
    class: `pill ${verify.ok ? "ok" : "danger"}`,
    text: verify.ok ? "VERIFIED" : "TAMPERED",
  });
  const summaryLine = el("div", {
    class: "muted",
    text: `Checked ${verify.checked_count} entries · Head sequence: ${verify.expected_head_seq}`,
  });
  const verifyBtn = el("button", {
    class: "btn-secondary",
    type: "button",
    text: "Verify Chain",
    onclick: async () => {
      verifyBtn.disabled = true;
      try {
        const fresh = await api("/api/v1/audit/verify");
        statusPill.className = `pill ${fresh.ok ? "ok" : "danger"}`;
        statusPill.textContent = fresh.ok ? "VERIFIED" : "TAMPERED";
        summaryLine.textContent = `Checked ${fresh.checked_count} entries · Head sequence: ${fresh.expected_head_seq}`;
        if (showToast) showToast(fresh.ok ? "Audit hash chain verified intact." : `Audit tamper detected: ${fresh.reason || ""}`);
      } finally {
        verifyBtn.disabled = false;
      }
    },
  });

  root.appendChild(
    el("div", { class: "panel stack" }, [
      el("div", { class: "row", style: "justify-content: space-between;" }, [
        el("h2", { text: "Audit Hash Chain Integrity", style: "margin:0;" }),
        el("div", { class: "row" }, [statusPill, verifyBtn]),
      ]),
      summaryLine,
      verify.reason ? el("div", { class: "muted", text: `Reason: ${verify.reason}` }) : null,
    ])
  );

  root.appendChild(
    el("div", { class: "panel" }, [
      el("h2", { text: "Recent Audit Entries" }),
      logs.length
        ? el("div", { class: "table-wrap" }, [
            el("table", {}, [
              el("thead", {}, [el("tr", {}, [el("th", { text: "Seq" }), el("th", { text: "Actor" }), el("th", { text: "Action" }), el("th", { text: "Target" }), el("th", { text: "Hash" })])]),
              el("tbody", {}, logs.map((l) => el("tr", {}, [
                el("td", { text: String(l.seq) }),
                el("td", { text: l.actor }),
                el("td", { text: l.action }),
                el("td", { text: l.target }),
                el("td", { text: l.row_hash.slice(0, 12) + "…" }),
              ]))),
            ]),
          ])
        : el("p", { class: "muted", text: "No audit entries recorded yet." }),
    ])
  );
}
