import { api, el } from "/dom.js";

export async function renderApprovals(root, { navigate, refreshHeader, showToast }) {
  const pending = await api("/api/v1/approvals");
  if (!pending.length) {
    root.appendChild(
      el("div", { class: "panel" }, [
        el("h2", { text: "No Pending Approvals" }),
        el("p", { class: "muted", text: "All gated write, test execution, and external actions appear here before running." }),
      ])
    );
    return;
  }

  for (const item of pending) {
    const noteEl = el("input", { placeholder: "Optional approval note or denial reason" });
    const card = el("div", { class: "panel stack" }, [
      el("div", { class: "row", style: "justify-content: space-between;" }, [
        el("h2", { text: `${item.tool_name} (${item.approval_id})`, style: "margin:0;" }),
        el("span", { class: "pill warn", text: item.risk_tier }),
      ]),
      el("div", { class: "muted", text: `Agent: ${item.agent_id} — ${item.reason}` }),
      el("pre", { class: "mono-pre", text: JSON.stringify(item.args_preview, null, 2) }),
      noteEl,
      el("div", { class: "row" }, [
        el("button", {
          class: "btn-primary",
          type: "button",
          text: "Approve",
          onclick: async () => {
            await api(`/api/v1/approvals/${encodeURIComponent(item.approval_id)}/decide`, {
              method: "POST",
              body: { decision: "approve", note: noteEl.value.trim() },
            });
            showToast(`Approved ${item.approval_id}`);
            await refreshHeader();
            await navigate("approvals");
          },
        }),
        el("button", {
          class: "btn-danger",
          type: "button",
          text: "Deny",
          onclick: async () => {
            await api(`/api/v1/approvals/${encodeURIComponent(item.approval_id)}/decide`, {
              method: "POST",
              body: { decision: "deny", reason: noteEl.value.trim() || "Denied by operator" },
            });
            showToast(`Denied ${item.approval_id}`);
            await refreshHeader();
            await navigate("approvals");
          },
        }),
      ]),
    ]);
    root.appendChild(card);
  }
}
