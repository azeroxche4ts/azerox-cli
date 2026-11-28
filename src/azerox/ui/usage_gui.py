"""Graphical AI Usage & Token Inspector Center for AZEROX (Tkinter), themed by active AZEROX theme."""

from __future__ import annotations

import asyncio
import concurrent.futures
import csv
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from azerox.config.models import AzeroxConfig
from azerox.tasks.persistence import StateStore
from azerox.ui.key_gui import classify_provider_tier
from azerox.ui.terminal import UI_THEMES


def _run_async(coro: Any) -> Any:
    """Run an async StateStore coroutine safely even when an event loop is active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _since_iso_for(period: str) -> str | None:
    now = datetime.now(timezone.utc)
    if period == "today":
        return now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    if period == "week":
        return (now - timedelta(days=7)).isoformat()
    if period == "month":
        return (now - timedelta(days=30)).isoformat()
    return None


def launch_usage_tokens_gui(
    config: AzeroxConfig,
    store: StateStore,
    session_id: str,
    *,
    initial_tab: str = "usage",
    workspace: Path | None = None,
    workspace_brief: str = "",
    history_messages: list[Any] | None = None,
) -> None:
    """Open the graphical AI Usage & Token Inspector window styled with AZEROX's active theme."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"Tkinter GUI is unavailable: {exc}") from exc

    try:
        root = tk.Tk()
    except tk.TclError as exc:  # pragma: no cover
        raise RuntimeError("Cannot open GUI window (no display server). Use '/usage all' or '/tokens current' in terminal.") from exc

    theme = UI_THEMES.get(config.theme, UI_THEMES["crimson"])
    accent = theme["primary"]
    accent_soft = theme["accent"]
    deep = theme["deep"]
    border = theme["border"]

    bg = "#0d1117"
    surface = "#141a24"
    raised = "#1b2332"
    line = "#242d3e"
    fg = "#e9edf5"
    muted = "#8b97ae"
    ok_fg = "#5ed3b0"
    gold_fg = "#e9bf6c"
    danger_fg = "#ff8798"

    root.title("AZEROX · Usage & Token Inspector")
    root.configure(bg=bg)
    root.geometry("1060x780")
    root.minsize(840, 620)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure("Azerox.Treeview", background=bg, foreground=fg, fieldbackground=bg, rowheight=26, borderwidth=0)
    style.configure("Azerox.Treeview.Heading", background=raised, foreground=accent_soft, font=("Sans", 9, "bold"))
    style.map("Azerox.Treeview", background=[("selected", deep)], foreground=[("selected", "#ffffff")])

    btn_opts: dict[str, Any] = {
        "bg": raised,
        "fg": fg,
        "activebackground": "#253045",
        "activeforeground": fg,
        "relief": tk.FLAT,
        "padx": 11,
        "pady": 5,
        "cursor": "hand2",
        "font": ("Sans", 9),
    }
    primary_btn_opts: dict[str, Any] = {
        "bg": accent,
        "fg": "#ffffff",
        "activebackground": deep,
        "activeforeground": "#ffffff",
        "relief": tk.FLAT,
        "padx": 12,
        "pady": 5,
        "cursor": "hand2",
        "font": ("Sans", 9, "bold"),
    }

    app = tk.Frame(root, bg=bg, padx=22, pady=18)
    app.pack(fill=tk.BOTH, expand=True)

    # Header
    top = tk.Frame(app, bg=bg)
    top.pack(fill=tk.X, pady=(0, 14))
    tk.Label(top, text="A", bg=accent, fg="#ffffff", font=("Sans", 15, "bold"), width=3, pady=6).pack(
        side=tk.LEFT, padx=(0, 12)
    )
    title_col = tk.Frame(top, bg=bg)
    title_col.pack(side=tk.LEFT)
    tk.Label(title_col, text="AI Usage & Token Inspector", font=("Sans", 15, "bold"), bg=bg, fg=fg).pack(anchor="w")
    tk.Label(
        title_col,
        text=f"Unified SQLite ledger  ·  Session: {session_id}  ·  Theme: {theme['label']}",
        font=("Sans", 9),
        bg=bg,
        fg=muted,
    ).pack(anchor="w")

    # Top-level switcher: /usage vs /tokens
    nav_wrap = tk.Frame(top, bg=surface, padx=4, pady=4, highlightbackground=line, highlightthickness=1)
    nav_wrap.pack(side=tk.RIGHT)
    tab_state = {"active": initial_tab if initial_tab in ("usage", "tokens") else "usage", "period": "all"}
    nav_btns: dict[str, tk.Button] = {}

    usage_frame = tk.Frame(app, bg=bg)
    tokens_frame = tk.Frame(app, bg=bg)

    def _switch_tab(name: str) -> None:
        tab_state["active"] = name
        for k, b in nav_btns.items():
            b.config(bg=accent if k == name else surface, fg="#ffffff" if k == name else muted)
        if name == "usage":
            tokens_frame.pack_forget()
            usage_frame.pack(fill=tk.BOTH, expand=True)
            _load_usage()
        else:
            usage_frame.pack_forget()
            tokens_frame.pack(fill=tk.BOTH, expand=True)
            _load_tokens()

    for tkey, tlabel in (("usage", "/usage  Dashboard"), ("tokens", "/tokens  Inspector")):
        b = tk.Button(
            nav_wrap,
            text=tlabel,
            command=lambda k=tkey: _switch_tab(k),
            relief=tk.FLAT,
            padx=12,
            pady=5,
            cursor="hand2",
            font=("Sans", 9, "bold"),
        )
        b.pack(side=tk.LEFT, padx=2)
        nav_btns[tkey] = b

    # ==================== /usage TAB ====================
    u_bar = tk.Frame(usage_frame, bg=bg)
    u_bar.pack(fill=tk.X, pady=(0, 12))
    period_btns: dict[str, tk.Button] = {}

    def _set_period(p: str) -> None:
        tab_state["period"] = p
        for k, b in period_btns.items():
            b.config(bg=deep if k == p else surface, fg="#ffffff" if k == p else muted)
        _load_usage()

    p_wrap = tk.Frame(u_bar, bg=surface, padx=3, pady=3, highlightbackground=line, highlightthickness=1)
    p_wrap.pack(side=tk.LEFT)
    for pk, pl in (("today", "Today"), ("week", "7 Days"), ("month", "30 Days"), ("all", "All Time")):
        pb = tk.Button(
            p_wrap,
            text=pl,
            command=lambda k=pk: _set_period(k),
            bg=deep if pk == "all" else surface,
            fg="#ffffff" if pk == "all" else muted,
            relief=tk.FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
            font=("Sans", 9),
        )
        pb.pack(side=tk.LEFT, padx=1)
        period_btns[pk] = pb

    def _export_usage(fmt: str) -> None:
        records = _run_async(store.list_usage_history(limit=2000, since_iso=_since_iso_for(tab_state["period"])))
        default_dir = str(workspace) if workspace else str(Path.home())
        path = filedialog.asksaveasfilename(
            parent=root,
            initialdir=default_dir,
            initialfile=f"azerox_usage.{fmt}",
            defaultextension=f".{fmt}",
        )
        if not path:
            return
        if fmt == "csv":
            buf = io.StringIO()
            writer = csv.DictWriter(
                buf,
                fieldnames=[
                    "id",
                    "created_at",
                    "session_id",
                    "task_id",
                    "agent_role",
                    "provider",
                    "model",
                    "prompt_tokens",
                    "completion_tokens",
                    "cost_usd",
                    "status",
                    "category",
                    "is_estimated",
                ],
            )
            writer.writeheader()
            for r in records:
                writer.writerow({k: r.get(k) for k in writer.fieldnames})
            Path(path).write_text(buf.getvalue(), encoding="utf-8")
        else:
            Path(path).write_text(json.dumps(records, indent=2), encoding="utf-8")
        messagebox.showinfo("Exported", f"Exported {len(records)} records to {path}", parent=root)

    def _reset_session_usage() -> None:
        if not messagebox.askyesno("Reset Session Usage?", f"Clear usage records for session {session_id}?", parent=root):
            return
        _run_async(store.reset_usage(session_id))
        _load_usage()

    tk.Button(u_bar, text="Export JSON", command=lambda: _export_usage("json"), **btn_opts).pack(side=tk.RIGHT, padx=(6, 0))
    tk.Button(u_bar, text="Export CSV", command=lambda: _export_usage("csv"), **btn_opts).pack(side=tk.RIGHT, padx=(6, 0))
    tk.Button(u_bar, text="Reset Session", command=_reset_session_usage, **btn_opts).pack(side=tk.RIGHT, padx=(6, 0))
    tk.Button(u_bar, text="Refresh", command=lambda: _load_usage(), **primary_btn_opts).pack(side=tk.RIGHT)

    # KPI Cards
    u_kpis = tk.Frame(usage_frame, bg=bg)
    u_kpis.pack(fill=tk.X, pady=(0, 12))
    for i in range(4):
        u_kpis.columnconfigure(i, weight=1)

    u_tot_var, u_cost_var, u_req_var, u_loc_var = tk.StringVar(value="0"), tk.StringVar(value="$0.0000"), tk.StringVar(value="0"), tk.StringVar(value="0%")
    for idx, (lbl, var, sub_lbl) in enumerate(
        (
            ("Total Tokens", u_tot_var, "Input + Output"),
            ("Estimated Cost", u_cost_var, "API usage (local = $0)"),
            ("Requests", u_req_var, "Tracked model calls"),
            ("Local Requests", u_loc_var, "Ollama share"),
        )
    ):
        card = tk.Frame(u_kpis, bg=surface, padx=14, pady=12, highlightbackground=border, highlightthickness=1)
        card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
        tk.Label(card, text=lbl, font=("Sans", 8), bg=surface, fg=muted).pack(anchor="w")
        tk.Label(card, textvariable=var, font=("Sans", 16, "bold"), bg=surface, fg=fg).pack(anchor="w", pady=(2, 2))
        tk.Label(card, text=sub_lbl, font=("Sans", 8), bg=surface, fg=accent_soft).pack(anchor="w")

    # Tables: Provider/Model + Agent + History
    u_mid = tk.Frame(usage_frame, bg=bg)
    u_mid.pack(fill=tk.BOTH, expand=True)
    u_mid.columnconfigure(0, weight=3)
    u_mid.columnconfigure(1, weight=2)
    u_mid.rowconfigure(0, weight=1)
    u_mid.rowconfigure(1, weight=1)

    p_box = tk.Frame(u_mid, bg=surface, padx=12, pady=10, highlightbackground=line, highlightthickness=1)
    p_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 8))
    tk.Label(p_box, text="Provider & Model Breakdown", font=("Sans", 10, "bold"), bg=surface, fg=fg).pack(anchor="w", pady=(0, 6))
    u_prov_tree = ttk.Treeview(
        p_box, columns=("tier", "pm", "calls", "tokens", "cost", "lat"), show="headings", style="Azerox.Treeview", height=6
    )
    for cid, ctxt, cw in (("tier", "Tier", 65), ("pm", "Provider / Model", 210), ("calls", "Calls", 55), ("tokens", "Tokens", 90), ("cost", "Est. Cost", 95), ("lat", "Latency", 70)):
        u_prov_tree.heading(cid, text=ctxt)
        u_prov_tree.column(cid, width=cw, anchor="w" if cid in ("tier", "pm") else "e")
    u_prov_tree.pack(fill=tk.BOTH, expand=True)

    a_box = tk.Frame(u_mid, bg=surface, padx=12, pady=10, highlightbackground=line, highlightthickness=1)
    a_box.grid(row=0, column=1, sticky="nsew", pady=(0, 8))
    tk.Label(a_box, text="Agent Consumption", font=("Sans", 10, "bold"), bg=surface, fg=fg).pack(anchor="w", pady=(0, 6))
    u_ag_tree = ttk.Treeview(a_box, columns=("agent", "calls", "tokens", "cost"), show="headings", style="Azerox.Treeview", height=6)
    for cid, ctxt, cw in (("agent", "Agent", 130), ("calls", "Calls", 55), ("tokens", "Tokens", 85), ("cost", "Est. Cost", 80)):
        u_ag_tree.heading(cid, text=ctxt)
        u_ag_tree.column(cid, width=cw, anchor="w" if cid == "agent" else "e")
    u_ag_tree.pack(fill=tk.BOTH, expand=True)

    h_box = tk.Frame(u_mid, bg=surface, padx=12, pady=10, highlightbackground=line, highlightthickness=1)
    h_box.grid(row=1, column=0, columnspan=2, sticky="nsew")
    tk.Label(h_box, text="Recent Request History", font=("Sans", 10, "bold"), bg=surface, fg=fg).pack(anchor="w", pady=(0, 6))
    u_hist_tree = ttk.Treeview(
        h_box, columns=("ts", "pm", "agent", "in_out", "cost", "status"), show="headings", style="Azerox.Treeview", height=6
    )
    for cid, ctxt, cw in (("ts", "Timestamp", 145), ("pm", "Provider / Model", 230), ("agent", "Agent", 120), ("in_out", "In / Out Tokens", 130), ("cost", "Cost", 85), ("status", "Status", 75)):
        u_hist_tree.heading(cid, text=ctxt)
        u_hist_tree.column(cid, width=cw, anchor="w" if cid in ("ts", "pm", "agent", "status") else "e")
    u_hist_tree.pack(fill=tk.BOTH, expand=True)

    def _load_usage() -> None:
        since_iso = _since_iso_for(tab_state["period"])
        ov = _run_async(store.get_usage_summary(None, since_iso=since_iso))
        by_ai = _run_async(store.get_usage_by_provider(None, since_iso=since_iso))
        by_ag = _run_async(store.get_usage_by_agent(None, since_iso=since_iso))
        hist = _run_async(store.list_usage_history(limit=30, since_iso=since_iso))

        u_tot_var.set(f"{ov['total_tokens']:,}")
        u_cost_var.set(f"${ov['cost_usd']:.4f}")
        u_req_var.set(str(ov["calls"]))
        u_loc_var.set(f"{ov['local_pct']}%")

        for tv in (u_prov_tree, u_ag_tree, u_hist_tree):
            for item in tv.get_children():
                tv.delete(item)

        for r in by_ai:
            tier = classify_provider_tier(r["provider"], config)
            cost_s = "$0 (local)" if r["provider"].lower() == "ollama" else f"${r['cost_usd']:.4f}"
            u_prov_tree.insert("", tk.END, values=(tier, f"{r['provider']}/{r['model']}", r["calls"], f"{r['total_tokens']:,}", cost_s, f"{r['avg_latency_ms']:.0f}ms"))
        for r in by_ag:
            u_ag_tree.insert("", tk.END, values=(r["agent_role"], r["calls"], f"{r['total_tokens']:,}", f"${r['cost_usd']:.4f}"))
        for h in hist:
            star = "*" if h.get("is_estimated") else ""
            u_hist_tree.insert(
                "",
                tk.END,
                values=(
                    str(h["created_at"])[:19],
                    f"{h['provider']}/{h['model']}",
                    h["agent_role"],
                    f"{h['prompt_tokens']}/{h['completion_tokens']}{star}",
                    f"${float(h['cost_usd']):.4f}",
                    h.get("status", "ok"),
                ),
            )

    # ==================== /tokens TAB ====================
    t_head = tk.Frame(tokens_frame, bg=bg)
    t_head.pack(fill=tk.X, pady=(0, 10))
    t_active_var = tk.StringVar(value=f"Active model: {config.default_provider}/{config.default_model}")
    tk.Label(t_head, textvariable=t_active_var, font=("Sans", 10, "bold"), bg=bg, fg=accent_soft).pack(side=tk.LEFT)
    tk.Button(t_head, text="Refresh", command=lambda: _load_tokens(), **primary_btn_opts).pack(side=tk.RIGHT)

    t_kpis = tk.Frame(tokens_frame, bg=bg)
    t_kpis.pack(fill=tk.X, pady=(0, 12))
    for i in range(4):
        t_kpis.columnconfigure(i, weight=1)
    t_in_var, t_out_var, t_tot_var, t_ctx_var = tk.StringVar(value="0"), tk.StringVar(value="0"), tk.StringVar(value="0"), tk.StringVar(value="0%")
    for idx, (lbl, var) in enumerate(
        (
            ("Input Tokens (Session)", t_in_var),
            ("Output Tokens (Session)", t_out_var),
            ("Total Processed", t_tot_var),
            ("Context Utilization", t_ctx_var),
        )
    ):
        card = tk.Frame(t_kpis, bg=surface, padx=14, pady=12, highlightbackground=border, highlightthickness=1)
        card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
        tk.Label(card, text=lbl, font=("Sans", 8), bg=surface, fg=muted).pack(anchor="w")
        tk.Label(card, textvariable=var, font=("Sans", 16, "bold"), bg=surface, fg=fg).pack(anchor="w", pady=(2, 0))

    # Context window allocation bar
    ctx_box = tk.Frame(tokens_frame, bg=surface, padx=14, pady=12, highlightbackground=line, highlightthickness=1)
    ctx_box.pack(fill=tk.X, pady=(0, 12))
    ctx_lbl_var = tk.StringVar(value="Context window: 32,768  |  Used: 0  |  Remaining: 32,768")
    tk.Label(ctx_box, text="Context Window Allocation", font=("Sans", 10, "bold"), bg=surface, fg=fg).pack(anchor="w")
    tk.Label(ctx_box, textvariable=ctx_lbl_var, font=("Sans", 9), bg=surface, fg=muted).pack(anchor="w", pady=(2, 6))
    ctx_canvas = tk.Canvas(ctx_box, height=16, bg=bg, highlightthickness=1, highlightbackground=line)
    ctx_canvas.pack(fill=tk.X)

    # Bottom 2-col: Prompt Breakdown + Live Token Estimator & Model Compare
    t_mid = tk.Frame(tokens_frame, bg=bg)
    t_mid.pack(fill=tk.BOTH, expand=True)
    t_mid.columnconfigure(0, weight=1)
    t_mid.columnconfigure(1, weight=1)
    t_mid.rowconfigure(0, weight=1)

    est_box = tk.Frame(t_mid, bg=surface, padx=14, pady=12, highlightbackground=line, highlightthickness=1)
    est_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
    tk.Label(est_box, text="Tokenization Preview & Model Compare", font=("Sans", 10, "bold"), bg=surface, fg=fg).pack(anchor="w")
    est_input = tk.Text(est_box, height=5, bg=bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 9))
    est_input.pack(fill=tk.X, pady=(6, 6))
    est_res_var = tk.StringVar(value="Paste prompt text and click Estimate.")
    tk.Label(est_box, textvariable=est_res_var, font=("Sans", 9), bg=surface, fg=ok_fg).pack(anchor="w", pady=(0, 6))

    est_tree = ttk.Treeview(est_box, columns=("prov", "model", "share"), show="headings", style="Azerox.Treeview", height=5)
    for cid, ctxt, cw in (("prov", "Provider", 110), ("model", "Default Model", 180), ("share", "Est. Share (32K)", 110)):
        est_tree.heading(cid, text=ctxt)
        est_tree.column(cid, width=cw, anchor="w" if cid != "share" else "e")
    est_tree.pack(fill=tk.BOTH, expand=True)

    def _run_estimate() -> None:
        txt = est_input.get("1.0", tk.END).strip()
        est = max(1, round(len(txt) / 4)) if txt else 0
        est_res_var.set(f"Estimated tokens: ~{est:,} ({len(txt)} chars, {len(txt.split())} words)")
        for item in est_tree.get_children():
            est_tree.delete(item)
        for pname, pcfg in sorted(config.providers.items()):
            if pcfg.enabled:
                est_tree.insert("", tk.END, values=(pname, pcfg.default_model or "-", f"{round((est / 32768) * 100, 2)}%"))

    tk.Button(est_box, text="Estimate & Compare", command=_run_estimate, **primary_btn_opts).pack(anchor="e", pady=(6, 0))

    sess_box = tk.Frame(t_mid, bg=surface, padx=14, pady=12, highlightbackground=line, highlightthickness=1)
    sess_box.grid(row=0, column=1, sticky="nsew")
    tk.Label(sess_box, text="Prompt Context & Session Request History", font=("Sans", 10, "bold"), bg=surface, fg=fg).pack(anchor="w", pady=(0, 6))
    prompt_info_var = tk.StringVar(value="")
    tk.Label(sess_box, textvariable=prompt_info_var, font=("Sans", 9), bg=surface, fg=muted, justify=tk.LEFT).pack(anchor="w", pady=(0, 8))
    t_hist_tree = ttk.Treeview(sess_box, columns=("agent", "pm", "in_t", "out_t", "tot"), show="headings", style="Azerox.Treeview", height=8)
    for cid, ctxt, cw in (("agent", "Agent", 90), ("pm", "Provider / Model", 160), ("in_t", "Input", 60), ("out_t", "Output", 60), ("tot", "Total", 65)):
        t_hist_tree.heading(cid, text=ctxt)
        t_hist_tree.column(cid, width=cw, anchor="w" if cid in ("agent", "pm") else "e")
    t_hist_tree.pack(fill=tk.BOTH, expand=True)

    def _load_tokens() -> None:
        ctx_window = 32768
        sess = _run_async(store.get_usage_summary(session_id))
        hist = _run_async(store.list_usage_history(limit=25, session_id=session_id))
        t_in_var.set(f"{sess['prompt_tokens']:,}")
        t_out_var.set(f"{sess['completion_tokens']:,}")
        t_tot_var.set(f"{sess['total_tokens']:,}")
        used = sess["total_tokens"]
        pct = min(100.0, round((used / ctx_window) * 100.0, 1)) if ctx_window else 0.0
        t_ctx_var.set(f"{pct}%")
        rem = max(0, ctx_window - used)
        ctx_lbl_var.set(f"Context window: {ctx_window:,}  |  Used: {used:,} ({pct}%)  |  Remaining: {rem:,}")

        ctx_canvas.update_idletasks()
        w = max(200, ctx_canvas.winfo_width())
        ctx_canvas.delete("all")
        fill_w = int(w * (pct / 100.0))
        bar_color = danger_fg if pct >= 85 else (gold_fg if pct >= 60 else accent)
        if fill_w > 0:
            ctx_canvas.create_rectangle(0, 0, fill_w, 16, fill=bar_color, width=0)

        ws_tok = max(1, len(workspace_brief) // 4) if workspace_brief else 40
        h_msgs = history_messages or []
        hist_tok = sum(len(getattr(m, "content", "")) for m in h_msgs) // 4
        prompt_info_var.set(f"Base prompt: ~220 sys + ~{ws_tok} workspace + ~{hist_tok} history ({len(h_msgs)} msgs)")

        for item in t_hist_tree.get_children():
            t_hist_tree.delete(item)
        for h in hist:
            t_hist_tree.insert(
                "",
                tk.END,
                values=(h["agent_role"], f"{h['provider']}/{h['model']}", h["prompt_tokens"], h["completion_tokens"], h["prompt_tokens"] + h["completion_tokens"]),
            )
        _run_estimate()

    # Footer
    foot = tk.Frame(app, bg=bg)
    foot.pack(fill=tk.X, pady=(12, 0))
    tk.Label(
        foot,
        text="Data sourced from ~/.local/share/azerox/azerox.db (usage_ledger).",
        font=("Sans", 8),
        bg=bg,
        fg=muted,
    ).pack(side=tk.LEFT)
    tk.Button(foot, text="Done / Close", command=root.destroy, **btn_opts).pack(side=tk.RIGHT)

    _switch_tab(tab_state["active"])
    root.mainloop()
