"""Master-detail Graphical AI Provider Vault for AZEROX (Tkinter), themed by active AZEROX theme."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import Any

from azerox.config.models import AzeroxConfig, ProviderConfig
from azerox.config.secrets import CUSTOM_PROVIDER_PRESETS, SecretVault, mask_secret
from azerox.config.settings import save_config
from azerox.providers.registry import build_registry
from azerox.ui.terminal import UI_THEMES

CLOUD_PROVIDERS: tuple[tuple[str, str, str], ...] = (
    ("openai", "OpenAI", "OPENAI_API_KEY"),
    ("anthropic", "Anthropic Claude", "ANTHROPIC_API_KEY"),
    ("gemini", "Google Gemini", "GOOGLE_API_KEY"),
    ("openrouter", "OpenRouter", "OPENROUTER_API_KEY"),
    ("openai_compatible", "OpenAI-Compatible", "OPENAI_COMPATIBLE_API_KEY"),
)

PAID_PROVIDER_IDS: frozenset[str] = frozenset(
    {"openai", "anthropic", "deepseek", "mistral", "xai", "together", "perplexity", "fireworks"}
)
FREE_PROVIDER_IDS: frozenset[str] = frozenset({"gemini", "openrouter", "groq", "cerebras", "nvidia"})

_GROUPS: tuple[tuple[str, str], ...] = (
    ("paid", "Paid cloud APIs"),
    ("free", "Free-tier cloud APIs"),
    ("custom", "Custom endpoints"),
    ("local", "Local models"),
)

_PROVIDER_CATALOG: tuple[dict[str, Any], ...] = (
    {"id": "openai", "name": "OpenAI", "g": "paid", "ic": "◎", "host": "api.openai.com", "desc": "GPT models for general reasoning, coding and tool use.", "model": "gpt-4o-mini", "url": "https://api.openai.com/v1", "ph": "sk-…", "env": "OPENAI_API_KEY"},
    {"id": "anthropic", "name": "Anthropic Claude", "g": "paid", "ic": "✳", "host": "api.anthropic.com", "desc": "Claude models for coding, analysis and long-context work.", "model": "claude-3-5-sonnet-latest", "url": "https://api.anthropic.com", "ph": "sk-ant-…", "env": "ANTHROPIC_API_KEY"},
    {"id": "deepseek", "name": "DeepSeek", "g": "paid", "ic": "DS", "host": "api.deepseek.com", "desc": "Cost-conscious models for coding and reasoning.", "model": "deepseek-chat", "url": "https://api.deepseek.com/v1", "ph": "Paste API key", "env": "DEEPSEEK_API_KEY"},
    {"id": "mistral", "name": "Mistral AI", "g": "paid", "ic": "M", "host": "api.mistral.ai", "desc": "Fast multilingual and code-capable cloud models.", "model": "mistral-small-latest", "url": "https://api.mistral.ai/v1", "ph": "Paste API key", "env": "MISTRAL_API_KEY"},
    {"id": "xai", "name": "xAI", "g": "paid", "ic": "x", "host": "api.x.ai", "desc": "Grok models through the xAI API.", "model": "grok-2-latest", "url": "https://api.x.ai/v1", "ph": "Paste API key", "env": "XAI_API_KEY"},
    {"id": "together", "name": "Together AI", "g": "paid", "ic": "T", "host": "api.together.xyz", "desc": "Hosted open models with a broad model catalogue.", "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo", "url": "https://api.together.xyz/v1", "ph": "Paste API key", "env": "TOGETHER_API_KEY"},
    {"id": "gemini", "name": "Google Gemini", "g": "free", "ic": "G", "host": "Google AI API", "desc": "Gemini models. Free quotas depend on your account and region.", "model": "gemini-2.5-flash", "url": "https://generativelanguage.googleapis.com/v1beta", "ph": "Paste API key", "env": "GOOGLE_API_KEY"},
    {"id": "openrouter", "name": "OpenRouter", "g": "free", "ic": "OR", "host": "Multi-provider gateway", "desc": "One API for many models, including selected free routes.", "model": "openrouter/auto", "url": "https://openrouter.ai/api/v1", "ph": "Paste API key", "env": "OPENROUTER_API_KEY"},
    {"id": "groq", "name": "Groq", "g": "free", "ic": "Gr", "host": "Fast inference API", "desc": "Very fast inference with account-specific rate limits.", "model": "openai/gpt-oss-20b", "url": "https://api.groq.com/openai/v1", "ph": "Paste API key", "env": "GROQ_API_KEY"},
    {"id": "cerebras", "name": "Cerebras", "g": "free", "ic": "C", "host": "Inference API", "desc": "Fast hosted inference. Check current model access and quota.", "model": "llama-3.3-70b", "url": "https://api.cerebras.ai/v1", "ph": "Paste API key", "env": "CEREBRAS_API_KEY"},
    {"id": "nvidia", "name": "NVIDIA API Catalog", "g": "free", "ic": "N", "host": "Hosted model API", "desc": "NVIDIA-hosted models, subject to current terms.", "model": "meta/llama-3.1-70b-instruct", "url": "https://integrate.api.nvidia.com/v1", "ph": "Paste API key", "env": "NVIDIA_API_KEY"},
    {"id": "openai_compatible", "name": "OpenAI-Compatible", "g": "custom", "ic": "↔", "host": "Custom endpoint", "desc": "Connect a compatible server, gateway or self-hosted inference endpoint.", "model": "local-model", "url": "http://127.0.0.1:8000/v1", "ph": "Paste API key", "env": "OPENAI_COMPATIBLE_API_KEY", "editUrl": True, "custom": True},
    {"id": "ollama", "name": "Ollama Local", "g": "local", "ic": "⌘", "host": "127.0.0.1:11434", "desc": "Run installed Ollama models privately on your machine. No API key required.", "model": "qwen3:4b", "url": "http://127.0.0.1:11434", "env": "", "models": ["qwen3:4b", "llama3.2", "deepseek-r1:8b", "mistral"]},
)


def classify_provider_tier(prov_id: str, config: AzeroxConfig | None = None) -> str:
    """Classify a provider into PAID, FREE, CUSTOM, or LOCAL."""
    pid = prov_id.strip().lower()
    if pid == "ollama":
        return "LOCAL"
    if config is not None:
        pcfg = config.providers.get(pid)
        if pcfg and pcfg.base_url and any(h in pcfg.base_url.lower() for h in ("127.0.0.1", "localhost", "0.0.0.0")):
            return "CUSTOM"
    if pid in FREE_PROVIDER_IDS:
        return "FREE"
    if pid in PAID_PROVIDER_IDS:
        return "PAID"
    return "CUSTOM"


def _provider_status_text(vault: SecretVault, provider: str, env_var: str) -> tuple[str, str]:
    """Return (status_label, color_hex) for a cloud provider."""
    records = vault._load_all()
    if provider in records and records[provider].secret:
        masked = mask_secret(records[provider].secret)
        if records[provider].last_test_ok is True:
            return f"Saved in vault ({masked}) • tested OK", "#5ed3b0"
        if records[provider].last_test_ok is False:
            return f"Saved in vault ({masked}) • test failed", "#ff8798"
        return f"Saved in vault ({masked}) • not tested", "#e9bf6c"
    if env_var:
        env_val = os.environ.get(env_var)
        if env_val and env_val.strip():
            return f"Loaded from {env_var} ({mask_secret(env_val)})", "#5ed3b0"
    return "Not configured", "#8b97ae"


def launch_key_setup_gui(
    config: AzeroxConfig,
    vault: SecretVault,
    config_dir: Path | None = None,
) -> bool:
    """Open the master-detail AI Provider Vault window styled with AZEROX's active theme."""
    try:
        import tkinter as tk
        from tkinter import messagebox, ttk
    except Exception as exc:  # pragma: no cover - depends on OS packages
        raise RuntimeError(f"Tkinter GUI is unavailable: {exc}") from exc

    try:
        root = tk.Tk()
    except tk.TclError as exc:  # pragma: no cover - depends on DISPLAY/WAYLAND
        raise RuntimeError(
            "Cannot open GUI window (no display server). Use '/keys add <provider>' in terminal."
        ) from exc

    changed = False
    theme = UI_THEMES.get(config.theme, UI_THEMES["crimson"])
    accent = theme["primary"]
    accent_soft = theme["accent"]
    deep = theme["deep"]
    border = theme["border"]

    bg = "#0d1117"
    surface = "#141a24"
    raised = "#1b2332"
    line = "#242d3e"
    line2 = "#34415a"
    fg = "#e9edf5"
    muted = "#8b97ae"
    ok_fg = "#5ed3b0"
    gold_fg = "#e9bf6c"
    danger_fg = "#ff8798"

    root.title("AZEROX · AI Provider Vault")
    root.configure(bg=bg)
    root.geometry("1080x760")
    root.minsize(860, 620)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure(
        "Azerox.TCombobox",
        fieldbackground=bg,
        background=raised,
        foreground=fg,
        arrowcolor=fg,
    )

    btn_opts: dict[str, Any] = {
        "bg": raised,
        "fg": fg,
        "activebackground": "#253045",
        "activeforeground": fg,
        "relief": tk.FLAT,
        "padx": 12,
        "pady": 6,
        "cursor": "hand2",
        "font": ("Sans", 9),
    }
    primary_btn_opts: dict[str, Any] = {
        "bg": accent,
        "fg": "#ffffff",
        "activebackground": deep,
        "activeforeground": "#ffffff",
        "relief": tk.FLAT,
        "padx": 14,
        "pady": 6,
        "cursor": "hand2",
        "font": ("Sans", 9, "bold"),
    }

    # Build live provider catalog state
    providers_list: list[dict[str, Any]] = []
    for base in _PROVIDER_CATALOG:
        item = dict(base)
        pcfg = config.providers.get(item["id"])
        if pcfg:
            if pcfg.default_model:
                item["model"] = pcfg.default_model
            if pcfg.base_url:
                item["url"] = pcfg.base_url
        if "models" in item:
            item["models"] = list(item["models"])
            if item["model"] not in item["models"]:
                item["models"].insert(0, item["model"])
        providers_list.append(item)

    known_ids = {p["id"] for p in providers_list} | {"auto"}
    for extra_id in sorted(config.providers.keys()):
        if extra_id not in known_ids:
            pc = config.providers[extra_id]
            preset_meta = CUSTOM_PROVIDER_PRESETS.get(extra_id, {})
            url = pc.base_url or preset_meta.get("base_url", "https://")
            providers_list.append(
                {
                    "id": extra_id,
                    "name": preset_meta.get("label", extra_id),
                    "g": classify_provider_tier(extra_id, config).lower(),
                    "ic": extra_id[:2].upper(),
                    "host": url.replace("https://", "").replace("http://", "").split("/")[0] or "custom",
                    "desc": "User-added custom endpoint.",
                    "model": pc.default_model or preset_meta.get("default_model", "default-model"),
                    "url": url,
                    "ph": "API key (optional)",
                    "env": preset_meta.get("env_var", f"{extra_id.upper()}_API_KEY"),
                    "editUrl": True,
                    "custom": True,
                    "added": True,
                }
            )

    state: dict[str, Any] = {
        "filter": "all",
        "sel": config.default_provider if any(p["id"] == config.default_provider for p in providers_list) else "ollama",
        "active_id": config.default_provider,
        "active_model": config.default_model,
        "test_state": {},  # prov_id -> (ok: bool | None, msg: str)
    }

    # Initialize test_state from vault records
    for pid, rec in vault._load_all().items():
        if rec.last_test_ok is not None:
            state["test_state"][pid] = (rec.last_test_ok, rec.last_status_msg or "")

    def _get_prov(pid: str) -> dict[str, Any] | None:
        return next((p for p in providers_list if p["id"] == pid), None)

    def _is_key_saved(p: dict[str, Any]) -> bool:
        if p["g"] == "local":
            return True
        status_txt, _ = _provider_status_text(vault, p["id"], p.get("env", ""))
        return status_txt != "Not configured"

    # Outer app frame
    app = tk.Frame(root, bg=bg, padx=24, pady=20)
    app.pack(fill=tk.BOTH, expand=True)

    # Header
    top = tk.Frame(app, bg=bg)
    top.pack(fill=tk.X, pady=(0, 16))

    brand_left = tk.Frame(top, bg=bg)
    brand_left.pack(side=tk.LEFT)
    tk.Label(brand_left, text="A", bg=accent, fg="#ffffff", font=("Sans", 15, "bold"), width=3, pady=6).pack(
        side=tk.LEFT, padx=(0, 12)
    )
    btxt = tk.Frame(brand_left, bg=bg)
    btxt.pack(side=tk.LEFT)
    tk.Label(btxt, text="AI Provider Vault", font=("Sans", 15, "bold"), bg=bg, fg=fg).pack(anchor="w")
    tk.Label(
        btxt,
        text=f"Manage cloud APIs, custom endpoints and local models  ·  Theme: {theme['label']}",
        font=("Sans", 9),
        bg=bg,
        fg=muted,
    ).pack(anchor="w")

    pills = tk.Frame(top, bg=bg)
    pills.pack(side=tk.RIGHT)
    n_sources_var = tk.StringVar(value="0 sources")
    n_saved_var = tk.StringVar(value="0 keys saved")
    for var_or_str in (n_sources_var, n_saved_var, "Local encrypted vault"):
        kw = {"textvariable": var_or_str} if isinstance(var_or_str, tk.StringVar) else {"text": var_or_str}
        tk.Label(
            pills,
            font=("Sans", 8),
            bg=surface,
            fg=muted,
            padx=10,
            pady=4,
            highlightbackground=line,
            highlightthickness=1,
            **kw,
        ).pack(side=tk.LEFT, padx=(6, 0))

    # Active provider bar
    active_bar = tk.Frame(app, bg=surface, padx=18, pady=14, highlightbackground=border, highlightthickness=1)
    active_bar.pack(fill=tk.X, pady=(0, 16))
    active_bar.columnconfigure(1, weight=1)
    active_bar.columnconfigure(2, weight=1)

    a_info = tk.Frame(active_bar, bg=surface)
    a_info.grid(row=0, column=0, rowspan=2, sticky="w", padx=(0, 18))
    tk.Label(a_info, text="Active provider", font=("Sans", 11, "bold"), bg=surface, fg=fg).pack(anchor="w")
    a_status_var = tk.StringVar(value="")
    tk.Label(a_info, textvariable=a_status_var, font=("Sans", 9), bg=surface, fg=accent_soft).pack(anchor="w", pady=(2, 0))

    tk.Label(active_bar, text="Provider", font=("Sans", 8), bg=surface, fg=muted).grid(row=0, column=1, sticky="w")
    tk.Label(active_bar, text="Model ID", font=("Sans", 8), bg=surface, fg=muted).grid(row=0, column=2, sticky="w", padx=(12, 0))

    a_prov_var = tk.StringVar(value=state["active_id"])
    a_model_var = tk.StringVar(value=state["active_model"])
    a_prov_combo = ttk.Combobox(active_bar, textvariable=a_prov_var, state="readonly", style="Azerox.TCombobox")
    a_prov_combo.grid(row=1, column=1, sticky="ew", pady=(3, 0))
    a_model_entry = tk.Entry(
        active_bar, textvariable=a_model_var, bg=bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 10)
    )
    a_model_entry.grid(row=1, column=2, sticky="ew", ipady=5, padx=(12, 12), pady=(3, 0))

    def _on_active_combo(_event: Any = None) -> None:
        pid = a_prov_var.get().strip().lower()
        if pid == "auto":
            a_model_var.set("auto")
            return
        p = _get_prov(pid)
        if p:
            a_model_var.set(p["model"])

    a_prov_combo.bind("<<ComboboxSelected>>", _on_active_combo)

    def _save_active(pid_override: str | None = None, model_override: str | None = None) -> None:
        nonlocal changed
        target = (pid_override or a_prov_var.get()).strip().lower()
        chosen_model = (model_override or a_model_var.get()).strip()
        if target == "auto":
            chosen_model = chosen_model or "auto"
        elif not chosen_model:
            p = _get_prov(target)
            chosen_model = p["model"] if p else "default-model"
        if any(ch.isspace() for ch in chosen_model):
            messagebox.showwarning("Invalid Model ID", "Model ID cannot contain spaces.", parent=root)
            return
        if target != "auto":
            if target not in config.providers:
                p = _get_prov(target)
                config.providers[target] = ProviderConfig(
                    enabled=True, base_url=p["url"] if p else None, default_model=chosen_model
                )
            else:
                config.providers[target].enabled = True
                config.providers[target].default_model = chosen_model
            p = _get_prov(target)
            if p:
                p["model"] = chosen_model
        config.default_provider = target
        config.default_model = chosen_model
        save_config(config, config_dir=config_dir)
        changed = True
        state["active_id"] = target
        state["active_model"] = chosen_model
        a_prov_var.set(target)
        a_model_var.set(chosen_model)
        _render_chrome()
        _render_list()
        _render_detail()

    tk.Button(active_bar, text="Save active provider", command=_save_active, **primary_btn_opts).grid(
        row=1, column=3, sticky="e", pady=(3, 0)
    )

    # Master-detail main container
    main_area = tk.Frame(app, bg=bg)
    main_area.pack(fill=tk.BOTH, expand=True)
    main_area.columnconfigure(0, minsize=330, weight=0)
    main_area.columnconfigure(1, weight=1)
    main_area.rowconfigure(0, weight=1)

    # Left Sidebar
    sidebar = tk.Frame(main_area, bg=surface, padx=12, pady=12, highlightbackground=line, highlightthickness=1)
    sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 16))

    search_var = tk.StringVar()
    tk.Label(sidebar, text="Search providers", font=("Sans", 8), bg=surface, fg=muted).pack(anchor="w")
    search_entry = tk.Entry(
        sidebar, textvariable=search_var, bg=bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Sans", 9)
    )
    search_entry.pack(fill=tk.X, ipady=5, pady=(2, 8))

    tabs_bar = tk.Frame(sidebar, bg=bg, padx=3, pady=3, highlightbackground=line, highlightthickness=1)
    tabs_bar.pack(fill=tk.X, pady=(0, 8))
    tab_btns: dict[str, tk.Button] = {}

    def _set_filter(fval: str) -> None:
        state["filter"] = fval
        for k, b in tab_btns.items():
            b.config(bg=raised if k == fval else bg, fg=fg if k == fval else muted)
        _render_list()

    for idx, (fkey, flabel) in enumerate((("all", "All"), ("paid", "Paid"), ("free", "Free"), ("custom", "Custom"), ("local", "Local"))):
        tabs_bar.columnconfigure(idx, weight=1)
        b = tk.Button(
            tabs_bar,
            text=flabel,
            command=lambda fk=fkey: _set_filter(fk),
            bg=raised if fkey == "all" else bg,
            fg=fg if fkey == "all" else muted,
            activebackground=raised,
            activeforeground=fg,
            relief=tk.FLAT,
            pady=3,
            cursor="hand2",
            font=("Sans", 8, "bold"),
        )
        b.grid(row=0, column=idx, sticky="ew", padx=1)
        tab_btns[fkey] = b

    # Scrollable list inside sidebar
    list_wrap = tk.Frame(sidebar, bg=surface)
    list_wrap.pack(fill=tk.BOTH, expand=True)
    list_canvas = tk.Canvas(list_wrap, bg=surface, highlightthickness=0)
    list_scroll = ttk.Scrollbar(list_wrap, orient="vertical", command=list_canvas.yview)
    rows_frame = tk.Frame(list_canvas, bg=surface)
    rows_frame.bind("<Configure>", lambda _e: list_canvas.configure(scrollregion=list_canvas.bbox("all")))
    list_win = list_canvas.create_window((0, 0), window=rows_frame, anchor="nw")
    list_canvas.bind("<Configure>", lambda e: list_canvas.itemconfigure(list_win, width=e.width))
    list_canvas.configure(yscrollcommand=list_scroll.set)
    list_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    list_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    # Right Detail Panel
    detail_panel = tk.Frame(main_area, bg=surface, padx=22, pady=20, highlightbackground=line, highlightthickness=1)
    detail_panel.grid(row=0, column=1, sticky="nsew")

    def _render_chrome() -> None:
        n_sources_var.set(f"{len(providers_list)} sources")
        saved_cnt = sum(1 for p in providers_list if p["g"] != "local" and _is_key_saved(p))
        n_saved_var.set(f"{saved_cnt} keys saved")
        a_prov_combo.configure(values=["auto"] + [p["id"] for p in providers_list])
        a_prov_var.set(state["active_id"])
        a_model_var.set(state["active_model"])
        cur_p = _get_prov(state["active_id"])
        disp_name = "Auto (Best per task)" if state["active_id"] == "auto" else (cur_p["name"] if cur_p else state["active_id"])
        a_status_var.set(f"Currently {disp_name} · {state['active_model']}")

    def _select_provider(pid: str) -> None:
        state["sel"] = pid
        _render_list()
        _render_detail()

    def _render_list() -> None:
        for child in rows_frame.winfo_children():
            child.destroy()
        q = search_var.get().strip().lower()
        filt = state["filter"]
        shown = 0
        for grp_key, grp_label in _GROUPS:
            if filt != "all" and filt != grp_key:
                continue
            items = [
                p
                for p in providers_list
                if p["g"] == grp_key and (not q or q in f"{p['name']} {p['id']} {p['host']}".lower())
            ]
            if not items:
                continue
            shown += len(items)
            ghdr = tk.Frame(rows_frame, bg=surface)
            ghdr.pack(fill=tk.X, pady=(10, 4))
            tk.Label(ghdr, text=grp_label, font=("Sans", 8, "bold"), bg=surface, fg=muted).pack(side=tk.LEFT)
            tk.Label(ghdr, text=str(len(items)), font=("Sans", 8), bg=surface, fg=muted).pack(side=tk.RIGHT)

            for p in items:
                pid = p["id"]
                is_sel = pid == state["sel"]
                is_act = pid == state["active_id"]
                row_bg = raised if is_sel else surface
                row = tk.Frame(
                    rows_frame,
                    bg=row_bg,
                    padx=8,
                    pady=7,
                    highlightbackground=accent if is_sel else row_bg,
                    highlightthickness=1,
                    cursor="hand2",
                )
                row.pack(fill=tk.X, pady=2)

                ic_lbl = tk.Label(row, text=p["ic"], bg="#242f47", fg="#dfe5ff", font=("Sans", 10, "bold"), width=3, pady=4)
                ic_lbl.pack(side=tk.LEFT, padx=(0, 10))

                txt_col = tk.Frame(row, bg=row_bg)
                txt_col.pack(side=tk.LEFT, fill=tk.X, expand=True)
                n_lbl = tk.Label(txt_col, text=p["name"], font=("Sans", 9, "bold"), bg=row_bg, fg=fg, anchor="w")
                n_lbl.pack(fill=tk.X)
                h_lbl = tk.Label(txt_col, text=p["host"], font=("Sans", 8), bg=row_bg, fg=muted, anchor="w")
                h_lbl.pack(fill=tk.X)

                # Indicators: [active], [test], ready dot
                ind_col = tk.Frame(row, bg=row_bg)
                ind_col.pack(side=tk.RIGHT)
                if is_act:
                    tk.Label(
                        ind_col, text="Active", font=("Sans", 7, "bold"), bg="#242f47", fg=accent_soft, padx=6, pady=2
                    ).pack(side=tk.LEFT, padx=(2, 0))
                t_info = state["test_state"].get(pid)
                if t_info is not None:
                    t_ok, _ = t_info
                    tk.Label(
                        ind_col,
                        text="Test OK" if t_ok else "Test Fail",
                        font=("Sans", 7, "bold"),
                        bg="#102c30" if t_ok else "#2e1620",
                        fg=ok_fg if t_ok else danger_fg,
                        padx=6,
                        pady=2,
                    ).pack(side=tk.LEFT, padx=(4, 0))
                elif _is_key_saved(p):
                    tk.Label(ind_col, text="●", font=("Sans", 9), bg=row_bg, fg=ok_fg).pack(side=tk.LEFT, padx=(4, 0))

                for w in (row, ic_lbl, txt_col, n_lbl, h_lbl, ind_col):
                    w.bind("<Button-1>", lambda _e, target_id=pid: _select_provider(target_id))

        if shown == 0:
            tk.Label(rows_frame, text="No sources match your search.", font=("Sans", 9), bg=surface, fg=muted, pady=24).pack()

    search_var.trace_add("write", lambda *_args: _render_list())

    def _render_detail() -> None:
        for child in detail_panel.winfo_children():
            child.destroy()

        p = _get_prov(state["sel"])
        if p is None:
            return
        pid = p["id"]
        is_local = p["g"] == "local"
        is_act = pid == state["active_id"]
        saved = _is_key_saved(p)

        # Detail header + [Active] + [Test] + [Key] indicator tags
        d_head = tk.Frame(detail_panel, bg=surface)
        d_head.pack(fill=tk.X)
        tk.Label(d_head, text=p["ic"], bg="#242f47", fg="#dfe5ff", font=("Sans", 13, "bold"), width=4, pady=8).pack(
            side=tk.LEFT, padx=(0, 12)
        )
        d_title = tk.Frame(d_head, bg=surface)
        d_title.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(d_title, text=p["name"], font=("Sans", 14, "bold"), bg=surface, fg=fg).pack(anchor="w")
        tk.Label(d_title, text=f"{pid} · {p['host']}", font=("Sans", 9), bg=surface, fg=muted).pack(anchor="w")

        tags_box = tk.Frame(d_head, bg=surface)
        tags_box.pack(side=tk.RIGHT)
        if is_act:
            tk.Label(
                tags_box, text="[Active]", font=("Sans", 8, "bold"), bg="#242f47", fg=accent_soft, padx=8, pady=3
            ).pack(side=tk.LEFT, padx=(4, 0))

        t_info = state["test_state"].get(pid)
        if t_info is not None:
            t_ok, _ = t_info
            tk.Label(
                tags_box,
                text="[Test: OK]" if t_ok else "[Test: Failed]",
                font=("Sans", 8, "bold"),
                bg="#102c30" if t_ok else "#2e1620",
                fg=ok_fg if t_ok else danger_fg,
                padx=8,
                pady=3,
            ).pack(side=tk.LEFT, padx=(4, 0))
        else:
            tk.Label(
                tags_box, text="[Test: Untested]", font=("Sans", 8), bg=raised, fg=muted, padx=8, pady=3
            ).pack(side=tk.LEFT, padx=(4, 0))

        tk.Label(
            tags_box,
            text="Local runtime" if is_local else ("Key saved" if saved else "No key"),
            font=("Sans", 8, "bold"),
            bg="#102c30" if saved else raised,
            fg=ok_fg if saved else muted,
            padx=8,
            pady=3,
        ).pack(side=tk.LEFT, padx=(4, 0))

        tk.Label(detail_panel, text=p["desc"], font=("Sans", 9), bg=surface, fg=muted, wraplength=600, justify=tk.LEFT).pack(
            anchor="w", pady=(14, 16)
        )

        # Form
        form = tk.Frame(detail_panel, bg=surface)
        form.pack(fill=tk.X)
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)

        key_var = tk.StringVar()
        if not is_local:
            lbl = "API key (optional if your endpoint allows it)" if p.get("custom") else "API key"
            tk.Label(form, text=lbl, font=("Sans", 8), bg=surface, fg=muted).grid(row=0, column=0, columnspan=2, sticky="w")
            krow = tk.Frame(form, bg=surface)
            krow.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(3, 12))
            kentry = tk.Entry(
                krow, textvariable=key_var, show="•", bg=bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 10)
            )
            kentry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 6))
            rev_state = {"show": False}

            def _toggle_key() -> None:
                rev_state["show"] = not rev_state["show"]
                if rev_state["show"] and not key_var.get():
                    existing = vault.get_key(pid) or (os.environ.get(p.get("env", "")) if p.get("env") else None)
                    if existing:
                        key_var.set(existing)
                kentry.config(show="" if rev_state["show"] else "•")
                rev_btn.config(text="Hide" if rev_state["show"] else "Show")

            rev_btn = tk.Button(krow, text="Show", command=_toggle_key, **btn_opts)
            rev_btn.pack(side=tk.LEFT)

        tk.Label(form, text="Installed model" if is_local else "Model (all available or auto)", font=("Sans", 8), bg=surface, fg=muted).grid(
            row=2, column=0, sticky="w"
        )
        tk.Label(form, text="Runtime URL" if is_local else "Base URL", font=("Sans", 8), bg=surface, fg=muted).grid(
            row=2, column=1, sticky="w", padx=(12, 0)
        )

        fmodel_var = tk.StringVar(value=p["model"])
        furl_var = tk.StringVar(value=p["url"])

        if is_local:
            fmodel_widget = ttk.Combobox(
                form, textvariable=fmodel_var, values=p.get("models", [p["model"]]), style="Azerox.TCombobox"
            )
            fmodel_widget.grid(row=3, column=0, sticky="ew", pady=(3, 0))
        else:
            cloud_models = list(dict.fromkeys(["auto", p["model"], *p.get("models", [])]))
            fmodel_widget = ttk.Combobox(
                form, textvariable=fmodel_var, values=cloud_models, style="Azerox.TCombobox"
            )
            fmodel_widget.grid(row=3, column=0, sticky="ew", pady=(3, 0))

        furl_entry = tk.Entry(
            form,
            textvariable=furl_var,
            bg=bg if p.get("editUrl") else "#10151e",
            fg=fg if p.get("editUrl") else muted,
            readonlybackground="#10151e",
            state="normal" if p.get("editUrl") else "readonly",
            insertbackground=fg,
            relief=tk.FLAT,
            font=("Monospace", 10),
        )
        furl_entry.grid(row=3, column=1, sticky="ew", ipady=6, padx=(12, 0), pady=(3, 0))

        # Status line
        initial_status, initial_color = _provider_status_text(vault, pid, p.get("env", ""))
        if is_local:
            initial_status, initial_color = f"Local runtime at {p['url']} (no key required)", ok_fg
        status_var = tk.StringVar(value=p.get("status_msg") or initial_status)
        status_lbl = tk.Label(detail_panel, textvariable=status_var, font=("Sans", 9), bg=surface, fg=initial_color)

        def _save_provider_key() -> None:
            nonlocal changed
            sec = key_var.get().strip()
            new_m = fmodel_var.get().strip() or p["model"]
            new_u = furl_var.get().strip() or p["url"]
            if p.get("editUrl") and not new_u.startswith(("http://", "https://")):
                messagebox.showwarning("Invalid URL", "Base URL must start with http:// or https://", parent=root)
                return
            p["model"] = new_m
            p["url"] = new_u
            if pid not in config.providers:
                config.providers[pid] = ProviderConfig(enabled=True, base_url=new_u, default_model=new_m)
            else:
                config.providers[pid].enabled = True
                config.providers[pid].base_url = new_u
                config.providers[pid].default_model = new_m
            if sec:
                vault.set_key(pid, sec)
                key_var.set("")
            elif not p.get("custom"):
                messagebox.showwarning("Empty Key", f"Please enter an API key for {p['name']} first.", parent=root)
                return
            save_config(config, config_dir=config_dir)
            changed = True
            p["status_msg"] = "Key saved — all models for this provider are accessible."
            _render_chrome()
            _render_list()
            _render_detail()

        def _run_test(*, refresh_models: bool = False) -> None:
            status_lbl.config(fg=gold_fg)
            status_var.set("Testing connection..." if not is_local else "Checking local runtime...")

            def _worker() -> None:
                discovered_models: list[str] = []
                try:
                    reg = build_registry(config, vault)
                    prov = reg.get(pid)
                    if prov is None:
                        ok, msg, lat = False, "Provider disabled", None
                    else:
                        h = asyncio.run(prov.health_check())
                        ok, msg, lat = h.healthy, h.message, h.latency_ms
                        if not is_local:
                            vault.record_test_result(pid, ok, msg)
                        if ok and refresh_models:
                            discovered_models = [m.id for m in asyncio.run(prov.list_models())]
                except Exception as exc:
                    ok, msg, lat = False, str(exc), None

                def _upd() -> None:
                    if not root.winfo_exists():
                        return
                    state["test_state"][pid] = (ok, msg)
                    if ok:
                        lat_txt = f" ({lat} ms)" if lat is not None else ""
                        p["status_msg"] = f"Connected OK{lat_txt}"
                        if discovered_models:
                            p["models"] = discovered_models
                            if p["model"] not in discovered_models:
                                p["model"] = discovered_models[0]
                    else:
                        p["status_msg"] = f"Test failed: {(msg or 'Connection error')[:72]}"
                    _render_list()
                    _render_detail()

                root.after(0, _upd)

            threading.Thread(target=_worker, daemon=True).start()

        def _remove_provider_or_key() -> None:
            nonlocal changed
            if p.get("added"):
                if not messagebox.askyesno("Remove source?", f"Remove custom source '{p['name']}'?", parent=root):
                    return
                vault.remove_key(pid)
                config.providers.pop(pid, None)
                save_config(config, config_dir=config_dir)
                providers_list.remove(p)
                if state["active_id"] == pid:
                    state["active_id"] = "ollama"
                    state["active_model"] = "qwen3:4b"
                state["sel"] = "ollama"
                changed = True
                _render_chrome()
                _render_list()
                _render_detail()
                return

            if not messagebox.askyesno("Remove saved key?", f"Remove stored API key for {p['name']}?", parent=root):
                return
            if vault.remove_key(pid):
                state["test_state"].pop(pid, None)
                p["status_msg"] = "Key removed from vault."
                changed = True
                _render_chrome()
                _render_list()
                _render_detail()

        # Action bar
        d_actions = tk.Frame(detail_panel, bg=surface, pady=14)
        d_actions.pack(fill=tk.X, pady=(16, 0))
        tk.Button(
            d_actions,
            text="Use local model" if is_local else "Use as active",
            command=lambda: _save_active(pid, fmodel_var.get().strip()),
            **primary_btn_opts,
        ).pack(side=tk.LEFT, padx=(0, 8))

        if not is_local:
            tk.Button(d_actions, text="Save key", command=_save_provider_key, **btn_opts).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            d_actions,
            text="Check runtime" if is_local else "Test",
            command=lambda: _run_test(refresh_models=False),
            **btn_opts,
        ).pack(side=tk.LEFT, padx=(0, 8))

        if is_local:
            tk.Button(
                d_actions, text="Refresh models", command=lambda: _run_test(refresh_models=True), **btn_opts
            ).pack(side=tk.LEFT)
        else:
            tk.Button(
                d_actions, text="Refresh models", command=lambda: _run_test(refresh_models=True), **btn_opts
            ).pack(side=tk.LEFT, padx=(0, 8))
            tk.Button(
                d_actions,
                text="Remove source" if p.get("added") else "Remove key",
                command=_remove_provider_or_key,
                bg=surface,
                fg=danger_fg,
                activebackground="#2e1620",
                activeforeground=danger_fg,
                relief=tk.FLAT,
                padx=10,
                pady=6,
                cursor="hand2",
                font=("Sans", 9),
            ).pack(side=tk.RIGHT)

        status_lbl.pack(anchor="w", pady=(4, 0))

    # Add custom source modal
    def _open_add_modal() -> None:
        win = tk.Toplevel(root)
        win.title("Add custom source")
        win.configure(bg=surface, padx=20, pady=18)
        win.transient(root)
        win.grab_set()
        win.geometry("460x360")

        tk.Label(win, text="Add custom source", font=("Sans", 13, "bold"), bg=surface, fg=fg).pack(anchor="w")
        tk.Label(win, text="Create a provider for an endpoint that is not listed.", font=("Sans", 9), bg=surface, fg=muted).pack(
            anchor="w", pady=(2, 12)
        )

        f = tk.Frame(win, bg=surface)
        f.pack(fill=tk.BOTH, expand=True)
        f.columnconfigure(0, weight=1)
        f.columnconfigure(1, weight=1)

        n_name, n_id, n_url, n_model, n_key = (
            tk.StringVar(),
            tk.StringVar(),
            tk.StringVar(value="https://"),
            tk.StringVar(),
            tk.StringVar(),
        )

        for row_idx, (l1, v1, l2, v2) in enumerate(
            (("Display name", n_name, "Source ID", n_id), ("Model ID (optional, default: auto)", n_model, "API key (optional)", n_key))
        ):
            tk.Label(f, text=l1, font=("Sans", 8), bg=surface, fg=muted).grid(row=row_idx * 2, column=0, sticky="w")
            tk.Label(f, text=l2, font=("Sans", 8), bg=surface, fg=muted).grid(row=row_idx * 2, column=1, sticky="w", padx=(10, 0))
            tk.Entry(f, textvariable=v1, bg=bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Sans", 9)).grid(
                row=row_idx * 2 + 1, column=0, sticky="ew", ipady=5, pady=(2, 8)
            )
            tk.Entry(
                f,
                textvariable=v2,
                show="•" if "key" in l2.lower() else "",
                bg=bg,
                fg=fg,
                insertbackground=fg,
                relief=tk.FLAT,
                font=("Monospace", 9),
            ).grid(row=row_idx * 2 + 1, column=1, sticky="ew", ipady=5, padx=(10, 0), pady=(2, 8))

        tk.Label(f, text="Base URL", font=("Sans", 8), bg=surface, fg=muted).grid(row=4, column=0, columnspan=2, sticky="w")
        tk.Entry(f, textvariable=n_url, bg=bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 9)).grid(
            row=5, column=0, columnspan=2, sticky="ew", ipady=5, pady=(2, 12)
        )

        def _submit_add() -> None:
            nonlocal changed
            dname = n_name.get().strip()
            sid = n_id.get().strip().lower().replace(" ", "_")
            surl = n_url.get().strip()
            smodel = n_model.get().strip() or "auto"
            skey = n_key.get().strip()
            if not dname or not sid or not surl.startswith(("http://", "https://")):
                messagebox.showwarning("Invalid Source", "Fill in Display name, Source ID, and http(s) Base URL.", parent=win)
                return
            if _get_prov(sid) is not None:
                messagebox.showwarning("Duplicate ID", f"Source ID '{sid}' already exists.", parent=win)
                return
            config.providers[sid] = ProviderConfig(enabled=True, base_url=surl, default_model=smodel)
            if skey:
                vault.set_key(sid, skey)
            save_config(config, config_dir=config_dir)
            changed = True
            providers_list.insert(
                next((i for i, x in enumerate(providers_list) if x["g"] == "local"), len(providers_list)),
                {
                    "id": sid,
                    "name": dname,
                    "g": "custom",
                    "ic": dname[:2].upper(),
                    "host": surl.replace("https://", "").replace("http://", "").split("/")[0],
                    "desc": "User-added custom endpoint.",
                    "model": smodel,
                    "url": surl,
                    "ph": "API key (optional)",
                    "env": f"{sid.upper()}_API_KEY",
                    "editUrl": True,
                    "custom": True,
                    "added": True,
                },
            )
            win.destroy()
            _set_filter("all")
            search_var.set("")
            state["sel"] = sid
            _render_chrome()
            _render_list()
            _render_detail()

        m_btns = tk.Frame(win, bg=surface)
        m_btns.pack(fill=tk.X, pady=(6, 0))
        tk.Button(m_btns, text="Add source", command=_submit_add, **primary_btn_opts).pack(side=tk.RIGHT)
        tk.Button(m_btns, text="Cancel", command=win.destroy, **btn_opts).pack(side=tk.RIGHT, padx=(0, 8))

    tk.Button(
        sidebar,
        text="+ Add custom source",
        command=_open_add_modal,
        bg=surface,
        fg=muted,
        activebackground=raised,
        activeforeground=fg,
        relief=tk.FLAT,
        pady=7,
        cursor="hand2",
        font=("Sans", 9),
        highlightbackground=line2,
        highlightthickness=1,
    ).pack(fill=tk.X, pady=(8, 0))

    # Footer
    foot = tk.Frame(app, bg=bg)
    foot.pack(fill=tk.X, pady=(14, 0))
    tk.Label(
        foot,
        text="Keys are encrypted locally in ~/.config/azerox/vault.enc (0600 permissions).",
        font=("Sans", 8),
        bg=bg,
        fg=muted,
    ).pack(side=tk.LEFT)
    tk.Button(foot, text="Done", command=root.destroy, **btn_opts).pack(side=tk.RIGHT)

    _render_chrome()
    _render_list()
    _render_detail()
    root.mainloop()
    return changed
