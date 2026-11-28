"""Graphical AI Provider Vault & Key Setup for AZEROX (Tkinter), themed by active AZEROX theme."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import Any

from azerox.config.models import AzeroxConfig, ProviderConfig
from azerox.config.secrets import CUSTOM_PROVIDER_PRESETS, PROVIDER_ENV_VARS, SecretVault, mask_secret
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

_PROVIDER_CATALOG: tuple[dict[str, str], ...] = (
    # Paid cloud APIs
    {"id": "openai", "name": "OpenAI", "group": "paid", "icon": "◎", "desc": "GPT models for general reasoning, coding and tool use.", "url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "env": "OPENAI_API_KEY"},
    {"id": "anthropic", "name": "Anthropic Claude", "group": "paid", "icon": "✳", "desc": "Claude models for coding, analysis and long-context work.", "url": "https://api.anthropic.com", "model": "claude-3-5-sonnet-latest", "env": "ANTHROPIC_API_KEY"},
    {"id": "deepseek", "name": "DeepSeek", "group": "paid", "icon": "DS", "desc": "Cost-conscious models for coding and reasoning.", "url": "https://api.deepseek.com/v1", "model": "deepseek-chat", "env": "DEEPSEEK_API_KEY"},
    {"id": "mistral", "name": "Mistral AI", "group": "paid", "icon": "M", "desc": "Fast multilingual and code-capable cloud models.", "url": "https://api.mistral.ai/v1", "model": "mistral-small-latest", "env": "MISTRAL_API_KEY"},
    {"id": "xai", "name": "xAI", "group": "paid", "icon": "x", "desc": "Grok models through the xAI API.", "url": "https://api.x.ai/v1", "model": "grok-2-latest", "env": "XAI_API_KEY"},
    {"id": "together", "name": "Together AI", "group": "paid", "icon": "T", "desc": "Hosted open models with a broad model catalogue.", "url": "https://api.together.xyz/v1", "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo", "env": "TOGETHER_API_KEY"},
    # Free-tier cloud APIs
    {"id": "gemini", "name": "Google Gemini", "group": "free", "icon": "G", "desc": "Gemini models; availability and free quotas depend on account and region.", "url": "https://generativelanguage.googleapis.com/v1beta", "model": "gemini-2.5-flash", "env": "GOOGLE_API_KEY"},
    {"id": "openrouter", "name": "OpenRouter", "group": "free", "icon": "OR", "desc": "One API for many models, including selected free model routes.", "url": "https://openrouter.ai/api/v1", "model": "openrouter/auto", "env": "OPENROUTER_API_KEY"},
    {"id": "groq", "name": "Groq", "group": "free", "icon": "Gr", "desc": "Very fast inference with account-specific rate limits.", "url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-20b", "env": "GROQ_API_KEY"},
    {"id": "cerebras", "name": "Cerebras", "group": "free", "icon": "C", "desc": "Fast hosted inference; check current model access and quota.", "url": "https://api.cerebras.ai/v1", "model": "llama-3.3-70b", "env": "CEREBRAS_API_KEY"},
    {"id": "nvidia", "name": "NVIDIA API Catalog", "group": "free", "icon": "N", "desc": "Access supported NVIDIA-hosted models subject to current terms.", "url": "https://integrate.api.nvidia.com/v1", "model": "meta/llama-3.1-70b-instruct", "env": "NVIDIA_API_KEY"},
    # Custom endpoints
    {"id": "openai_compatible", "name": "OpenAI-Compatible", "group": "custom", "icon": "↔", "desc": "Connect a compatible server, gateway, or self-hosted inference endpoint.", "url": "http://127.0.0.1:8000/v1", "model": "local-model", "env": "OPENAI_COMPATIBLE_API_KEY"},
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
            return f"Saved in vault ({masked}) • tested OK", "#22c55e"
        if records[provider].last_test_ok is False:
            return f"Saved in vault ({masked}) • test failed", "#ef4444"
        return f"Saved in vault ({masked}) • not tested", "#facc15"
    env_val = os.environ.get(env_var)
    if env_val and env_val.strip():
        return f"Loaded from {env_var} ({mask_secret(env_val)})", "#38bdf8"
    return "Not configured", "#9ca3af"


def launch_key_setup_gui(
    config: AzeroxConfig,
    vault: SecretVault,
    config_dir: Path | None = None,
) -> bool:
    """Open the graphical AI Provider Vault window styled with AZEROX's active theme."""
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
    primary = theme["primary"]
    accent = theme["accent"]
    deep = theme["deep"]
    border = theme["border"]

    bg = "#0b1020"
    panel_bg = "#111a2e"
    card_bg = "#151f35"
    input_bg = "#0b1325"
    fg = "#eef3ff"
    muted = "#9aa9c4"
    btn_bg = "#1a2742"
    btn_hover = "#263659"
    good_fg = "#64e4c2"
    danger_fg = "#ff788b"
    gold_fg = "#f4c56a"

    root.title("AZEROX · AI Provider Vault")
    root.configure(bg=bg)
    root.geometry("1040x820")
    root.minsize(820, 640)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure(
        "Azerox.TCombobox",
        fieldbackground=input_bg,
        background=btn_bg,
        foreground=fg,
        arrowcolor=fg,
    )

    scroll_canvas = tk.Canvas(root, bg=bg, highlightthickness=0)
    scrollbar = ttk.Scrollbar(root, orient="vertical", command=scroll_canvas.yview)
    container = tk.Frame(scroll_canvas, bg=bg, padx=24, pady=20)

    container.bind(
        "<Configure>",
        lambda _e: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all")),
    )
    canvas_window = scroll_canvas.create_window((0, 0), window=container, anchor="nw")
    scroll_canvas.bind(
        "<Configure>",
        lambda e: scroll_canvas.itemconfigure(canvas_window, width=e.width),
    )
    scroll_canvas.configure(yscrollcommand=scrollbar.set)
    scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    btn_opts: dict[str, Any] = {
        "bg": btn_bg,
        "fg": fg,
        "activebackground": btn_hover,
        "activeforeground": fg,
        "relief": tk.FLAT,
        "padx": 10,
        "pady": 5,
        "cursor": "hand2",
        "font": ("Sans", 9),
    }
    primary_btn_opts: dict[str, Any] = {
        "bg": primary,
        "fg": "#ffffff",
        "activebackground": deep,
        "activeforeground": "#ffffff",
        "relief": tk.FLAT,
        "padx": 12,
        "pady": 5,
        "cursor": "hand2",
        "font": ("Sans", 9, "bold"),
    }

    # Top Brand Header
    top = tk.Frame(container, bg=bg)
    top.pack(fill=tk.X, pady=(0, 16))

    brand_left = tk.Frame(top, bg=bg)
    brand_left.pack(side=tk.LEFT)
    logo = tk.Label(brand_left, text="A", bg=primary, fg="#ffffff", font=("Sans", 15, "bold"), width=3, pady=6)
    logo.pack(side=tk.LEFT, padx=(0, 12))

    brand_text = tk.Frame(brand_left, bg=bg)
    brand_text.pack(side=tk.LEFT)
    tk.Label(
        brand_text,
        text=f"AZEROX CONTROL CENTER  •  THEME: {theme['label'].upper()}",
        font=("Sans", 8, "bold"),
        bg=bg,
        fg=accent,
    ).pack(anchor="w")
    tk.Label(brand_text, text="AI Provider Vault", font=("Sans", 16, "bold"), bg=bg, fg=fg).pack(anchor="w")
    tk.Label(
        brand_text,
        text="Manage cloud APIs, custom endpoints and local models in one place.",
        font=("Sans", 9),
        bg=bg,
        fg=muted,
    ).pack(anchor="w")

    tk.Label(
        top,
        text="▣ Local encrypted vault · 0600 permissions",
        font=("Sans", 9),
        bg="#102622",
        fg=good_fg,
        padx=12,
        pady=6,
        highlightbackground="#28574f",
        highlightthickness=1,
    ).pack(side=tk.RIGHT, anchor="n")

    # Hero Row: Active Provider (left) + Vault Overview (right)
    hero = tk.Frame(container, bg=bg)
    hero.pack(fill=tk.X, pady=(0, 16))
    hero.columnconfigure(0, weight=3)
    hero.columnconfigure(1, weight=2)

    active_panel = tk.Frame(hero, bg=panel_bg, padx=16, pady=14, highlightbackground=border, highlightthickness=1)
    active_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
    tk.Label(active_panel, text="Active provider", font=("Sans", 11, "bold"), bg=panel_bg, fg=fg).grid(
        row=0, column=0, columnspan=2, sticky="w"
    )
    tk.Label(
        active_panel,
        text="Choose the provider and model AZEROX should use by default.",
        font=("Sans", 9),
        bg=panel_bg,
        fg=muted,
    ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 10))

    all_providers = ["auto"] + sorted(set(config.providers.keys()) | {c["id"] for c in _PROVIDER_CATALOG})
    provider_var = tk.StringVar(value=config.default_provider)
    model_var = tk.StringVar(value=config.default_model)

    tk.Label(active_panel, text="Provider", font=("Sans", 8), bg=panel_bg, fg=muted).grid(row=2, column=0, sticky="w")
    tk.Label(active_panel, text="Model ID", font=("Sans", 8), bg=panel_bg, fg=muted).grid(row=2, column=1, sticky="w", padx=(10, 0))

    provider_combo = ttk.Combobox(
        active_panel, textvariable=provider_var, values=all_providers, state="readonly", style="Azerox.TCombobox"
    )
    provider_combo.grid(row=3, column=0, sticky="ew", pady=(3, 8))
    model_entry = tk.Entry(
        active_panel, textvariable=model_var, bg=input_bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 10)
    )
    model_entry.grid(row=3, column=1, sticky="ew", ipady=5, padx=(10, 0), pady=(3, 8))
    active_panel.columnconfigure(0, weight=1)
    active_panel.columnconfigure(1, weight=1)

    def _on_provider_selected(_event: Any = None) -> None:
        pname = provider_var.get().strip().lower()
        if pname == "auto":
            model_var.set("auto")
            return
        pcfg = config.providers.get(pname)
        if pcfg and pcfg.default_model:
            model_var.set(pcfg.default_model)
            return
        for item in _PROVIDER_CATALOG:
            if item["id"] == pname:
                model_var.set(item["model"])
                return

    provider_combo.bind("<<ComboboxSelected>>", _on_provider_selected)

    active_status_lbl = tk.Label(
        active_panel,
        text=f"Current selection: {config.default_provider} · {config.default_model}",
        font=("Sans", 9),
        bg=panel_bg,
        fg=good_fg,
    )
    active_status_lbl.grid(row=4, column=0, sticky="w", pady=(4, 0))

    # Right panel: Vault overview
    stats_panel = tk.Frame(hero, bg=panel_bg, padx=16, pady=14, highlightbackground=border, highlightthickness=1)
    stats_panel.grid(row=0, column=1, sticky="nsew")
    tk.Label(stats_panel, text="Vault overview", font=("Sans", 11, "bold"), bg=panel_bg, fg=fg).pack(anchor="w")
    tk.Label(stats_panel, text="Quick view of the sources in this screen.", font=("Sans", 9), bg=panel_bg, fg=muted).pack(
        anchor="w", pady=(2, 10)
    )

    stats_grid = tk.Frame(stats_panel, bg=panel_bg)
    stats_grid.pack(fill=tk.BOTH, expand=True)
    stats_grid.columnconfigure(0, weight=1)
    stats_grid.columnconfigure(1, weight=1)

    total_stat_var = tk.StringVar(value="0")
    saved_stat_var = tk.StringVar(value="0")

    def _make_stat_box(r: int, c: int, var_or_text: tk.StringVar | str, label: str) -> None:
        box = tk.Frame(stats_grid, bg="#0c1527", padx=10, pady=8, highlightbackground="#202d47", highlightthickness=1)
        box.grid(row=r, column=c, sticky="nsew", padx=3, pady=3)
        if isinstance(var_or_text, tk.StringVar):
            tk.Label(box, textvariable=var_or_text, font=("Sans", 14, "bold"), bg="#0c1527", fg=fg).pack(anchor="w")
        else:
            tk.Label(box, text=var_or_text, font=("Sans", 14, "bold"), bg="#0c1527", fg=fg).pack(anchor="w")
        tk.Label(box, text=label, font=("Sans", 8), bg="#0c1527", fg=muted).pack(anchor="w")

    _make_stat_box(0, 0, total_stat_var, "Available sources")
    _make_stat_box(0, 1, saved_stat_var, "Keys saved in vault")
    _make_stat_box(1, 0, "4", "Provider groups")
    _make_stat_box(1, 1, "Local", "Ollama runtime")

    # Toolbar: Filter tabs + Search + visible count
    toolbar = tk.Frame(container, bg=bg)
    toolbar.pack(fill=tk.X, pady=(4, 12))

    current_filter = {"value": "all"}
    tab_buttons: dict[str, tk.Button] = {}
    tabs_wrap = tk.Frame(toolbar, bg="#0d1527", padx=4, pady=4, highlightbackground="#27344f", highlightthickness=1)
    tabs_wrap.pack(side=tk.LEFT)

    search_var = tk.StringVar()
    visible_count_var = tk.StringVar(value="0 sources")

    sections_wrap = tk.Frame(container, bg=bg)
    sections_wrap.pack(fill=tk.BOTH, expand=True)

    section_meta: dict[str, dict[str, Any]] = {}
    cards: list[dict[str, Any]] = []
    status_labels: dict[str, tk.Label] = {}
    badge_labels: dict[str, tk.Label] = {}

    def _refresh_stats_and_filter(*_args: Any) -> None:
        q = search_var.get().strip().lower()
        filt = current_filter["value"]
        records = vault._load_all()
        saved_stat_var.set(str(sum(1 for r in records.values() if r.secret)))
        total_stat_var.set(str(len(cards)))

        vis_total = 0
        for grp, sm in section_meta.items():
            grid_frame: tk.Frame = sm["grid"]
            sec_frame: tk.Frame = sm["frame"]
            for w in grid_frame.winfo_children():
                w.grid_forget()
            matched_in_sec: list[tk.Frame] = []
            for cinfo in cards:
                if cinfo["group"] != grp:
                    continue
                match_grp = filt == "all" or filt == grp
                match_q = not q or q in cinfo["search_blob"]
                if match_grp and match_q:
                    matched_in_sec.append(cinfo["frame"])
            if matched_in_sec:
                sec_frame.pack(fill=tk.X, pady=(8, 4))
                for idx, cf in enumerate(matched_in_sec):
                    cf.grid(row=idx // 2, column=idx % 2, sticky="nsew", padx=5, pady=5)
                vis_total += len(matched_in_sec)
            else:
                sec_frame.pack_forget()
        visible_count_var.set(f"{vis_total} source" + ("" if vis_total == 1 else "s"))

    def _set_filter(val: str) -> None:
        current_filter["value"] = val
        for k, b in tab_buttons.items():
            b.config(bg=deep if k == val else "#0d1527", fg="#ffffff" if k == val else muted)
        _refresh_stats_and_filter()

    for fkey, flabel in (("all", "All sources"), ("paid", "Paid"), ("free", "Free tier"), ("custom", "Custom"), ("local", "Local")):
        tb = tk.Button(
            tabs_wrap,
            text=flabel,
            command=lambda fk=fkey: _set_filter(fk),
            bg=deep if fkey == "all" else "#0d1527",
            fg="#ffffff" if fkey == "all" else muted,
            activebackground=btn_hover,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
            font=("Sans", 9, "bold" if fkey == "all" else "normal"),
        )
        tb.pack(side=tk.LEFT, padx=2)
        tab_buttons[fkey] = tb

    tk.Label(toolbar, textvariable=visible_count_var, font=("Sans", 9), bg=bg, fg=muted).pack(side=tk.RIGHT, padx=(10, 0))
    search_entry = tk.Entry(
        toolbar, textvariable=search_var, bg=input_bg, fg=fg, insertbackground=fg, relief=tk.FLAT, width=26, font=("Sans", 9)
    )
    search_entry.pack(side=tk.RIGHT, ipady=5)
    tk.Label(toolbar, text="Search:", font=("Sans", 9), bg=bg, fg=muted).pack(side=tk.RIGHT, padx=(0, 6))
    search_var.trace_add("write", _refresh_stats_and_filter)

    def _save_active_provider(prov_override: str | None = None, model_override: str | None = None) -> None:
        nonlocal changed
        target = (prov_override or provider_var.get()).strip().lower()
        if target != "auto":
            if target not in config.providers:
                config.providers[target] = ProviderConfig(enabled=True)
            config.providers[target].enabled = True
        provider_var.set(target)
        chosen_model = (model_override or model_var.get()).strip()
        if prov_override and not model_override:
            chosen_model = "auto" if target == "auto" else (config.providers[target].default_model or chosen_model)
        model_var.set(chosen_model)
        if chosen_model:
            if any(ch.isspace() for ch in chosen_model):
                messagebox.showwarning(
                    "Invalid Model Name",
                    f"Model ID '{chosen_model}' contains spaces. Use an API model ID like 'gemini-2.5-flash'.",
                    parent=root,
                )
                return
            config.default_model = chosen_model
            if target != "auto" and target in config.providers:
                config.providers[target].default_model = chosen_model
        config.default_provider = target
        saved_path = save_config(config, config_dir=config_dir)
        changed = True
        active_status_lbl.config(
            text=f"Current selection: {target} · {config.default_model} • saved to {saved_path.name}",
            fg=good_fg,
        )

    tk.Button(active_panel, text="Save active provider ↗", command=_save_active_provider, **primary_btn_opts).grid(
        row=4, column=1, sticky="e", pady=(4, 0)
    )

    # Create 4 grouped sections matching the prototype
    for grp_key, grp_title, grp_note, dot_color in (
        ("paid", "●  PAID CLOUD APIS", "Usage may incur charges", gold_fg),
        ("free", "●  FREE-TIER CLOUD APIS", "Free tiers and limits vary by provider", "#7fa9ff"),
        ("custom", "●  CUSTOM ENDPOINTS", "OpenAI-compatible or user-defined APIs", "#c49aff"),
        ("local", "●  LOCAL MODELS", "Runs on your machine · no cloud API key", good_fg),
    ):
        sec_frame = tk.Frame(sections_wrap, bg=bg)
        sec_frame.pack(fill=tk.X, pady=(8, 4))
        hdr = tk.Frame(sec_frame, bg=bg)
        hdr.pack(fill=tk.X, pady=(0, 6))
        tk.Label(hdr, text=grp_title, font=("Sans", 10, "bold"), bg=bg, fg=dot_color).pack(side=tk.LEFT)
        tk.Label(hdr, text=grp_note, font=("Sans", 8), bg=bg, fg=muted).pack(side=tk.RIGHT)
        grid_frame = tk.Frame(sec_frame, bg=bg)
        grid_frame.pack(fill=tk.X)
        grid_frame.columnconfigure(0, weight=1)
        grid_frame.columnconfigure(1, weight=1)
        section_meta[grp_key] = {"frame": sec_frame, "grid": grid_frame}

    def _refresh_card_badge(prov_id: str, env_var: str) -> None:
        text, color = _provider_status_text(vault, prov_id, env_var)
        if prov_id in status_labels:
            status_labels[prov_id].config(text=text, fg=color)
        if prov_id in badge_labels:
            saved = "Saved in vault" in text or "Loaded from" in text
            badge_labels[prov_id].config(
                text="Key saved" if saved else "Key not saved",
                fg=good_fg if saved else muted,
                bg="#102c30" if saved else "#172138",
            )

    def _add_cloud_card(meta: dict[str, str]) -> None:
        pid = meta["id"]
        if pid in status_labels:
            _refresh_card_badge(pid, meta["env"])
            return
        grp = meta["group"]
        pcfg = config.providers.get(pid)
        card = tk.Frame(
            section_meta[grp]["grid"],
            bg=card_bg,
            padx=14,
            pady=12,
            highlightbackground=primary if pid == config.default_provider else "#27344f",
            highlightthickness=1,
        )

        top_row = tk.Frame(card, bg=card_bg)
        top_row.pack(fill=tk.X)
        tk.Label(
            top_row, text=meta["icon"], bg="#253252", fg=fg, font=("Sans", 11, "bold"), width=3, pady=4
        ).pack(side=tk.LEFT, padx=(0, 10))
        title_col = tk.Frame(top_row, bg=card_bg)
        title_col.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(title_col, text=meta["name"], font=("Sans", 10, "bold"), bg=card_bg, fg=fg).pack(anchor="w")
        tk.Label(title_col, text=f"{pid} · {meta['url']}", font=("Sans", 8), bg=card_bg, fg=muted).pack(anchor="w")

        badge_lbl = tk.Label(top_row, text="Key not saved", font=("Sans", 8, "bold"), bg="#172138", fg=muted, padx=8, pady=3)
        badge_lbl.pack(side=tk.RIGHT)
        badge_labels[pid] = badge_lbl

        tk.Label(card, text=meta["desc"], font=("Sans", 8), bg=card_bg, fg=muted, wraplength=420, justify=tk.LEFT).pack(
            anchor="w", pady=(8, 6)
        )

        tk.Label(card, text="API key", font=("Sans", 8), bg=card_bg, fg=muted).pack(anchor="w")
        krow = tk.Frame(card, bg=card_bg)
        krow.pack(fill=tk.X, pady=(2, 6))
        key_var = tk.StringVar()
        kentry = tk.Entry(krow, textvariable=key_var, show="•", bg=input_bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 9))
        kentry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 6))
        show_st = {"v": False}

        def _toggle() -> None:
            show_st["v"] = not show_st["v"]
            kentry.config(show="" if show_st["v"] else "•")
            rev_btn.config(text="Hide" if show_st["v"] else "Show")

        rev_btn = tk.Button(krow, text="Show", command=_toggle, **btn_opts)
        rev_btn.pack(side=tk.LEFT)

        mrow = tk.Frame(card, bg=card_bg)
        mrow.pack(fill=tk.X, pady=(2, 8))
        mrow.columnconfigure(0, weight=1)
        mrow.columnconfigure(1, weight=1)
        tk.Label(mrow, text="Model", font=("Sans", 8), bg=card_bg, fg=muted).grid(row=0, column=0, sticky="w")
        tk.Label(mrow, text="Base URL", font=("Sans", 8), bg=card_bg, fg=muted).grid(row=0, column=1, sticky="w", padx=(8, 0))
        m_var = tk.StringVar(value=(pcfg.default_model if pcfg and pcfg.default_model else meta["model"]))
        u_var = tk.StringVar(value=(pcfg.base_url if pcfg and pcfg.base_url else meta["url"]))
        tk.Entry(mrow, textvariable=m_var, bg=input_bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 9)).grid(
            row=1, column=0, sticky="ew", ipady=3
        )
        u_entry = tk.Entry(mrow, textvariable=u_var, bg=input_bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 9))
        u_entry.grid(row=1, column=1, sticky="ew", ipady=3, padx=(8, 0))

        def _save_k() -> None:
            nonlocal changed
            sec = key_var.get().strip()
            new_m = m_var.get().strip() or meta["model"]
            new_u = u_var.get().strip() or meta["url"]
            if pid not in config.providers:
                config.providers[pid] = ProviderConfig(enabled=True, base_url=new_u, default_model=new_m)
            else:
                config.providers[pid].enabled = True
                config.providers[pid].base_url = new_u
                config.providers[pid].default_model = new_m
            if sec:
                vault.set_key(pid, sec, model=new_m)
                key_var.set("")
            elif grp != "custom":
                messagebox.showwarning("Empty Key", f"Please paste an API key for {pid} first.", parent=root)
                return
            save_config(config, config_dir=config_dir)
            changed = True
            _refresh_card_badge(pid, meta["env"])
            _refresh_stats_and_filter()

        def _test_k() -> None:
            status_labels[pid].config(text="Testing connection...", fg=gold_fg)

            def _worker() -> None:
                try:
                    reg = build_registry(config, vault)
                    prov = reg.get(pid)
                    if prov is None:
                        ok, msg, lat = False, "Provider disabled", None
                    else:
                        h = asyncio.run(prov.health_check())
                        ok, msg, lat = h.healthy, h.message, h.latency_ms
                        vault.record_test_result(pid, ok, msg)
                except Exception as exc:
                    ok, msg, lat = False, str(exc), None

                def _upd() -> None:
                    if not root.winfo_exists():
                        return
                    if ok:
                        status_labels[pid].config(text=f"Connected OK ({lat} ms)" if lat is not None else "Connected OK", fg=good_fg)
                    else:
                        status_labels[pid].config(text=f"Failed: {(msg or 'Error')[:56]}", fg=danger_fg)

                root.after(0, _upd)

            threading.Thread(target=_worker, daemon=True).start()

        def _rem_k() -> None:
            nonlocal changed
            if not messagebox.askyesno("Remove provider key?", f"Remove stored API key for {meta['name']} ({pid})?", parent=root):
                return
            if vault.remove_key(pid):
                changed = True
                _refresh_card_badge(pid, meta["env"])
                _refresh_stats_and_filter()

        arow = tk.Frame(card, bg=card_bg)
        arow.pack(fill=tk.X)
        tk.Button(arow, text="Save key", command=_save_k, **primary_btn_opts).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(arow, text="Use", command=lambda: _save_active_provider(pid, m_var.get().strip()), **btn_opts).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(arow, text="Test", command=_test_k, **btn_opts).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(arow, text="Remove", command=_rem_k, bg=btn_bg, fg=danger_fg, activebackground=btn_hover, activeforeground=danger_fg, relief=tk.FLAT, padx=10, pady=5, cursor="hand2", font=("Sans", 9)).pack(side=tk.LEFT)

        slbl = tk.Label(card, text="", font=("Sans", 8), bg=card_bg, fg=muted)
        slbl.pack(anchor="w", pady=(6, 0))
        status_labels[pid] = slbl
        _refresh_card_badge(pid, meta["env"])

        cards.append(
            {
                "id": pid,
                "group": grp,
                "frame": card,
                "search_blob": f"{meta['name']} {pid} {meta['desc']} {meta['url']}".lower(),
            }
        )

    for item in _PROVIDER_CATALOG:
        _add_cloud_card(item)

    known_ids = {item["id"] for item in _PROVIDER_CATALOG} | {"ollama"}
    for extra_id in sorted(config.providers.keys()):
        if extra_id not in known_ids:
            pc = config.providers[extra_id]
            preset_meta = CUSTOM_PROVIDER_PRESETS.get(extra_id, {})
            _add_cloud_card(
                {
                    "id": extra_id,
                    "name": preset_meta.get("label", extra_id),
                    "group": classify_provider_tier(extra_id, config).lower(),
                    "icon": "+",
                    "desc": "User-added custom endpoint.",
                    "url": pc.base_url or preset_meta.get("base_url", "https://"),
                    "model": pc.default_model or preset_meta.get("default_model", "default-model"),
                    "env": preset_meta.get("env_var", f"{extra_id.upper()}_API_KEY"),
                }
            )

    # LOCAL: Ollama Card
    ollama_cfg = config.providers.get("ollama")
    ollama_url = ollama_cfg.base_url if ollama_cfg and ollama_cfg.base_url else "http://127.0.0.1:11434"
    ollama_card = tk.Frame(
        section_meta["local"]["grid"],
        bg="#102927",
        padx=14,
        pady=12,
        highlightbackground="#286d61",
        highlightthickness=1,
    )
    otop = tk.Frame(ollama_card, bg="#102927")
    otop.pack(fill=tk.X)
    tk.Label(otop, text="⌘", bg="#174b43", fg="#a3ffe5", font=("Sans", 11, "bold"), width=3, pady=4).pack(side=tk.LEFT, padx=(0, 10))
    ocol = tk.Frame(otop, bg="#102927")
    ocol.pack(side=tk.LEFT, fill=tk.X, expand=True)
    tk.Label(ocol, text="Ollama Local", font=("Sans", 10, "bold"), bg="#102927", fg=fg).pack(anchor="w")
    tk.Label(ocol, text=f"ollama · {ollama_url}", font=("Sans", 8), bg="#102927", fg=muted).pack(anchor="w")
    tk.Label(otop, text="Local runtime", font=("Sans", 8, "bold"), bg="#102c30", fg=good_fg, padx=8, pady=3).pack(side=tk.RIGHT)
    tk.Label(
        ollama_card,
        text="Use installed Ollama models privately on your own machine. No API key required.",
        font=("Sans", 8),
        bg="#102927",
        fg=muted,
    ).pack(anchor="w", pady=(8, 6))

    omrow = tk.Frame(ollama_card, bg="#102927")
    omrow.pack(fill=tk.X, pady=(2, 8))
    omrow.columnconfigure(0, weight=1)
    omrow.columnconfigure(1, weight=1)
    tk.Label(omrow, text="Installed model", font=("Sans", 8), bg="#102927", fg=muted).grid(row=0, column=0, sticky="w")
    tk.Label(omrow, text="Runtime URL", font=("Sans", 8), bg="#102927", fg=muted).grid(row=0, column=1, sticky="w", padx=(8, 0))
    ollama_model_var = tk.StringVar(value=(ollama_cfg.default_model if ollama_cfg and ollama_cfg.default_model else "qwen3:4b"))
    ollama_combo = ttk.Combobox(omrow, textvariable=ollama_model_var, values=[ollama_model_var.get()], style="Azerox.TCombobox")
    ollama_combo.grid(row=1, column=0, sticky="ew")
    tk.Entry(omrow, textvariable=tk.StringVar(value=ollama_url), state="readonly", readonlybackground=input_bg, fg=muted, relief=tk.FLAT, font=("Monospace", 9)).grid(
        row=1, column=1, sticky="ew", ipady=3, padx=(8, 0)
    )
    ollama_status_lbl = tk.Label(ollama_card, text="Ready to check local runtime", font=("Sans", 8), bg="#102927", fg=muted)

    def _check_ollama(*, refresh: bool = False) -> None:
        ollama_status_lbl.config(text="Checking local runtime...", fg=gold_fg)

        def _worker() -> None:
            models: list[str] = []
            try:
                reg = build_registry(config, vault)
                prov = reg.get("ollama")
                if prov is None:
                    ok, msg = False, "Provider disabled"
                else:
                    h = asyncio.run(prov.health_check())
                    ok, msg = h.healthy, h.message
                    if ok and refresh:
                        models = [m.id for m in asyncio.run(prov.list_models())]
            except Exception as exc:
                ok, msg = False, str(exc)

            def _upd() -> None:
                if not root.winfo_exists():
                    return
                if ok:
                    ollama_status_lbl.config(text="Runtime connected", fg=good_fg)
                    if models:
                        ollama_combo.configure(values=models)
                        if ollama_model_var.get() not in models:
                            ollama_model_var.set(models[0])
                else:
                    ollama_status_lbl.config(text=f"Error: {msg[:56]}", fg=danger_fg)

            root.after(0, _upd)

        threading.Thread(target=_worker, daemon=True).start()

    obtn = tk.Frame(ollama_card, bg="#102927")
    obtn.pack(fill=tk.X)
    tk.Button(obtn, text="Use local model", command=lambda: _save_active_provider("ollama", ollama_model_var.get().strip()), **primary_btn_opts).pack(side=tk.LEFT, padx=(0, 6))
    tk.Button(obtn, text="Check runtime", command=lambda: _check_ollama(refresh=False), **btn_opts).pack(side=tk.LEFT, padx=(0, 6))
    tk.Button(obtn, text="Refresh models", command=lambda: _check_ollama(refresh=True), **btn_opts).pack(side=tk.LEFT)
    ollama_status_lbl.pack(anchor="w", pady=(6, 0))

    cards.append(
        {
            "id": "ollama",
            "group": "local",
            "frame": ollama_card,
            "search_blob": f"ollama local {ollama_url}".lower(),
        }
    )

    # ＋ Add another AI source Panel
    add_panel = tk.Frame(container, bg=panel_bg, padx=16, pady=14, highlightbackground=border, highlightthickness=1)
    add_panel.pack(fill=tk.X, pady=(16, 10))
    tk.Label(add_panel, text="＋ Add another AI source", font=("Sans", 11, "bold"), bg=panel_bg, fg=fg).grid(
        row=0, column=0, columnspan=2, sticky="w"
    )
    tk.Label(add_panel, text="Create a custom provider card for an endpoint not listed above.", font=("Sans", 9), bg=panel_bg, fg=muted).grid(
        row=1, column=0, columnspan=2, sticky="w", pady=(2, 10)
    )

    new_name_var = tk.StringVar()
    new_id_var = tk.StringVar()
    new_url_var = tk.StringVar(value="https://")
    new_model_var = tk.StringVar()
    new_key_var = tk.StringVar()

    for r, (lbl1, var1, lbl2, var2) in enumerate(
        (
            ("Provider display name", new_name_var, "Source ID", new_id_var),
            ("Model ID", new_model_var, "API key (optional)", new_key_var),
        ),
        start=2,
    ):
        tk.Label(add_panel, text=lbl1, font=("Sans", 8), bg=panel_bg, fg=muted).grid(row=r * 2 - 2, column=0, sticky="w")
        tk.Label(add_panel, text=lbl2, font=("Sans", 8), bg=panel_bg, fg=muted).grid(row=r * 2 - 2, column=1, sticky="w", padx=(10, 0))
        tk.Entry(add_panel, textvariable=var1, bg=input_bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Sans", 9)).grid(
            row=r * 2 - 1, column=0, sticky="ew", ipady=4, pady=(2, 6)
        )
        tk.Entry(
            add_panel,
            textvariable=var2,
            show="•" if "key" in lbl2.lower() else "",
            bg=input_bg,
            fg=fg,
            insertbackground=fg,
            relief=tk.FLAT,
            font=("Monospace", 9),
        ).grid(row=r * 2 - 1, column=1, sticky="ew", ipady=4, padx=(10, 0), pady=(2, 6))

    tk.Label(add_panel, text="Base URL", font=("Sans", 8), bg=panel_bg, fg=muted).grid(row=6, column=0, columnspan=2, sticky="w")
    tk.Entry(add_panel, textvariable=new_url_var, bg=input_bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 9)).grid(
        row=7, column=0, columnspan=2, sticky="ew", ipady=4, pady=(2, 8)
    )
    add_panel.columnconfigure(0, weight=1)
    add_panel.columnconfigure(1, weight=1)

    def _add_source() -> None:
        nonlocal changed
        dname = new_name_var.get().strip()
        sid = new_id_var.get().strip().lower().replace(" ", "_")
        surl = new_url_var.get().strip()
        smodel = new_model_var.get().strip() or "default-model"
        skey = new_key_var.get().strip()
        if not dname or not sid or not surl.startswith(("http://", "https://")):
            messagebox.showwarning("Invalid Source", "Fill in Display name, Source ID, and http(s) Base URL.", parent=root)
            return
        config.providers[sid] = ProviderConfig(enabled=True, base_url=surl, default_model=smodel)
        if skey:
            vault.set_key(sid, skey, model=smodel)
        save_config(config, config_dir=config_dir)
        provider_combo.configure(values=["auto"] + sorted(set(config.providers.keys()) | {c["id"] for c in _PROVIDER_CATALOG}))
        changed = True
        _add_cloud_card(
            {
                "id": sid,
                "name": dname,
                "group": "custom",
                "icon": "+",
                "desc": "User-added custom endpoint.",
                "url": surl,
                "model": smodel,
                "env": f"{sid.upper()}_API_KEY",
            }
        )
        for v in (new_name_var, new_id_var, new_model_var, new_key_var):
            v.set("")
        new_url_var.set("https://")
        _refresh_stats_and_filter()

    add_btns = tk.Frame(add_panel, bg=panel_bg)
    add_btns.grid(row=8, column=0, columnspan=2, sticky="e")
    tk.Button(
        add_btns,
        text="Clear",
        command=lambda: [v.set("") for v in (new_name_var, new_id_var, new_model_var, new_key_var)] or new_url_var.set("https://"),
        **btn_opts,
    ).pack(side=tk.LEFT, padx=(0, 6))
    tk.Button(add_btns, text="Add source", command=_add_source, **primary_btn_opts).pack(side=tk.LEFT)

    # Footer
    footer = tk.Frame(container, bg=bg)
    footer.pack(fill=tk.X, pady=(10, 0))
    tk.Label(
        footer,
        text="Keys are encrypted locally in ~/.config/azerox/vault.enc (0600 permissions).",
        font=("Sans", 8),
        bg=bg,
        fg=muted,
    ).pack(side=tk.LEFT)
    tk.Button(footer, text="Done / Close", command=root.destroy, **btn_opts).pack(side=tk.RIGHT)

    _refresh_stats_and_filter()
    root.mainloop()
    return changed
