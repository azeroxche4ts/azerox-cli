"""Graphical API Key & Provider Setup window for AZEROX (Tkinter)."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

from azerox.config.models import AzeroxConfig, ProviderConfig
from azerox.config.secrets import CUSTOM_PROVIDER_PRESETS, PROVIDER_ENV_VARS, SecretVault, mask_secret
from azerox.config.settings import save_config
from azerox.providers.registry import build_registry

CLOUD_PROVIDERS: tuple[tuple[str, str, str], ...] = (
    ("gemini", "Google Gemini", "GOOGLE_API_KEY"),
    ("openai", "OpenAI", "OPENAI_API_KEY"),
    ("anthropic", "Anthropic Claude", "ANTHROPIC_API_KEY"),
    ("openrouter", "OpenRouter", "OPENROUTER_API_KEY"),
    ("openai_compatible", "OpenAI-Compatible", "OPENAI_COMPAT_API_KEY"),
)


def _provider_status_text(vault: SecretVault, provider: str, env_var: str) -> tuple[str, str]:
    """Return (status_label, color_hex) for a cloud provider."""
    records = vault._load_all()
    if provider in records and records[provider].secret:
        masked = mask_secret(records[provider].secret)
        test_info = ""
        if records[provider].last_test_ok is True:
            test_info = " • tested OK"
        elif records[provider].last_test_ok is False:
            test_info = " • test failed"
        return f"Saved in vault ({masked}){test_info}", "#22c55e"
    import os

    env_val = os.environ.get(env_var)
    if env_val and env_val.strip():
        return f"Loaded from {env_var} ({mask_secret(env_val)})", "#38bdf8"
    return "Not configured", "#9ca3af"


def launch_key_setup_gui(
    config: AzeroxConfig,
    vault: SecretVault,
    config_dir: Path | None = None,
) -> bool:
    """Open the graphical API Key & Provider Setup window.

    Returns True if the user saved any key/provider/config changes.
    Raises RuntimeError if Tkinter or a display server is unavailable.
    """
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

    bg = "#0f1117"
    card_bg = "#181c26"
    input_bg = "#10131a"
    fg = "#f3f4f6"
    muted = "#9ca3af"
    accent = "#ef4444"
    btn_bg = "#252b3b"
    btn_hover = "#323a4f"

    root.title("AZEROX — API Key & Provider Setup")
    root.configure(bg=bg)
    root.geometry("800x720")
    root.minsize(700, 580)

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
    container = tk.Frame(scroll_canvas, bg=bg, padx=20, pady=16)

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

    # Header
    header = tk.Frame(container, bg=bg)
    header.pack(fill=tk.X, pady=(0, 12))
    tk.Label(
        header,
        text="AZEROX API Key & Provider Setup",
        font=("Sans", 16, "bold"),
        bg=bg,
        fg=fg,
    ).pack(anchor="w")
    tk.Label(
        header,
        text="Keys are encrypted locally in ~/.config/azerox/vault.enc (0600 permissions).",
        font=("Sans", 9),
        bg=bg,
        fg=muted,
    ).pack(anchor="w", pady=(2, 0))

    # Active Provider Card
    active_card = tk.Frame(container, bg=card_bg, padx=14, pady=12, highlightbackground="#2a3040", highlightthickness=1)
    active_card.pack(fill=tk.X, pady=(0, 14))

    tk.Label(
        active_card,
        text="Active Default Provider & Model",
        font=("Sans", 11, "bold"),
        bg=card_bg,
        fg=fg,
    ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))

    all_providers = list(config.providers.keys())
    provider_var = tk.StringVar(value=config.default_provider)
    model_var = tk.StringVar(value=config.default_model)

    tk.Label(active_card, text="Provider:", bg=card_bg, fg=muted, font=("Sans", 10)).grid(row=1, column=0, sticky="w", padx=(0, 8))
    provider_combo = ttk.Combobox(
        active_card,
        textvariable=provider_var,
        values=all_providers,
        state="readonly",
        width=20,
        style="Azerox.TCombobox",
    )
    provider_combo.grid(row=1, column=1, sticky="w", padx=(0, 16))

    tk.Label(active_card, text="Model:", bg=card_bg, fg=muted, font=("Sans", 10)).grid(row=1, column=2, sticky="w", padx=(0, 8))
    model_entry = tk.Entry(
        active_card,
        textvariable=model_var,
        bg=input_bg,
        fg=fg,
        insertbackground=fg,
        relief=tk.FLAT,
        width=28,
        font=("Monospace", 10),
    )
    model_entry.grid(row=1, column=3, sticky="ew", ipady=4)
    active_card.columnconfigure(3, weight=1)

    def _on_provider_selected(_event: Any = None) -> None:
        prov_name = provider_var.get().strip().lower()
        pcfg = config.providers.get(prov_name)
        if pcfg and pcfg.default_model:
            model_var.set(pcfg.default_model)

    provider_combo.bind("<<ComboboxSelected>>", _on_provider_selected)

    active_feedback = tk.Label(active_card, text="", bg=card_bg, fg="#22c55e", font=("Sans", 9))
    active_feedback.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))

    def _save_active_provider(prov_override: str | None = None) -> None:
        nonlocal changed
        target = (prov_override or provider_var.get()).strip().lower()
        if target not in config.providers:
            config.providers[target] = ProviderConfig(enabled=True)
        config.providers[target].enabled = True
        provider_var.set(target)
        chosen_model = model_var.get().strip()
        if prov_override:
            chosen_model = config.providers[target].default_model or chosen_model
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
            config.providers[target].default_model = chosen_model
        config.default_provider = target
        saved_path = save_config(config, config_dir=config_dir)
        changed = True
        active_feedback.config(
            text=f"Active provider set to {target} ({config.default_model}) • saved to {saved_path.name}",
            fg="#22c55e",
        )

    save_active_btn = tk.Button(
        active_card,
        text="Save Active Provider",
        command=_save_active_provider,
        bg=accent,
        fg="#ffffff",
        activebackground="#dc2626",
        activeforeground="#ffffff",
        relief=tk.FLAT,
        padx=12,
        pady=4,
        cursor="hand2",
        font=("Sans", 9, "bold"),
    )
    save_active_btn.grid(row=2, column=3, sticky="e", pady=(8, 0))

    # Cloud API Keys Cards
    keys_frame = tk.Frame(container, bg=bg)
    keys_frame.pack(fill=tk.BOTH, expand=True)

    status_labels: dict[str, tk.Label] = {}

    def _refresh_status(prov_id: str, env_var: str) -> None:
        text, color = _provider_status_text(vault, prov_id, env_var)
        status_labels[prov_id].config(text=text, fg=color)

    for prov_id, display_name, env_var in CLOUD_PROVIDERS:
        card = tk.Frame(
            keys_frame,
            bg=card_bg,
            padx=14,
            pady=10,
            highlightbackground="#2a3040",
            highlightthickness=1,
        )
        card.pack(fill=tk.X, pady=(0, 8))

        top_row = tk.Frame(card, bg=card_bg)
        top_row.pack(fill=tk.X)

        tk.Label(
            top_row,
            text=f"{display_name} ({prov_id})",
            font=("Sans", 10, "bold"),
            bg=card_bg,
            fg=fg,
        ).pack(side=tk.LEFT)

        status_lbl = tk.Label(top_row, text="", font=("Sans", 9), bg=card_bg, fg=muted)
        status_lbl.pack(side=tk.RIGHT)
        status_labels[prov_id] = status_lbl
        _refresh_status(prov_id, env_var)

        input_row = tk.Frame(card, bg=card_bg)
        input_row.pack(fill=tk.X, pady=(6, 0))

        key_var = tk.StringVar()
        entry = tk.Entry(
            input_row,
            textvariable=key_var,
            show="•",
            bg=input_bg,
            fg=fg,
            insertbackground=fg,
            relief=tk.FLAT,
            font=("Monospace", 10),
        )
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 6))

        show_state = {"visible": False}

        def _make_toggle(e: tk.Entry = entry, s: dict[str, bool] = show_state) -> None:
            s["visible"] = not s["visible"]
            e.config(show="" if s["visible"] else "•")

        def _make_save(pid: str = prov_id, evar: str = env_var, kv: tk.StringVar = key_var) -> None:
            nonlocal changed
            secret = kv.get().strip()
            if not secret:
                messagebox.showwarning("Empty Key", f"Please paste an API key for {pid} first.", parent=root)
                return
            vault.set_key(pid, secret)
            if pid in config.providers:
                config.providers[pid].enabled = True
            kv.set("")
            changed = True
            _refresh_status(pid, evar)
            if config.default_provider == "ollama":
                _save_active_provider(pid)

        def _make_use(pid: str = prov_id) -> None:
            _save_active_provider(pid)

        def _make_test(pid: str = prov_id, evar: str = env_var) -> None:
            status_labels[pid].config(text="Testing connection...", fg="#facc15")

            def _worker() -> None:
                try:
                    reg = build_registry(config, vault)
                    prov = reg.get(pid)
                    if prov is None:
                        ok, msg, latency = False, "Provider disabled", None
                    else:
                        health = asyncio.run(prov.health_check())
                        ok, msg, latency = health.healthy, health.message, health.latency_ms
                        vault.record_test_result(pid, ok, msg)
                except Exception as exc:
                    ok, msg, latency = False, str(exc), None

                def _ui_update() -> None:
                    if not root.winfo_exists():
                        return
                    if ok:
                        lat = f" ({latency} ms)" if latency is not None else ""
                        status_labels[pid].config(text=f"Connection OK{lat}", fg="#22c55e")
                    else:
                        short_msg = (msg or "Connection failed")[:64]
                        status_labels[pid].config(text=f"Failed: {short_msg}", fg="#ef4444")

                root.after(0, _ui_update)

            threading.Thread(target=_worker, daemon=True).start()

        def _make_remove(pid: str = prov_id, evar: str = env_var) -> None:
            nonlocal changed
            if vault.remove_key(pid):
                changed = True
                _refresh_status(pid, evar)

        btn_opts: dict[str, Any] = {
            "bg": btn_bg,
            "fg": fg,
            "activebackground": btn_hover,
            "activeforeground": fg,
            "relief": tk.FLAT,
            "padx": 8,
            "pady": 3,
            "cursor": "hand2",
            "font": ("Sans", 9),
        }

        tk.Button(input_row, text="Show", command=_make_toggle, **btn_opts).pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(
            input_row,
            text="Save Key",
            command=_make_save,
            bg="#16a34a",
            fg="#ffffff",
            activebackground="#15803d",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=9,
            pady=3,
            cursor="hand2",
            font=("Sans", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(input_row, text="Use", command=_make_use, **btn_opts).pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(input_row, text="Test", command=_make_test, **btn_opts).pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(input_row, text="Remove", command=_make_remove, **btn_opts).pack(side=tk.LEFT)

    def _add_provider_card(prov_id: str, display_name: str, env_var: str) -> None:
        if prov_id in status_labels:
            _refresh_status(prov_id, env_var)
            return
        card = tk.Frame(
            keys_frame,
            bg=card_bg,
            padx=14,
            pady=10,
            highlightbackground="#2a3040",
            highlightthickness=1,
        )
        card.pack(fill=tk.X, pady=(0, 8))

        top_row = tk.Frame(card, bg=card_bg)
        top_row.pack(fill=tk.X)
        tk.Label(
            top_row,
            text=f"{display_name} ({prov_id})",
            font=("Sans", 10, "bold"),
            bg=card_bg,
            fg=fg,
        ).pack(side=tk.LEFT)
        status_lbl = tk.Label(top_row, text="", font=("Sans", 9), bg=card_bg, fg=muted)
        status_lbl.pack(side=tk.RIGHT)
        status_labels[prov_id] = status_lbl
        _refresh_status(prov_id, env_var)

        input_row = tk.Frame(card, bg=card_bg)
        input_row.pack(fill=tk.X, pady=(6, 0))
        key_var = tk.StringVar()
        entry = tk.Entry(
            input_row,
            textvariable=key_var,
            show="•",
            bg=input_bg,
            fg=fg,
            insertbackground=fg,
            relief=tk.FLAT,
            font=("Monospace", 10),
        )
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 6))
        show_state = {"visible": False}

        def _toggle_dyn() -> None:
            show_state["visible"] = not show_state["visible"]
            entry.config(show="" if show_state["visible"] else "•")

        def _save_dyn() -> None:
            nonlocal changed
            sec = key_var.get().strip()
            if not sec:
                messagebox.showwarning("Empty Key", f"Please paste an API key for {prov_id} first.", parent=root)
                return
            vault.set_key(prov_id, sec)
            if prov_id in config.providers:
                config.providers[prov_id].enabled = True
            key_var.set("")
            changed = True
            _refresh_status(prov_id, env_var)

        def _use_dyn() -> None:
            _save_active_provider(prov_id)

        def _test_dyn() -> None:
            status_labels[prov_id].config(text="Testing connection...", fg="#facc15")

            def _worker() -> None:
                try:
                    reg = build_registry(config, vault)
                    prov = reg.get(prov_id)
                    if prov is None:
                        ok, msg, latency = False, "Provider disabled", None
                    else:
                        health = asyncio.run(prov.health_check())
                        ok, msg, latency = health.healthy, health.message, health.latency_ms
                        vault.record_test_result(prov_id, ok, msg)
                except Exception as exc:
                    ok, msg, latency = False, str(exc), None

                def _ui_upd() -> None:
                    if not root.winfo_exists():
                        return
                    if ok:
                        lat = f" ({latency} ms)" if latency is not None else ""
                        status_labels[prov_id].config(text=f"Connection OK{lat}", fg="#22c55e")
                    else:
                        status_labels[prov_id].config(text=f"Failed: {(msg or 'Error')[:64]}", fg="#ef4444")

                root.after(0, _ui_upd)

            threading.Thread(target=_worker, daemon=True).start()

        def _remove_dyn() -> None:
            nonlocal changed
            if vault.remove_key(prov_id):
                changed = True
                _refresh_status(prov_id, env_var)

        tk.Button(input_row, text="Show", command=_toggle_dyn, **btn_opts).pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(
            input_row,
            text="Save Key",
            command=_save_dyn,
            bg="#16a34a",
            fg="#ffffff",
            activebackground="#15803d",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=9,
            pady=3,
            cursor="hand2",
            font=("Sans", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(input_row, text="Use", command=_use_dyn, **btn_opts).pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(input_row, text="Test", command=_test_dyn, **btn_opts).pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(input_row, text="Remove", command=_remove_dyn, **btn_opts).pack(side=tk.LEFT)

    # Render any already-configured custom/preset sources
    core_ids = {p[0] for p in CLOUD_PROVIDERS} | {"ollama"}
    for extra_id in sorted(config.providers.keys()):
        if extra_id not in core_ids:
            preset_meta = CUSTOM_PROVIDER_PRESETS.get(extra_id, {})
            _add_provider_card(
                extra_id,
                preset_meta.get("label", extra_id),
                preset_meta.get("env_var", f"{extra_id.upper()}_API_KEY"),
            )

    # Add Other / Custom AI Source Card
    custom_card = tk.Frame(
        container,
        bg=card_bg,
        padx=14,
        pady=12,
        highlightbackground="#2a3040",
        highlightthickness=1,
    )
    custom_card.pack(fill=tk.X, pady=(6, 8))

    tk.Label(
        custom_card,
        text="Add Other / Custom AI Source (Groq, DeepSeek, Mistral, xAI, Together, Custom)",
        font=("Sans", 10, "bold"),
        bg=card_bg,
        fg=fg,
    ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))

    preset_var = tk.StringVar(value="groq")
    cname_var = tk.StringVar(value="groq")
    curl_var = tk.StringVar(value=CUSTOM_PROVIDER_PRESETS["groq"]["base_url"])
    cmodel_var = tk.StringVar(value=CUSTOM_PROVIDER_PRESETS["groq"]["default_model"])
    ckey_var = tk.StringVar()

    def _on_preset_selected(_event: Any = None) -> None:
        sel = preset_var.get().strip().lower()
        if sel in CUSTOM_PROVIDER_PRESETS:
            meta = CUSTOM_PROVIDER_PRESETS[sel]
            cname_var.set(sel)
            curl_var.set(meta["base_url"])
            cmodel_var.set(meta["default_model"])
        else:
            cname_var.set("")
            curl_var.set("https://")
            cmodel_var.set("")

    tk.Label(custom_card, text="Preset:", bg=card_bg, fg=muted, font=("Sans", 9)).grid(row=1, column=0, sticky="w", padx=(0, 6), pady=3)
    preset_combo = ttk.Combobox(
        custom_card,
        textvariable=preset_var,
        values=list(CUSTOM_PROVIDER_PRESETS.keys()) + ["custom"],
        state="readonly",
        width=18,
        style="Azerox.TCombobox",
    )
    preset_combo.grid(row=1, column=1, sticky="w", padx=(0, 12), pady=3)
    preset_combo.bind("<<ComboboxSelected>>", _on_preset_selected)

    tk.Label(custom_card, text="Source ID:", bg=card_bg, fg=muted, font=("Sans", 9)).grid(row=1, column=2, sticky="w", padx=(0, 6), pady=3)
    tk.Entry(custom_card, textvariable=cname_var, bg=input_bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 9)).grid(row=1, column=3, sticky="ew", ipady=3, pady=3)

    tk.Label(custom_card, text="Base URL:", bg=card_bg, fg=muted, font=("Sans", 9)).grid(row=2, column=0, sticky="w", padx=(0, 6), pady=3)
    tk.Entry(custom_card, textvariable=curl_var, bg=input_bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 9)).grid(row=2, column=1, columnspan=3, sticky="ew", ipady=3, pady=3)

    tk.Label(custom_card, text="Model ID:", bg=card_bg, fg=muted, font=("Sans", 9)).grid(row=3, column=0, sticky="w", padx=(0, 6), pady=3)
    tk.Entry(custom_card, textvariable=cmodel_var, bg=input_bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 9)).grid(row=3, column=1, sticky="ew", ipady=3, padx=(0, 12), pady=3)

    tk.Label(custom_card, text="API Key:", bg=card_bg, fg=muted, font=("Sans", 9)).grid(row=3, column=2, sticky="w", padx=(0, 6), pady=3)
    tk.Entry(custom_card, textvariable=ckey_var, show="•", bg=input_bg, fg=fg, insertbackground=fg, relief=tk.FLAT, font=("Monospace", 9)).grid(row=3, column=3, sticky="ew", ipady=3, pady=3)
    custom_card.columnconfigure(1, weight=1)
    custom_card.columnconfigure(3, weight=2)

    def _add_custom_source() -> None:
        nonlocal changed
        sid = cname_var.get().strip().lower().replace(" ", "_")
        surl = curl_var.get().strip()
        smodel = cmodel_var.get().strip() or "default-model"
        skey = ckey_var.get().strip()
        if not sid or not surl.startswith("http"):
            messagebox.showwarning("Invalid Source", "Enter a valid Source ID and http(s) Base URL.", parent=root)
            return
        if not skey:
            messagebox.showwarning("Empty Key", f"Please paste an API key for {sid}.", parent=root)
            return
        if any(ch.isspace() for ch in smodel):
            messagebox.showwarning("Invalid Model", "Model ID cannot contain spaces.", parent=root)
            return
        config.providers[sid] = ProviderConfig(enabled=True, base_url=surl, default_model=smodel)
        vault.set_key(sid, skey, model=smodel)
        save_config(config, config_dir=config_dir)
        provider_combo.configure(values=list(config.providers.keys()))
        ckey_var.set("")
        changed = True
        preset_meta = CUSTOM_PROVIDER_PRESETS.get(sid, {})
        _add_provider_card(sid, preset_meta.get("label", sid), preset_meta.get("env_var", f"{sid.upper()}_API_KEY"))
        active_feedback.config(text=f"Added source '{sid}' ({smodel}) • click Use to activate", fg="#22c55e")

    tk.Button(
        custom_card,
        text="Add & Save Source",
        command=_add_custom_source,
        bg="#2563eb",
        fg="#ffffff",
        activebackground="#1d4ed8",
        activeforeground="#ffffff",
        relief=tk.FLAT,
        padx=12,
        pady=4,
        cursor="hand2",
        font=("Sans", 9, "bold"),
    ).grid(row=4, column=3, sticky="e", pady=(8, 0))

    # Footer
    footer = tk.Frame(container, bg=bg)
    footer.pack(fill=tk.X, pady=(6, 0))
    tk.Label(
        footer,
        text="Tip: Click 'Save Key' then 'Use' on your preferred provider, and close this window to start chatting.",
        font=("Sans", 9),
        bg=bg,
        fg=muted,
    ).pack(side=tk.LEFT)
    tk.Button(
        footer,
        text="Done",
        command=root.destroy,
        bg=btn_bg,
        fg=fg,
        activebackground=btn_hover,
        activeforeground=fg,
        relief=tk.FLAT,
        padx=14,
        pady=5,
        cursor="hand2",
        font=("Sans", 9, "bold"),
    ).pack(side=tk.RIGHT)

    root.mainloop()
    return changed
