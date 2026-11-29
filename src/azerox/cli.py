"""Click CLI entrypoint for `azerox`."""

from __future__ import annotations

import asyncio
from pathlib import Path

import click

from azerox import __version__
from azerox.app import AzeroxApp
from azerox.config.models import ExecutionMode
from azerox.config.secrets import SecretVault
from azerox.config.settings import load_config
from azerox.ui.key_gui import launch_key_setup_gui


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("prompt", nargs=-1)
@click.option("--provider", default=None, help="Override default AI provider (e.g. ollama, openai, anthropic, gemini).")
@click.option("--model", default=None, help="Override default model (e.g. qwen3:4b, gpt-4o-mini).")
@click.option("--agents", type=int, default=None, help="Maximum parallel agents.")
@click.option(
    "--mode",
    type=click.Choice(["plan", "assisted", "autonomous"], case_sensitive=False),
    default=None,
    help="Execution autonomy mode.",
)
@click.option("--workspace", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None, help="Target workspace directory.")
@click.option("--setup", is_flag=True, help="Open the graphical API key and provider setup window.")
@click.version_option(__version__, "-v", "--version", prog_name="azerox")
def main(
    prompt: tuple[str, ...],
    provider: str | None,
    model: str | None,
    agents: int | None,
    mode: str | None,
    workspace: Path | None,
    setup: bool,
) -> None:
    """Azerox CLI — Multi-Agent AI Terminal Engineering System."""
    if setup:
        cfg = load_config(workspace=workspace)
        vault = SecretVault()
        try:
            launch_key_setup_gui(cfg, vault)
        except RuntimeError as exc:
            raise click.ClickException(str(exc)) from exc
        return

    parsed_mode = ExecutionMode(mode.lower()) if mode else None
    app = AzeroxApp(
        workspace=workspace,
        provider_override=provider,
        model_override=model,
        agents_limit=agents,
        mode_override=parsed_mode,
    )

    async def _run() -> None:
        await app.initialize()
        if prompt:
            joined = " ".join(prompt).strip()
            await app.handle_input(joined)
        else:
            await app.repl()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
