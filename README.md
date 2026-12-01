# AZEROX — Multi-Agent AI Terminal

AZEROX is a terminal-native multi-agent AI engineering and assistant system for Linux, macOS, and Windows, supporting local **Ollama** models, **OpenAI**, **Anthropic**, **Google Gemini**, **OpenRouter**, **9 built-in presets** (Groq, DeepSeek, Mistral, xAI, Together, Perplexity, Fireworks, Cerebras, NVIDIA NIM), and **custom OpenAI-compatible endpoints**.

Repository: <https://github.com/azeroxche4ts/azerox-cli>

## Installation

### System Requirements

| Requirement | Purpose | Linux | macOS | Windows |
| --- | --- | --- | --- | --- |
| **Python 3.11+** (`pip`, `venv`) | Core runtime | `sudo apt install python3 python3-pip python3-venv` (or distro pkg) | `brew install python@3.12` | [python.org](https://www.python.org/downloads/) or `winget install Python.Python.3.12` (check *"Add Python to PATH"*) |
| **Git** | Clone, `/git`, `/skills install`, auto-updates | `sudo apt install git` | `xcode-select --install` or `brew install git` | [git-scm.com](https://git-scm.com/download/win) or `winget install Git.Git` |
| **Tkinter** *(optional)* | Graphical `--setup` / `/keys gui` window | `sudo apt install python3-tk` | `brew install python-tk@3.12` | Included in official Python installer (*tcl/tk* option) |
| **Ollama** *(optional)* | Local offline AI models | `curl -fsSL https://ollama.com/install.sh \| sh` | `brew install ollama` or [ollama.com](https://ollama.com) | [ollama.com](https://ollama.com) or `winget install Ollama.Ollama` |

> **Note:** Python package dependencies (`click`, `rich`, `prompt-toolkit`, `pydantic`, `pydantic-settings`, `httpx`, `cryptography`, `pyyaml`, `aiosqlite`) are installed automatically by `install.sh` or `pip` / `pipx`.

### Linux

Run the one-step installer so `azerox` can be launched directly from any terminal:

```bash
git clone https://github.com/azeroxche4ts/azerox-cli.git
cd azerox-cli
./install.sh
```

Or install with `pipx` / `pip`:

```bash
pipx install git+https://github.com/azeroxche4ts/azerox-cli.git
# or from a cloned repo:
pip install -e .
```

To uninstall the terminal command:

```bash
./install.sh --uninstall
```

### macOS

Using the installer script (adds `azerox` to `~/.local/bin` and updates `~/.zshrc` if needed):

```bash
git clone https://github.com/azeroxche4ts/azerox-cli.git
cd azerox-cli
./install.sh
```

Or install globally with `pipx` (recommended via Homebrew `brew install pipx`):

```bash
pipx install git+https://github.com/azeroxche4ts/azerox-cli.git
```

### Windows

Using **PowerShell** (with `pip` or `pipx`):

```powershell
git clone https://github.com/azeroxche4ts/azerox-cli.git
cd azerox-cli
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

Or install directly with `pipx` / `pip` from GitHub:

```powershell
pipx install git+https://github.com/azeroxche4ts/azerox-cli.git
# or
pip install git+https://github.com/azeroxche4ts/azerox-cli.git
```

> **Tip:** If `.venv\Scripts\Activate.ps1` is blocked by PowerShell execution policy, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` first, or use Command Prompt (`.\.venv\Scripts\activate.bat`).

### Automatic Updates

AZEROX automatically checks GitHub (`main`) on startup and updates itself when new commits are pushed. You can also update manually at any time:

```bash
azerox --update      # Force check & update from CLI
azerox --no-update   # Skip auto-update check for this run
```

Inside the interactive terminal, run `/update`.

## Quick Start

```bash
# Launch interactive terminal
azerox

# Open graphical API key & provider setup
azerox --setup

# One-shot prompt
azerox "Analyze this repository and summarize its architecture"

# Override provider / model / parallel agents
azerox --provider gemini --model gemini-2.5-flash --agents 4

# Direct slash commands
azerox /doctor
azerox /tokens summary
azerox /skills list
```

## Interactive Features & Shortcuts

- **`?` (on empty prompt)** — Show keyboard & command shortcuts immediately.
- **`Alt+M` / `Shift+Tab`** — Cycle execution mode (`plan` → `assisted` → `autonomous`).
- **`Ctrl+T`** — Open UI color theme selector (`crimson`, `cyan`, `emerald`, `amber`, `violet`, `ocean`).
- **`Ctrl+K`** — Open API keys manager.
- **`Ctrl+L` / `/clear`** — Clear conversation and start a new one (clears screen & scrollback and redraws banner).
- **`Ctrl+C`** — Single press aborts active task; double press within 2s exits.
- **Concurrent Task Queue** — Keep typing your next task or slash command while a task runs in the background.
- **Multi-Turn Memory** — Follow-up prompts retain recent conversation context.

## Key Commands

| Command | Description |
| --- | --- |
| `/setup` or `/keys gui` | Open graphical API Key & Provider Setup (including custom sources) |
| `/provider` | Interactive provider selector |
| `/models` / `/model` | Interactive model selector |
| `/mode` | Interactive execution mode selector (`plan`, `assisted`, `autonomous`) |
| `/theme` | Interactive color theme selector (6 themes, persisted) |
| `/skills` | Installed Skills Manager (`list`, `search`, `view`, `enable`, `disable`, `install <path\|git-url>`, `remove`) |
| `/tokens` / `/usage` | Token Manager with per-AI provider/model breakdown, budgets, and reset |
| `/mcp` | Manage external MCP servers (`list`, `add`, `enable`, `disable`, `remove`) |
| `/agents` | List core & catalog agents, search, enable/disable, or run |
| `/doctor` | Check Python, Git, Ollama, SQLite, and provider connectivity |

## API Key Management & Multi-Provider Collaboration

Credentials are stored in an encrypted local vault (`~/.config/azerox/vault.enc` with `0600` permissions) or read from environment variables (`GOOGLE_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `DEEPSEEK_API_KEY`, etc.).

When 2+ cloud API keys are configured, AZEROX automatically distributes specialized agent roles across your keyed providers and falls back across providers on `429` rate limits.
