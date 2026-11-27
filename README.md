# AZEROX — Multi-Agent AI Terminal

AZEROX is a terminal-native multi-agent AI engineering and assistant system for Linux, supporting local **Ollama** models, **OpenAI**, **Anthropic**, **Google Gemini**, **OpenRouter**, **9 built-in presets** (Groq, DeepSeek, Mistral, xAI, Together, Perplexity, Fireworks, Cerebras, NVIDIA NIM), and **custom OpenAI-compatible endpoints**.

Repository: <https://github.com/azeroxche4ts/azerox-cli>

## Installation

Run the one-step installer so `azerox` can be launched directly from any terminal:

```bash
git clone https://github.com/azeroxche4ts/azerox-cli.git
cd azerox-cli
./install.sh
```

Or install with `pipx` / `pip`:

```bash
pipx install .
# or
pip install -e .
```

To uninstall the terminal command:

```bash
./install.sh --uninstall
```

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
