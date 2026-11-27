#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"
USER_BIN_DIR="${HOME}/.local/bin"
SYSTEM_BIN_DIR="/usr/local/bin"

TARGET_DIR="${USER_BIN_DIR}"
MODE="install"

usage() {
    cat <<EOF
Usage: ./install.sh [OPTIONS]

Install AZEROX so you can run \`azerox\` directly from any terminal.

Options:
  --system      Install symlink into ${SYSTEM_BIN_DIR} instead of ${USER_BIN_DIR}
  --uninstall   Remove the \`azerox\` symlink from ${USER_BIN_DIR} (or ${SYSTEM_BIN_DIR} with --system)
  -h, --help    Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --system)
            TARGET_DIR="${SYSTEM_BIN_DIR}"
            shift
            ;;
        --uninstall)
            MODE="uninstall"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

TARGET_LINK="${TARGET_DIR}/azerox"

if [[ "${MODE}" == "uninstall" ]]; then
    if [[ -L "${TARGET_LINK}" || -f "${TARGET_LINK}" ]]; then
        rm -f "${TARGET_LINK}"
        echo "Removed ${TARGET_LINK}"
    else
        echo "Nothing to remove at ${TARGET_LINK}"
    fi
    exit 0
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 is required but not found in PATH." >&2
    exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
    echo "Creating virtual environment at ${VENV_DIR}..."
    python3 -m venv --system-site-packages "${VENV_DIR}"
fi

echo "Installing azerox in editable mode..."
if ! "${VENV_DIR}/bin/pip" install --no-build-isolation --no-deps -e "${SCRIPT_DIR}" >/dev/null 2>&1; then
    "${VENV_DIR}/bin/pip" install -e "${SCRIPT_DIR}"
fi

mkdir -p "${TARGET_DIR}"
ln -sf "${VENV_DIR}/bin/azerox" "${TARGET_LINK}"
echo "Linked ${TARGET_LINK} -> ${VENV_DIR}/bin/azerox"

# Ensure ~/.local/bin is in PATH for user installs
if [[ "${TARGET_DIR}" == "${USER_BIN_DIR}" ]]; then
    PATH_LINE='export PATH="$HOME/.local/bin:$PATH"'
    for rc in "${HOME}/.bashrc" "${HOME}/.zshrc"; do
        if [[ -f "${rc}" ]] && ! grep -qE '(\.local/bin|\$HOME/\.local/bin)' "${rc}"; then
            printf '\n# Added by AZEROX installer\n%s\n' "${PATH_LINE}" >> "${rc}"
            echo "Added ${USER_BIN_DIR} to PATH in ${rc}"
        fi
    done

    if [[ ":${PATH}:" != *":${USER_BIN_DIR}:"* ]]; then
        export PATH="${USER_BIN_DIR}:${PATH}"
        echo "Note: Open a new terminal or run 'export PATH=\"\$HOME/.local/bin:\$PATH\"' in your current shell."
    fi
fi

echo "Verified: $(${TARGET_LINK} --version)"
echo "Installation complete. Run 'azerox' from any terminal."
