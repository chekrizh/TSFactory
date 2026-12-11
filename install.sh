#!/bin/sh
# TSFactory in one command:
#   curl -LsSf https://raw.githubusercontent.com/chekrizh/TSFactory/main/install.sh | sh
# Installs uv if missing, then tsf, builds its shared environment, and installs the agent skill for every coding
# agent CLI found (Claude Code, Codex, OpenCode). Afterwards open your agent in a folder with data and say
# "use TSFactory to forecast ...". Env: TSF_SOURCE overrides what is installed (default: the latest release tag,
# vX.Y.Z; TSF_SOURCE=git+https://github.com/chekrizh/TSFactory installs main).
set -eu
command -v git >/dev/null 2>&1 || { echo "git is missing: install it first"; exit 1; }
REPO=https://github.com/chekrizh/TSFactory
TAG=$(git ls-remote --tags --refs --sort=-v:refname "$REPO" 'v*' 2>/dev/null | head -n1 | sed 's|.*refs/tags/||')
SOURCE=${TSF_SOURCE:-git+$REPO${TAG:+@$TAG}}

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv (https://docs.astral.sh/uv/)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v c++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then
  case $(uname) in
    Darwin) echo "No C/C++ compiler: run 'xcode-select --install' (some models, such as TiRex-2, need one)" ;;
    *) echo "No C/C++ compiler: install build-essential or g++ (some models, such as TiRex-2, need one)" ;;
  esac
fi

echo "Installing tsf from $SOURCE"
uv tool install --force "$SOURCE"
PATH="$(uv tool dir --bin):$PATH"
tsf setup

found=""
for pair in claude:claude-code codex:codex opencode:opencode; do
  if command -v "${pair%%:*}" >/dev/null 2>&1; then
    tsf skill install --agent "${pair#*:}" --scope user --force
    found=1
  fi
done
[ -n "$found" ] || echo "No coding agent CLI found (claude, codex, opencode): install one, then run" \
  "'tsf skill install --agent <it> --scope user'"

echo
echo "Done. Open your agent in a folder with data and say: use TSFactory to forecast ..."
echo "(or type 'tsf' there). If 'tsf' is not found in a new terminal, run: uv tool update-shell"
