#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Ensure common Rust/Homebrew locations are on PATH.
export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1 && [[ -d "$HOME/.rustup/toolchains" ]]; then
  for tc_bin in "$HOME"/.rustup/toolchains/*/bin; do
    [[ -d "$tc_bin" ]] && export PATH="$tc_bin:$PATH"
  done
fi

OS="$(uname -s)"

ensure_mac_brew_pkg() {
  local bin_name="$1"
  local pkg_name="$2"
  if command -v "$bin_name" >/dev/null 2>&1; then
    return 0
  fi
  if command -v brew >/dev/null 2>&1; then
    echo "Installing $pkg_name via Homebrew..."
    HOMEBREW_NO_INTERACTIVE=1 HOMEBREW_NO_AUTO_UPDATE=1 brew install "$pkg_name"
  else
    echo "Missing $bin_name. Install Homebrew (https://brew.sh) or install $pkg_name manually." >&2
    exit 1
  fi
}

if [[ "$OS" == "Darwin" ]]; then
  if ! xcode-select -p >/dev/null 2>&1; then
    echo "Xcode Command Line Tools are required. Installing..."
    xcode-select --install || true
    echo "Finish the macOS Command Line Tools prompt, then re-run ./start.sh" >&2
    exit 1
  fi
  ensure_mac_brew_pkg node node
  ensure_mac_brew_pkg cmake cmake
  ensure_mac_brew_pkg llama-server llama.cpp
  if ! command -v cargo >/dev/null 2>&1; then
    echo "Installing Rust toolchain via rustup..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
else
  for cmd in node npm cargo cmake; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      echo "Missing required tool: $cmd. Install Node.js 18+, Rust (rustup.rs), and CMake, then re-run ./start.sh." >&2
      exit 1
    fi
  done
fi

if [[ ! -x node_modules/.bin/tauri ]]; then
  echo "Installing JavaScript dependencies..."
  npm install
fi

case "${1:-}" in
  --test)
    echo "Running TableSide AI tests & build check..."
    exec npm test
    ;;
  --build)
    echo "Building native TableSide AI bundle..."
    npm run tauri build
    if [[ "$OS" == "Darwin" ]] && [[ -d "src-tauri/target/release/bundle/macos/TableSide AI.app" ]]; then
      echo "Opening TableSide AI.app..."
      open "src-tauri/target/release/bundle/macos/TableSide AI.app"
    fi
    exit 0
    ;;
  "")
    echo "Starting TableSide AI..."
    exec npm run tauri dev
    ;;
  *)
    echo "Usage: ./start.sh [--build | --test]" >&2
    exit 2
    ;;
esac
