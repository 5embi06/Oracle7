#!/usr/bin/env bash
# One-command run: install deps (if needed) and start Ollama PDF chat app.
set -e
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
VENV="${ROOT}/.venv"
APP="${ROOT}/Chatbot-AIEB/chat_with_pdf_ollama_with_history.py"

if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q -r Chatbot-AIEB/requirements.txt
"$VENV/bin/streamlit" run "$APP" --server.headless true
