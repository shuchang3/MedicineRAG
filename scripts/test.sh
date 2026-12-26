#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
export PGOPTIONS="-c default_transaction_read_only=on"
unset RUN_AGENT_LIVE RUN_P3_DEEPSEEK RUN_LOCAL_RAG RUN_API_LOCAL
export API_PRELOAD=false
case "${1:-offline}" in
  offline|api)
    export PYTHON_DOTENV_DISABLED=1 DEEPSEEK_API_KEY="" RAG_P6_LOCAL=0
    pattern='test_*.py'
    if [[ "${1:-}" == api ]]; then pattern='test_api.py'; fi
    "$python_bin" -m unittest discover -s tests -p "$pattern"
    ;;
  api-local)
    export RUN_API_LOCAL=1 RAG_ENABLED=1 RAG_AGENTIC_ENABLED=1 DEEPSEEK_API_KEY=""
    export RAG_P6_LOCAL=1 RAG_P6_RERANK=0
    "$python_bin" -m unittest discover -s tests -p test_api.py -k LocalApi -v
    ;;
  local)
    export RUN_LOCAL_RAG=1 RAG_ENABLED=1 DEEPSEEK_API_KEY=""
    "$python_bin" -m unittest discover -s tests -p 'test_agentic_live.py' -v
    ;;
  live)
    [[ "${2:-}" == "--public-only" ]] || { echo 'Paid API calls require live --public-only'; exit 2; }
    export RUN_AGENT_LIVE=1 RAG_AGENTIC_ENABLED=1 RAG_ENABLED=1 RAG_RETRY_DEMO=1
    export RAG_P6_ENABLED=1 RAG_P6_LOCAL=0
    "$python_bin" -m unittest discover -s tests -p test_server.py -k LiveAgentTest -v
    ;;
  *) echo "usage: bash scripts/test.sh {offline|api|api-local|local|live --public-only}"; exit 2 ;;
esac
