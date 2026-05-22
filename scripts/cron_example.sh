#!/bin/bash
# =============================================================================
# cron_example.sh — Annotated cron template for the Modelling Results Agent
#
# Copy this file to your scheduler of choice (cron, systemd timer, Airflow,
# GitHub Actions schedule, Lambda, etc.) and adjust the paths and variables.
#
# This script is NOT run directly by the agent — it is reference material
# showing a production-ready wrapper around run_scheduled.py.
#
# Weekly BAU cron (runs every Monday at 07:00 UTC, analyses the previous week):
#   0 7 * * 1  /path/to/scripts/cron_example.sh >> /var/log/rag_agent.log 2>&1
# =============================================================================

set -euo pipefail

# ── 1. Paths ─────────────────────────────────────────────────────────────────
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PYTHON="${REPO_ROOT}/.venv/bin/python"   # adjust if using conda or system Python
LOG_DIR="${REPO_ROOT}/logs"
mkdir -p "${LOG_DIR}"

# ── 2. Timestamp for log file rotation ───────────────────────────────────────
TIMESTAMP="$(date -u '+%Y%m%d_%H%M%S')"
LOG_FILE="${LOG_DIR}/agent_${TIMESTAMP}.log"

echo "[${TIMESTAMP}] Starting Modelling Results Agent" | tee -a "${LOG_FILE}"

# ── 3. Load environment variables ────────────────────────────────────────────
# The .env file at the repo root drives all run-time configuration.
# Variables set here override those in .env (shell env takes precedence).
#
# Minimum required variable:
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"   # must be set in the shell or injected by the CI/CD system

# Run mode: blank / bau = standard weekly run.  Change to "backfill" to
# re-process a range of historical periods (set BACKFILL_START / BACKFILL_END).
export RUN_MODE="${RUN_MODE:-bau}"

# Optional: force a specific period (YYWW).  Leave blank to auto-detect.
export RUN_PERIOD="${RUN_PERIOD:-}"

# Reviewer ID for review mode (eliminates the interactive initials prompt).
export REVIEWER_ID="${REVIEWER_ID:-}"

# ── 4. Validate required configuration ───────────────────────────────────────
if [[ -z "${ANTHROPIC_API_KEY}" ]]; then
    echo "ERROR: ANTHROPIC_API_KEY is not set. Aborting." | tee -a "${LOG_FILE}"
    exit 1
fi

# ── 5. Run the agent ─────────────────────────────────────────────────────────
cd "${REPO_ROOT}"
"${VENV_PYTHON}" scripts/run_scheduled.py 2>&1 | tee -a "${LOG_FILE}"
EXIT_CODE="${PIPESTATUS[0]}"

# ── 6. Post-run logging ───────────────────────────────────────────────────────
FINISH_TIME="$(date -u '+%Y%m%d_%H%M%S')"
if [[ "${EXIT_CODE}" -eq 0 ]]; then
    echo "[${FINISH_TIME}] Agent run completed successfully (exit 0)." | tee -a "${LOG_FILE}"
else
    echo "[${FINISH_TIME}] Agent run FAILED with exit code ${EXIT_CODE}." | tee -a "${LOG_FILE}"
    # ── Optional: send an alert email or Slack notification on failure ────
    # Uncomment and configure one of the examples below:
    #
    # mail -s "RAG Agent failed (exit ${EXIT_CODE})" ops@example.com < "${LOG_FILE}"
    #
    # curl -s -X POST "${SLACK_WEBHOOK_URL}" \
    #   -H 'Content-type: application/json' \
    #   --data "{\"text\":\"RAG Agent failed with exit ${EXIT_CODE}. See ${LOG_FILE}\"}"
fi

# ── 7. Log rotation — keep last 30 log files ─────────────────────────────────
find "${LOG_DIR}" -name 'agent_*.log' -type f | sort | head -n -30 | xargs --no-run-if-empty rm -f

exit "${EXIT_CODE}"
