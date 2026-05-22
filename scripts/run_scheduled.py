"""
Scheduled entry point for the Modelling Results AI Agent.

Why this file exists (Backlog #22)
-----------------------------------
The CLI entry point ``src/agent/main.py`` is designed for interactive developer
use: you pass flags, it runs once, it exits.  That works perfectly for ad-hoc
analysis but is inconvenient for a weekly scheduled job where no human is
present to type flags.

``run_scheduled.py`` solves this by being the single file a scheduler calls.
All runtime behaviour is controlled entirely through ``.env`` (or environment
variables injected by the scheduler), so the cron / systemd / Airflow / Lambda
invocation needs no arguments at all:

    ``python scripts/run_scheduled.py``

That is the entire scheduled command.  Everything else — which period to
analyse, whether to backfill, which mode to run — comes from the environment.

How configuration flows
-----------------------
1. ``.env`` (or the scheduler's environment) sets one or more of:
     RUN_MODE          bau | backfill | leaderboard | review  (blank = bau)
     RUN_PERIOD        YYWW period (blank = auto current_week - 1)
     BACKFILL_START    YYWW start of backfill range
     BACKFILL_END      YYWW end of backfill range
     REVIEWER_ID       analyst ID for review mode (blank = interactive prompt)
     ANTHROPIC_API_KEY required for all LLM calls

2. ``main.py`` reads these env vars via ``python-dotenv`` before ``argparse``,
   so CLI flags and env vars are merged — CLI always wins when both are given.

3. ``run_scheduled.py`` calls ``main()`` directly, so all of main.py's logic
   (leaderboard short-circuit, backfill loop, HITL review) works identically.

Usage examples
--------------
Weekly BAU run (auto-detects last week's period):
    $ RUN_MODE=bau python scripts/run_scheduled.py

Specific period (e.g. for a re-run or backfill):
    $ RUN_PERIOD=2521 python scripts/run_scheduled.py

Backfill a range (e.g. first full year of data):
    $ RUN_MODE=backfill BACKFILL_START=2501 BACKFILL_END=2552 \\
      python scripts/run_scheduled.py

Print leaderboard only (no LLM call — safe to run more frequently):
    $ RUN_MODE=leaderboard python scripts/run_scheduled.py

See also
--------
``scripts/cron_example.sh`` — annotated shell script showing how to invoke
this file from cron, including log rotation and error alerting.
"""

import sys
from pathlib import Path

# Ensure the ``src/`` directory is on the path so ``agent.*`` and ``data.*``
# imports resolve correctly when this script is invoked directly (i.e. not via
# ``python -m``).  Using parents[1] (repo_root/src) matches the layout assumed
# by all other entry points.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.main import main  # noqa: E402

if __name__ == "__main__":
    main()
