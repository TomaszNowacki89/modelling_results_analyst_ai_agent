import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.agent import ModellingAgent


def main() -> None:
    ModellingAgent().run()


if __name__ == "__main__":
    main()
