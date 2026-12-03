#!/usr/bin/env bash
# Run a command inside the Linux test container (Python 3.11, numpy 1.26.4), from the repo root.
# Build the image once:  docker build -t gg-linux docker
# Examples (Git Bash):
#   bash docker/gg.sh python validate_submission.py agents/student_agent.py
#   bash docker/gg.sh python simulator.py --player_1 random_agent --player_2 student_agent --autoplay --strict
#   bash docker/gg.sh /usr/bin/time -v python simulator.py --player_1 random_agent --player_2 student_agent --autoplay
#   bash docker/gg.sh python experiments/match.py experiments/players/ab_e3.py experiments/players/ab_e2.py 60 3000
REPO="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"   # pwd -W: Windows path for Docker Desktop
MSYS_NO_PATHCONV=1 docker run --rm -v "$REPO":/work -w /work gg-linux "$@"
