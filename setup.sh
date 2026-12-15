#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-cuda}" in
  cpu) build=cpu; cfg=smoke ;;
  cuda) build=cu126; cfg=a4000 ;;
  *) echo "Use bash setup.sh cpu or bash setup.sh cuda"; exit 2 ;;
esac
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "torch==2.7.1+$build" "torchvision==0.22.1+$build" --index-url "https://download.pytorch.org/whl/$build"
python -m pip install -r requirements.txt
python -m pip check
python -m mstg env --config "configs/$cfg.yaml"
python -m pytest -q
