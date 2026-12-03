#!/usr/bin/env bash
# Installs requirements.txt, then the pyg-lib wheel that matches the installed torch / CUDA build.
# Uses `uv pip` when uv is available (e.g. inside a uv venv), otherwise `python -m pip`.
set -euo pipefail
cd "$(dirname "$0")"

if command -v uv >/dev/null 2>&1; then PIP=(uv pip); else PIP=(python -m pip); fi

"${PIP[@]}" install -r requirements.txt

# e.g. torch 2.14.0 + CUDA 13.0 -> https://data.pyg.org/whl/torch-2.14.0+cu130.html
TORCH=$(python -c "import torch; print(torch.__version__.split('+')[0])")
VARIANT=$(python -c "import torch; c = torch.version.cuda; print('cu' + c.replace('.', '') if c else 'cpu')")
URL="https://data.pyg.org/whl/torch-${TORCH}+${VARIANT}.html"
if ! curl -sfI "$URL" >/dev/null; then   # patch releases share the x.y.0 wheels
    URL="https://data.pyg.org/whl/torch-${TORCH%.*}.0+${VARIANT}.html"
fi
echo "Installing pyg-lib from $URL"
"${PIP[@]}" install pyg-lib -f "$URL"
python -c "import torch, torch_geometric, pyg_lib; print('torch', torch.__version__, '| PyG', torch_geometric.__version__, '| pyg-lib', pyg_lib.__version__)"
