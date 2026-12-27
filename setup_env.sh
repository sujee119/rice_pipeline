#!/usr/bin/env bash
# setup_env.sh - make a separate conda environment for rice_pipeline.py.
#
# It copies the versions of every package the pipeline uses from the environment you use now
# (base), so the new one behaves the same: Python, numpy, pandas, scikit-learn, openpyxl,
# requests, PyTorch with the same CUDA build, transformers and its helpers. Useful extras that
# base has (matplotlib, Jupyter, Biopython ...) are copied too. Then it checks the GPU and runs
# `python rice_pipeline.py check`. Your base environment is not changed.
#
#   bash setup_env.sh                 new environment "rice", versions taken from "base"
#   bash setup_env.sh rice2 myenv     other names: new environment, environment to copy from
#
# Afterwards:  conda activate rice

set -eo pipefail
NEW="${1:-rice}"
SRC="${2:-base}"

if ! command -v conda >/dev/null 2>&1; then
    echo "conda was not found. Open the terminal where you normally run (base) and try again."
    exit 1
fi
eval "$(conda shell.bash hook)"
if conda env list | awk '{print $1}' | grep -qx "$NEW"; then
    echo "A conda environment called '$NEW' already exists."
    echo "Use another name (bash setup_env.sh rice2) or remove it first: conda env remove -n $NEW"
    exit 1
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
VERS="$TMP/versions.txt"

echo "== 1/5 reading package versions from '$SRC'"
conda activate "$SRC"
python - > "$VERS" << 'EOF'
import importlib.metadata as md
import sys
names = ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl", "openpyxl", "requests", "urllib3",
         "torch", "transformers", "tokenizers", "safetensors", "huggingface-hub", "accelerate", "sentencepiece",
         "matplotlib", "seaborn", "ipykernel", "jupyterlab", "notebook", "tqdm", "biopython", "pyfaidx", "pysam",
         "h5py", "pyarrow", "xlrd", "statsmodels"]
print("python", ".".join(map(str, sys.version_info[:3])))
for name in names:
    for spelling in (name, name.replace("-", "_")):
        try:
            print(name, md.version(spelling))
            break
        except md.PackageNotFoundError:
            continue
EOF
conda deactivate
cat "$VERS" | sed 's/^/   /'

have() { awk -v n="$1" '$1==n {print $2}' "$VERS"; }
pin() { v="$(have "$1")"; if [ -n "$v" ]; then echo "$1==$v"; else echo "$1"; fi; }

PY="$(have python)"
echo "== 2/5 creating '$NEW' with Python $PY"
conda create -y -q -n "$NEW" "python=$PY" pip
conda activate "$NEW"
python -m pip install -q --upgrade pip

# every later pip command keeps these versions
: > "$TMP/constraints.txt"
for p in numpy pandas scipy scikit-learn openpyxl requests urllib3 transformers tokenizers safetensors huggingface-hub; do
    v="$(have "$p")"
    [ -n "$v" ] && echo "$p==$v" >> "$TMP/constraints.txt"
done

echo "== 3/5 core packages"
python -m pip install -q -c "$TMP/constraints.txt" \
    "$(pin numpy)" "$(pin pandas)" "$(pin scipy)" "$(pin scikit-learn)" "$(pin openpyxl)" "$(pin requests)"

echo "== 4/5 PyTorch and Hugging Face transformers"
TORCH="$(have torch)"
if [ -n "$TORCH" ] && [[ "$TORCH" == *+* ]]; then
    TAG="${TORCH#*+}"          # e.g. cu130: the CUDA build used in $SRC
    python -m pip install -q "torch==$TORCH" --index-url "https://download.pytorch.org/whl/$TAG" \
        --extra-index-url https://pypi.org/simple
elif [ -n "$TORCH" ]; then
    python -m pip install -q "torch==$TORCH"
else
    echo "   (no PyTorch in $SRC: installing the current CUDA build from PyPI)"
    python -m pip install -q torch
fi
HF=("$(pin transformers)" "$(pin tokenizers)" "$(pin safetensors)" "$(pin huggingface-hub)")
[ -n "$(have accelerate)" ] && HF+=("$(pin accelerate)")
[ -n "$(have sentencepiece)" ] && HF+=("$(pin sentencepiece)")
python -m pip install -q -c "$TMP/constraints.txt" "${HF[@]}"

EXTRAS=()
for p in matplotlib seaborn tqdm biopython pyfaidx pysam h5py pyarrow xlrd statsmodels ipykernel jupyterlab notebook; do
    [ -n "$(have "$p")" ] && EXTRAS+=("$(pin "$p")")
done
if [ "${#EXTRAS[@]}" -gt 0 ]; then
    echo "   extras found in $SRC: ${EXTRAS[*]}"
    python -m pip install -q -c "$TMP/constraints.txt" "${EXTRAS[@]}" || echo "   (some extras failed; not needed by the pipeline)"
fi
if python -c "import ipykernel" 2>/dev/null; then
    python -m ipykernel install --user --name "$NEW" --display-name "Python ($NEW)" >/dev/null && \
        echo "   Jupyter kernel 'Python ($NEW)' added"
fi

echo "== 5/5 checking '$NEW'"
python - << 'EOF' || echo "   (the check itself failed; see the messages above)"
import importlib, sys
print(f"   {'python':17s}{sys.version.split()[0]}")
for name in ["numpy", "pandas", "scipy", "sklearn", "openpyxl", "requests", "torch", "transformers", "tokenizers",
             "safetensors", "huggingface_hub"]:
    try:
        mod = importlib.import_module(name)
        print(f"   {name:17s}{getattr(mod, '__version__', '?')}")
    except Exception as exc:
        print(f"   {name:17s}FAILED: {exc}")
try:
    import torch
    if torch.cuda.is_available():
        dev = torch.cuda.get_device_name(0)
        x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        ok = bool(torch.isfinite((x @ x).float()).all())
        q = torch.randn(1, 8, 4096, 64, device="cuda", dtype=torch.bfloat16)
        torch.nn.functional.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize()
        print(f"   {'GPU':17s}{dev}: bf16 maths {'ok' if ok else 'FAILED'}, attention kernel ok "
              f"({torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.0f} GB)")
    else:
        print(f"   {'GPU':17s}NOT visible to PyTorch (embed and protein-embed would run on the CPU, very slowly)")
except Exception as exc:
    print(f"   {'GPU':17s}check FAILED: {type(exc).__name__}: {exc}")
try:
    importlib.import_module("flash_attn")
    print(f"   {'flash-attn':17s}installed")
except ImportError:
    print(f"   {'flash-attn':17s}not installed (fine: PyTorch's own attention kernel is used)")
EOF

if [ -f rice_pipeline.py ]; then
    echo
    python rice_pipeline.py check
fi
echo
echo "Done. Use it with:   conda activate $NEW"
echo "Then, in your project folder:   python rice_pipeline.py selftest"
