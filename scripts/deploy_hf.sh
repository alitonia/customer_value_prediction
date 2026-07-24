#!/usr/bin/env bash
# Assemble a Hugging Face Spaces (Streamlit SDK) deployment folder.
#
# Usage: bash scripts/deploy_hf.sh
# Then push the contents of dist/hf_space/ to your HF Space repo (see steps printed at the end).
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
OUT="$ROOT/dist/hf_space"

echo "=== Assembling HF Space in $OUT ==="
rm -rf "$OUT"
mkdir -p "$OUT/models" "$OUT/data/processed"

# App + model artifacts
cp app.py "$OUT/app.py"
cp models/best_model.joblib "$OUT/models/best_model.joblib"
cp data/processed/preprocessor.joblib "$OUT/data/processed/preprocessor.joblib"

# Minimal runtime requirements (only what the app imports)
cat > "$OUT/requirements.txt" <<'EOF'
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.2.0
xgboost>=1.7.0
shap>=0.44.0
streamlit>=1.22.0
EOF

# HF Spaces README — the YAML frontmatter configures the Streamlit SDK
cat > "$OUT/README.md" <<'EOF'
---
title: E-Commerce Order Value Predictor
emoji: 🛒
colorFrom: gray
colorTo: red
sdk: streamlit
sdk_version: 1.59.1
app_file: app.py
pinned: false
license: mit
---

# E-Commerce Order Value Predictor

Predicts the monetary value of an e-commerce order from customer profile,
session behavior, and cart contents. XGBoost trained on the Olist Brazilian
E-Commerce dataset, enriched with value-conditioned synthetic behavioral data.

The estimate updates live as you adjust the inputs, with a SHAP breakdown of
the factors driving each prediction.
EOF

echo ""
echo "=== Done. Next steps ==="
echo "1. Create a Space:  https://huggingface.co/new-space   (Space SDK: Streamlit)"
echo "2. Clone it:        git clone https://huggingface.co/spaces/<YOU>/<SPACE>"
echo "3. Copy the files:  cp -r $OUT/. <SPACE>/"
echo "4. Push:            cd <SPACE> && git add . && git commit -m 'Deploy app' && git push"
echo ""
echo "Your live URL will be: https://huggingface.co/spaces/<YOU>/<SPACE>"
