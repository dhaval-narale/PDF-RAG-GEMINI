#!/usr/bin/env bash
set -euo pipefail

# From project root:
python3 -m venv venv
source venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

echo
echo "✅ Setup complete."
echo "Create a .env file with: GEMINI_API_KEY=<your_key>"
echo "Run: source venv/bin/activate && streamlit run app.py"
