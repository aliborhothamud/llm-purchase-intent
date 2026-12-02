#!/bin/sh
# Cria (uma vez) o venv da pesquisa em ~/.cache/pesquisa-ssr/venv e baixa o modelo de embedding.
set -e
V="$HOME/.cache/pesquisa-ssr/venv"
if [ ! -x "$V/bin/python" ]; then
  python3 -m venv "$V"
  "$V/bin/pip" install -q -r "$(dirname "$0")/requirements.txt"
fi
"$V/bin/python" -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/paraphrase-multilingual-mpnet-base-v2')" 2>/dev/null
echo "$V/bin/python"
