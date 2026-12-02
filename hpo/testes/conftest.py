"""
Configuração comum dos testes do HPO.

Os testes rodam sem LLM e sem índice FAISS. Rode a partir de hpo/:

    python -m pytest            # testes rápidos
    python -m pytest -m lento   # só os lentos (baixam modelos)

Os testes que importam GraphState_full.py precisam da pilha do servidor
(torch, langchain, ragas); sem ela, são pulados com o motivo no relatório.
"""

import sys
from pathlib import Path

import pytest

PASTA_HPO = Path(__file__).resolve().parents[1]
RAIZ_REPO = PASTA_HPO.parent

# hpo/ e a raiz do repositório no caminho de import, como no run_hpo_eli5.sh
for caminho in (str(RAIZ_REPO), str(PASTA_HPO)):
    if caminho not in sys.path:
        sys.path.insert(0, caminho)


@pytest.fixture(scope="session")
def gs():
    """Módulo GraphState_full da raiz; pula o teste se a pilha pesada faltar."""
    try:
        import GraphState_full
    except ImportError as erro:
        pytest.skip(f"GraphState_full não importa neste ambiente: {erro}")
    return GraphState_full
