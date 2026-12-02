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


@pytest.fixture(scope="session")
def hpo(gs):
    """Módulo hpo_rag_full (importa GraphState_full, langgraph e o FAISS do langchain)."""
    try:
        import hpo_rag_full
    except ImportError as erro:
        pytest.skip(f"hpo_rag_full não importa neste ambiente: {erro}")
    return hpo_rag_full


class LojaFalsa:
    """Vectorstore mínimo: devolve os mesmos documentos para qualquer vetor."""

    def __init__(self, documentos):
        self.documentos = documentos

    def similarity_search_by_vector(self, embedding, k=4, fetch_k=20, **kwargs):
        return self.documentos[:k]

    def similarity_search_with_score_by_vector(self, embedding, k=4, fetch_k=20, **kwargs):
        # distância crescente: o primeiro é o mais parecido
        return [(d, 0.1 * i) for i, d in enumerate(self.documentos[:k])]

    def max_marginal_relevance_search_by_vector(self, embedding, k=4, fetch_k=20,
                                                lambda_mult=0.5, **kwargs):
        return self.documentos[:k]

    def _select_relevance_score_fn(self):
        return lambda distancia: 1.0 - distancia


@pytest.fixture
def documentos_kilt():
    """Chunks no formato do índice do ELI5: título da página em metadata['titulo']."""
    from langchain_core.documents import Document

    return [
        Document(page_content=f"Text about topic {i}.",
                 metadata={"titulo": f"Page {i}", "arquivo_origem": ""})
        for i in range(3)
    ]
