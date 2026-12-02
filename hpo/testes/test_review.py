"""Revisão (RAGAS): nota 0,00 vale; só exceção ou NaN repetem a chamada."""

import math

import pytest


class _Embeddings:
    def __init__(self, *args, **kwargs):
        pass


def _metrica_falsa(respostas):
    """Classe no lugar de uma métrica do RAGAS que devolve `respostas` em ordem."""

    class Metrica:
        chamadas = 0

        def __init__(self, *args, **kwargs):
            pass

        def single_turn_score(self, sample):
            valor = respostas[Metrica.chamadas]
            Metrica.chamadas += 1
            if isinstance(valor, Exception):
                raise valor
            return valor

    return Metrica


@pytest.fixture
def review_sem_llm(gs, monkeypatch):
    """Isola _notas_review do Ollama e do download de embeddings."""
    monkeypatch.setattr(gs, "HuggingFaceEmbeddings", _Embeddings)
    monkeypatch.setattr(gs, "LangchainEmbeddingsWrapper", _Embeddings)
    monkeypatch.setattr(gs, "verificar_se_modelo_esta_ativo", lambda nome: False)

    def instalar(ar, cu):
        relevancia, utilizacao = _metrica_falsa(ar), _metrica_falsa(cu)
        monkeypatch.setattr(gs, "ResponseRelevancy", relevancia)
        monkeypatch.setattr(gs, "ContextUtilization", utilizacao)
        return relevancia, utilizacao

    return instalar


def _estado(gs):
    from langchain_core.documents import Document

    return gs.GraphState(question="q", model_id="gemma4:26b", answer="a",
                         search_method="Similarity",
                         documents=[Document(page_content="Title: X\n\nDescription: y")])


def test_nota_zero_e_aceita_na_primeira_chamada(gs, review_sem_llm):
    relevancia, utilizacao = review_sem_llm(ar=[0.0], cu=[0.0])

    nota_cu, nota_ar = gs._notas_review(_estado(gs), "modelo-falso")

    assert (nota_cu, nota_ar) == (0.0, 0.0)
    assert relevancia.chamadas == 1 and utilizacao.chamadas == 1


def test_excecao_e_nan_repetem_a_chamada(gs, review_sem_llm):
    relevancia, utilizacao = review_sem_llm(
        ar=[RuntimeError("ollama caiu"), float("nan"), 0.93],
        cu=[float("nan"), 0.0],
    )

    nota_cu, nota_ar = gs._notas_review(_estado(gs), "modelo-falso")

    assert nota_ar == pytest.approx(0.93) and relevancia.chamadas == 3
    assert nota_cu == 0.0 and utilizacao.chamadas == 2


def test_sem_nota_depois_das_tentativas_fica_none(gs, review_sem_llm):
    review_sem_llm(ar=[float("nan")] * 4, cu=[RuntimeError("x")] * 6)

    nota_cu, nota_ar = gs._notas_review(_estado(gs), "modelo-falso")

    assert nota_cu is None and nota_ar is None


@pytest.mark.parametrize("nota_cu, nota_ar, aprovada", [
    (0.95, 0.95, True),
    (0.9, 0.9, True),
    (0.95, 0.0, False),      # AR zero reprova, sem nova chance
    (0.0, 0.99, False),      # CU abaixo do mínimo reprova
    (None, 0.99, False),     # nota que não saiu reprova
    (0.99, None, False),
])
def test_regra_de_aprovacao(gs, nota_cu, nota_ar, aprovada):
    assert gs.revisao_aprovada(nota_cu, nota_ar) is aprovada


def test_no_grava_notas_e_aresta_decide(gs, review_sem_llm):
    review_sem_llm(ar=[0.95], cu=[0.2])
    estado = _estado(gs)

    saida = gs.review_notas_node(estado, "modelo-falso")
    assert saida == {"nota_cu": 0.2, "nota_ar": 0.95}

    estado = estado.model_copy(update=saida)
    assert gs.decidir_review(estado) == "MMR"   # Similarity reprovada desce para MMR
    assert not math.isnan(estado.nota_ar)
