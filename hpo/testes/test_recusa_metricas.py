"""Recusa vale 0 em todas as métricas da resposta; score segue o estágio."""

import pytest

from metrica_bertscore import AvaliadorBERTScore
from metricas_eli5 import avaliar_eli5

REFERENCIAS = ["No documents were found because the sky is blue due to scattering.",
               "The sky looks blue because air scatters short wavelengths more."]
MENSAGEM = "No documents or sufficient context were found to answer this question."
OURO = [["Rayleigh scattering"]]


def test_mensagem_de_recusa_pontuaria_acima_de_zero_sem_a_regra():
    # é o motivo da regra: ROUGE e F1 dão nota à própria mensagem de recusa
    m = avaliar_eli5(MENSAGEM, REFERENCIAS, recuperados=["Rayleigh scattering"],
                     conjuntos_ouro=OURO)
    assert m["rouge_l"] > 0 and m["f1"] > 0 and m["kilt_rl"] > 0 and m["kilt_f1"] > 0


def test_recusa_zera_todas_as_metricas_da_resposta():
    m = avaliar_eli5(MENSAGEM, REFERENCIAS, recuperados=["Rayleigh scattering"],
                     conjuntos_ouro=OURO, recusa=True)
    for chave in ("rouge_l", "f1", "em", "kilt_rl", "kilt_f1", "rouge_1_stem",
                  "rouge_l_stem"):
        assert m[chave] == 0.0, chave


class _BERTScoreSemModelo(AvaliadorBERTScore):
    def _carregar(self):
        raise AssertionError("recusa não pode carregar nem chamar o modelo")


def test_bertscore_da_recusa_e_zero_sem_chamar_o_modelo():
    notas = _BERTScoreSemModelo().pontuar([MENSAGEM, ""], [REFERENCIAS, REFERENCIAS],
                                          zerar=[True, False])
    assert [n["bertscore"] for n in notas] == [0.0, 0.0]   # recusa e resposta vazia


# ------------------------------------------------------------- função objetivo --
class _BERTScoreFixo:
    """0,7 para toda resposta não zerada; registra o que recebeu."""

    def pontuar(self, respostas, referencias, zerar):
        return [{"bertscore": 0.0 if z else 0.7, "bertscore_bruto": 0.0 if z else 0.7,
                 "bertscore_truncado_resposta": False,
                 "bertscore_truncado_referencia": False} for z in zerar]

    def info(self):
        return {"modelo": "falso"}


def _executor(hpo, saidas):
    """ExecutorRAG sem índice nem LLM: responder() devolve as saídas dadas."""
    executor = object.__new__(hpo.ExecutorRAG)
    executor.dataset = "eli5"
    executor.metrica = None
    executor.metrica_por_estagio = {"limiares": "f1_contexto", "topk": "f1_contexto",
                                    "llm": "bertscore"}
    executor.bertscore = _BERTScoreFixo()
    executor.retentativas_questao = 0
    executor.instalar_llm = lambda params: None
    executor.construir_grafo = lambda params: None
    fila = list(saidas)
    executor.responder = lambda app, pergunta: fila.pop(0)
    return executor


def _item(i):
    return {"id": f"q{i}", "type": "pergunta_curta", "level": "-", "question": "Why?",
            "answer": REFERENCIAS[0], "answers": REFERENCIAS,
            "gold_sets": OURO, "supporting_titles": ["Rayleigh scattering"]}


SAIDA_RESPOSTA = {"answer": "Air scatters blue light more than red light.",
                  "titulos": ["Rayleigh scattering", "Ocean"], "recusa": False,
                  "reprovada": False, "search_method": "similarity_threshold", "n_docs": 2}
SAIDA_RECUSA = {"answer": MENSAGEM, "titulos": [], "recusa": True, "reprovada": False,
                "search_method": "mmr", "n_docs": 0}


@pytest.mark.parametrize("estagio, chave", [("limiares", "f1_contexto"), ("llm", "bertscore")])
def test_objetivo_usa_a_metrica_do_estagio_e_zera_a_recusa(hpo, estagio, chave):
    executor = _executor(hpo, [SAIDA_RESPOSTA, SAIDA_RECUSA])
    objetivo = hpo.criar_funcao_objetivo(executor, [_item(0), _item(1)],
                                         contexto={"param_otimizado": estagio})

    score, resumo = objetivo({})

    resposta, recusa = resumo["perguntas"]
    assert resumo["metrica_score"] == ("f1_contexto" if estagio == "limiares" else "bertscore")
    assert resposta["score"] == pytest.approx(resposta[chave]) and resposta["score"] > 0
    assert recusa["recusa"] is True and recusa["score"] == 0.0
    for chave_resposta in ("rouge_l", "f1", "em", "kilt_rl", "kilt_f1", "bertscore",
                           "f1_contexto", "precisao_contexto", "recall_contexto"):
        assert recusa[chave_resposta] == 0.0, chave_resposta
    assert score == pytest.approx(resposta[chave] / 2)
    # todas as métricas continuam gravadas em média, com erro padrão
    assert set(resumo["metricas"]) >= {"rougel", "f1", "kilt_rl", "bertscore", "f1_contexto"}
    assert resumo["metricas"][resumo["metrica_score"]]["media"] == pytest.approx(score)
    assert resumo["n_recusas"] == 1
