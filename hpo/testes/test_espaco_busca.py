"""Corte do grader em degraus, cache pelo valor efetivo e produção fora da faixa."""

import pytest

from espaco_busca import (arredondar_grading, dentro_dos_limites, parametros_do_estagio,
                          params_efetivos)


@pytest.mark.parametrize("proposto, efetivo", [
    (0.26, 0.3), (0.25, 0.3), (0.34, 0.3), (0.36, 0.4), (0.6, 0.6), (0.62, 0.6),
    (0.58, 0.6), (0.55, 0.6), (0.65, 0.7), (0.95, 1.0), (0.99, 1.0), (0.1, 0.3),
])
def test_arredonda_para_o_degrau_mais_proximo(proposto, efetivo):
    assert arredondar_grading(proposto) == efetivo


def test_params_efetivos_so_mexe_no_corte_do_grader():
    params = {"grading_aprovacao": 0.62, "threshold_similarity": 0.713, "k_docs": 30}
    assert params_efetivos(params) == {"grading_aprovacao": 0.6,
                                       "threshold_similarity": 0.713, "k_docs": 30}
    assert params["grading_aprovacao"] == 0.62   # não altera o original


def test_dentro_dos_limites(monkeypatch):
    import espaco_busca

    monkeypatch.setitem(espaco_busca.LIMITES, "threshold_similarity", (0.65, 0.78))
    assert dentro_dos_limites({"threshold_similarity": 0.7}, ["threshold_similarity"])
    assert not dentro_dos_limites({"threshold_similarity": 0.9}, ["threshold_similarity"])


# ------------------------------------------------------------------ otimizador --
def _objetivo_que_conta(chamadas, score=0.5):
    def objetivo(params):
        chamadas.append(dict(params))
        return score, {"score_medio": score, "erro_padrao": 0.01, "metrica_score": "f1_contexto",
                       "metricas": {"f1_contexto": {"media": score, "erro_padrao": 0.01}}}
    return objetivo


def test_cache_de_avaliacao_usa_o_valor_efetivo(hpo):
    chamadas = []
    otimizador = hpo.OtimizadorEmEstagios(
        _objetivo_que_conta(chamadas), trials={},
        metrica_por_estagio={"limiares": "f1_contexto", "topk": "f1_contexto",
                             "llm": "f1_contexto"})
    otimizador._metrica = "f1_contexto"
    base = dict(hpo.PARAMETROS_BASE)

    otimizador._avaliar({**base, "grading_aprovacao": 0.62})
    otimizador._avaliar({**base, "grading_aprovacao": 0.58})   # mesmo degrau, 0.6
    otimizador._avaliar({**base, "grading_aprovacao": 0.66})   # outro degrau, 0.7

    assert [c["grading_aprovacao"] for c in chamadas] == [0.62, 0.66]  # objetivo vê o proposto
    assert [h["params"]["grading_aprovacao"] for h in otimizador.historico] == [0.6, 0.7]


def test_objetivo_grava_proposto_e_efetivo(hpo):
    from test_recusa_metricas import SAIDA_RESPOSTA, _executor, _item

    executor = _executor(hpo, [SAIDA_RESPOSTA])
    vistos = []
    executor.construir_grafo = lambda params: vistos.append(params["grading_aprovacao"])
    objetivo = hpo.criar_funcao_objetivo(executor, [_item(0)],
                                         contexto={"param_otimizado": "limiares"})

    _, resumo = objetivo({**hpo.PARAMETROS_BASE, "grading_aprovacao": 0.26})

    assert vistos == [0.3]   # o grafo roda com o degrau
    assert resumo["grading_aprovacao_proposto"] == 0.26
    assert resumo["grading_aprovacao_efetivo"] == 0.3


def test_producao_fora_da_faixa_nao_entra_no_gp(hpo, monkeypatch):
    registrados = []

    class GPGravador(hpo.OtimizadorBayesianoGP):
        def registrar(self, params, score, erro_padrao=0.0):
            registrados.append(dict(params))
            super().registrar(params, score, erro_padrao)

    monkeypatch.setattr(hpo, "OtimizadorBayesianoGP", GPGravador)
    monkeypatch.setitem(hpo.LIMITES, "threshold_similarity", (0.65, 0.78))
    assert hpo.PARAMETROS_BASE["threshold_similarity"] == 0.9

    chamadas = []
    otimizador = hpo.OtimizadorEmEstagios(
        _objetivo_que_conta(chamadas), trials={"limiares": 3}, estagios=["limiares"],
        metrica_por_estagio={"limiares": "f1_contexto", "topk": "f1_contexto",
                             "llm": "f1_contexto"})
    otimizador.otimizar_estagio("limiares", parametros_do_estagio("limiares"))

    assert chamadas[0]["threshold_similarity"] == 0.9          # produção avaliada
    assert len(registrados) == 3                                 # só os 3 trials no GP
    assert all(0.65 <= p["threshold_similarity"] <= 0.78 for p in registrados)
    decisao = otimizador.decisoes[-1]
    assert decisao["producao_no_gp"] is False
    assert decisao["valores_producao"]["threshold_similarity"] == 0.9
