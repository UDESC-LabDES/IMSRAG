"""--metrica-por-estagio, --metrica e o cache de avaliações por métrica."""

import argparse

import pytest


def _args(**kw):
    base = {"dataset": "eli5", "metrica": None, "metrica_por_estagio": None}
    base.update(kw)
    return argparse.Namespace(**base)


def test_padrao_do_eli5(hpo):
    assert hpo.resolver_metricas(_args()) == {
        "limiares": "f1_contexto", "topk": "f1_contexto", "llm": "bertscore"}


def test_metrica_unica_reproduz_a_rodada_antiga(hpo):
    assert set(hpo.resolver_metricas(_args(metrica="rougel")).values()) == {"rougel"}


def test_hotpot_continua_com_f1(hpo):
    assert set(hpo.resolver_metricas(_args(dataset="hotpot")).values()) == {"f1"}


@pytest.mark.parametrize("kw", [
    {"metrica": "rougel", "metrica_por_estagio": "limiares=f1,topk=f1,llm=f1"},
    {"metrica_por_estagio": "limiares=f1_contexto,topk=f1_contexto"},       # falta llm
    {"metrica_por_estagio": "limiares=xyz,topk=f1,llm=f1"},                 # métrica inválida
    {"dataset": "hotpot", "metrica_por_estagio": "limiares=f1,topk=em,llm=f1"},
])
def test_combinacoes_invalidas(hpo, kw):
    with pytest.raises(SystemExit):
        hpo.resolver_metricas(_args(**kw))


def _resumo(params, metricas):
    return {"score_medio": metricas["f1_contexto"], "erro_padrao": 0.01,
            "metrica_score": "f1_contexto",
            "metricas": {n: {"media": v, "erro_padrao": 0.01} for n, v in metricas.items()}}


def test_cache_devolve_a_metrica_do_estagio_sem_reavaliar(hpo):
    chamadas = []

    def objetivo(params):
        chamadas.append(dict(params))
        return 0.5, _resumo(params, {"f1_contexto": 0.5, "bertscore": 0.2})

    otimizador = hpo.OtimizadorEmEstagios(
        objetivo, trials={}, metrica_por_estagio={"limiares": "f1_contexto",
                                                  "topk": "f1_contexto", "llm": "bertscore"})
    params = dict(hpo.PARAMETROS_BASE)

    otimizador._metrica = "f1_contexto"
    assert otimizador._avaliar(params) == (0.5, 0.01)
    otimizador._metrica = "bertscore"            # estágio llm, mesmos parâmetros
    assert otimizador._avaliar(params) == (0.2, 0.01)
    assert len(chamadas) == 1


def test_registro_antigo_sem_metricas_so_vale_com_metrica_unica(hpo):
    otimizador = hpo.OtimizadorEmEstagios(
        lambda p: (0.0, {}), trials={},
        metrica_por_estagio={"limiares": "f1_contexto", "topk": "f1_contexto",
                             "llm": "bertscore"})
    otimizador._metrica = "bertscore"
    assert otimizador._score_na_metrica({"score": 0.3, "erro_padrao": 0.0}) is None

    unica = hpo.OtimizadorEmEstagios(lambda p: (0.0, {}), trials={},
                                     metrica_por_estagio={"limiares": "rougel",
                                                          "topk": "rougel", "llm": "rougel"})
    unica._metrica = "rougel"
    assert unica._score_na_metrica({"score": 0.3, "erro_padrao": 0.0}) == (0.3, 0.0)
