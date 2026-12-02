"""Precisão, recall e F1 de contexto no nível de página."""

import pytest

from metricas_contexto import metricas_contexto

OURO = ["Rayleigh scattering", "Sky"]


def test_t_vazio_zera_tudo():
    assert metricas_contexto([], OURO) == {
        "precisao_contexto": 0.0, "recall_contexto": 0.0, "f1_contexto": 0.0}


def test_t_igual_a_g():
    m = metricas_contexto(["Sky", "Rayleigh scattering"], OURO)
    assert m == {"precisao_contexto": 1.0, "recall_contexto": 1.0, "f1_contexto": 1.0}


def test_t_sem_ouro():
    m = metricas_contexto(["Ocean", "Light"], OURO)
    assert m["precisao_contexto"] == 0.0 and m["recall_contexto"] == 0.0
    assert m["f1_contexto"] == 0.0


def test_intersecao_parcial():
    # T = {Sky, Ocean, Light}: 1 de 3 é ouro; G tem 2 páginas, 1 achada
    m = metricas_contexto(["Sky", "Ocean", "Light", "Sky"], OURO)
    assert m["precisao_contexto"] == pytest.approx(1 / 3)
    assert m["recall_contexto"] == pytest.approx(1 / 2)
    assert m["f1_contexto"] == pytest.approx(2 * (1 / 3) * (1 / 2) / (1 / 3 + 1 / 2))


def test_recusa_zera_mesmo_com_ouro_em_t():
    m = metricas_contexto(OURO, OURO, recusa=True)
    assert m == {"precisao_contexto": 0.0, "recall_contexto": 0.0, "f1_contexto": 0.0}


def test_recall_igual_ao_recall_ouro_do_objetivo():
    # o objetivo calcula recall_ouro = |G ∩ T| / |G| com os mesmos conjuntos
    entregues, ouro = ["Sky", "Ocean", ""], ["Sky", "Rayleigh scattering", "Light"]
    recall_ouro = len(set(ouro) & set(entregues)) / len(set(ouro))
    assert metricas_contexto(entregues, ouro)["recall_contexto"] == pytest.approx(recall_ouro)
