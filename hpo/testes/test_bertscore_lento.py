"""
BERTScore de verdade (baixa o roberta-large, ~1,4 GB, na primeira vez).

    python -m pytest -m lento
"""

import pytest

pytest.importorskip("bert_score")

from metrica_bertscore import AvaliadorBERTScore  # noqa: E402

pytestmark = pytest.mark.lento

RESPOSTA = "The sky looks blue because air molecules scatter blue light more than red light."
PERTO = "The sky is blue because the air scatters short blue wavelengths more strongly."
LONGE = "Bananas are a good source of potassium and are often eaten at breakfast."
MENSAGEM = "No documents or sufficient context were found to answer this question."


@pytest.fixture(scope="module")
def avaliador():
    return AvaliadorBERTScore(device="cpu")


def test_recusa_vale_zero(avaliador):
    nota, = avaliador.pontuar([MENSAGEM], [[PERTO]], zerar=[True])
    assert nota["bertscore"] == 0.0


def test_duas_referencias_vale_a_maxima(avaliador):
    perto, = avaliador.pontuar([RESPOSTA], [[PERTO]])
    longe, = avaliador.pontuar([RESPOSTA], [[LONGE]])
    as_duas, = avaliador.pontuar([RESPOSTA], [[LONGE, PERTO]])
    assert perto["bertscore_bruto"] > longe["bertscore_bruto"]
    assert as_duas["bertscore_bruto"] == pytest.approx(
        max(perto["bertscore_bruto"], longe["bertscore_bruto"]), abs=1e-5)
    for nota in (perto, longe, as_duas):   # piso 0 sobre o valor real
        assert nota["bertscore"] == max(0.0, nota["bertscore_bruto"])


def test_texto_acima_do_limite_e_marcado_como_truncado(avaliador):
    longo = " ".join(["The sky is blue because of scattering."] * 120)  # > 512 tokens
    assert avaliador.n_tokens(longo) > avaliador.limite_tokens() == 512
    nota, = avaliador.pontuar([longo], [[PERTO]])
    assert nota["bertscore_truncado_resposta"] is True
    assert nota["bertscore_truncado_referencia"] is False


def test_info_tem_modelo_versao_e_hash(avaliador):
    info = avaliador.info()
    assert info["modelo"] == "roberta-large" and info["versao_bert_score"]
    assert info["versao_pacote"]
    assert "roberta-large" in info["hash"] and "rescaled" in info["hash"]
