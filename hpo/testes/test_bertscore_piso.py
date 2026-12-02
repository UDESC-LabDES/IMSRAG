"""Piso 0 no BERTScore da métrica do HPO; o valor bruto fica gravado e contado."""

import pytest

from metrica_bertscore import AvaliadorBERTScore


class _TensorFalso:
    def __init__(self, valores):
        self.valores = valores

    def tolist(self):
        return list(self.valores)


class _ScorerFalso:
    """No lugar do BERTScorer: F1 dado por nota(candidato, referência)."""

    hash = "scorer-falso"

    def __init__(self, nota):
        self.nota = nota

    def score(self, candidatos, alvos, batch_size=16):
        return None, None, _TensorFalso([self.nota(c, a) for c, a in zip(candidatos, alvos)])


class AvaliadorFalso(AvaliadorBERTScore):
    def __init__(self, nota):
        super().__init__()
        self._scorer = _ScorerFalso(nota)

    def limite_tokens(self):
        return 512

    def n_tokens(self, texto):
        return 10


def _nota(candidato, referencia):
    if "ruim" in candidato:
        return {"ref A": -0.3, "ref B": -0.1}[referencia]
    return {"ref A": 0.4, "ref B": 0.2}[referencia]


def test_negativo_vira_zero_e_bruto_guarda_o_valor():
    ruim, boa, recusa = AvaliadorFalso(_nota).pontuar(
        ["resposta ruim", "resposta boa", "mensagem de recusa"],
        [["ref A", "ref B"]] * 3, zerar=[False, False, True])

    assert ruim["bertscore_bruto"] == pytest.approx(-0.1)   # máximo entre as referências
    assert ruim["bertscore"] == 0.0                          # piso: não vale menos que a recusa
    assert boa["bertscore_bruto"] == boa["bertscore"] == pytest.approx(0.4)
    assert recusa["bertscore"] == recusa["bertscore_bruto"] == 0.0


def test_objetivo_usa_o_piso_e_conta_os_negativos(hpo):
    from test_recusa_metricas import SAIDA_RESPOSTA, _executor, _item

    saida_ruim = {**SAIDA_RESPOSTA, "answer": "A ruim answer about bananas."}
    saida_boa = {**SAIDA_RESPOSTA, "answer": "A good answer about scattering."}
    executor = _executor(hpo, [saida_ruim, saida_boa])
    executor.bertscore = AvaliadorFalso(lambda c, a: -0.2 if "ruim" in c else 0.5)
    objetivo = hpo.criar_funcao_objetivo(executor, [_item(0), _item(1)],
                                         contexto={"param_otimizado": "llm"})

    score, resumo = objetivo({})

    ruim, boa = resumo["perguntas"]
    assert (ruim["bertscore_bruto"], ruim["bertscore"], ruim["score"]) == (-0.2, 0.0, 0.0)
    assert (boa["bertscore_bruto"], boa["bertscore"], boa["score"]) == (0.5, 0.5, 0.5)
    assert resumo["n_bertscore_negativo"] == 1
    assert resumo["bertscore_medio"] == pytest.approx(0.25) == score
    assert resumo["bertscore_bruto_medio"] == pytest.approx(0.15)
    assert resumo["metricas"]["bertscore"]["media"] == pytest.approx(0.25)
