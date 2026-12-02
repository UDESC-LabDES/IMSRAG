"""
Métricas do ELI5 no protocolo oficial do KILT (facebookresearch/KILT,
kilt/eval_downstream.py), mais o ROUGE do artigo original como registro.

O README do repositório facebookresearch/ELI5 aponta o KILT como a versão do
ELI5 ancorada num snapshot fixo da Wikipédia — a única com provenance, que é o
que um RAG precisa. As métricas "downstream" que o KILT reporta para o ELI5:

  ROUGE-L  Rouge().get_scores(pred, gold)["rouge-l"]["f"], SEM normalização,
           máximo sobre as respostas de referência.
  F1       F1 de tokens com a normalização SQuAD (minúsculas, sem pontuação,
           sem artigos), máximo sobre as referências.

E as métricas KILT, que só contam o acerto quando a recuperação foi correta:

  R-precision  das páginas recuperadas, as R primeiras (R = nº de páginas de
               apoio) que estão no conjunto de provenance; máximo entre os
               conjuntos de provenance anotados.
  KILT-RL      ROUGE-L se R-precision == 1, senão 0.
  KILT-F1      F1 se R-precision == 1, senão 0.

Registro adicional (não guia a busca): ROUGE-1/2/L com Porter stemming, como no
model_code/compute_rouge.py do repositório original do ELI5.

Os dois primeiros usam o pacote `rouge` (o mesmo do KILT e do ELI5). Sem ele, há
fallback próprio com aviso — servem para comparar configurações entre si, mas
não para comparar com números publicados.
"""

from __future__ import annotations

import re
import string
import sys
from collections import Counter
from typing import Dict, List, Optional, Sequence

# O `rouge` reconstrói a LCS recursivamente; respostas do ELI5 têm centenas de
# palavras e estouram o limite padrão de 1000. É o ajuste usual com o pacote.
sys.setrecursionlimit(max(sys.getrecursionlimit(), 10_000))

try:
    from rouge import Rouge as _Rouge
    _ROUGE = _Rouge()
except Exception:  # pragma: no cover
    _ROUGE = None

try:
    from nltk import PorterStemmer as _PorterStemmer
    _STEMMER = _PorterStemmer()
except Exception:  # pragma: no cover
    _STEMMER = None

_AVISADO = False


def backend() -> str:
    if _ROUGE is not None:
        return "oficial (pacote `rouge`, mesmo do KILT e do ELI5)"
    return "próprio (instale `rouge` e `nltk` para o backend oficial)"


def _avisar() -> None:
    global _AVISADO
    if _ROUGE is None and not _AVISADO:
        print("[!] Pacote `rouge` ausente: usando implementação própria. Os valores "
              "comparam configurações entre si, mas não com números publicados. "
              "`pip install rouge nltk` usa o mesmo código do KILT.")
        _AVISADO = True


# ------------------------------------------------------------------------------
# Normalização e F1 (idênticas ao KILT / SQuAD)
# ------------------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    p = normalize_answer(prediction).split()
    g = normalize_answer(ground_truth).split()
    comum = Counter(p) & Counter(g)
    iguais = sum(comum.values())
    if iguais == 0:
        return 0.0
    precisao, cobertura = iguais / len(p), iguais / len(g)
    return 2 * precisao * cobertura / (precisao + cobertura)


# ------------------------------------------------------------------------------
# ROUGE
# ------------------------------------------------------------------------------
def _lcs(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    anterior = [0] * (len(b) + 1)
    for x in a:
        atual = [0]
        for j, y in enumerate(b, 1):
            atual.append(anterior[j - 1] + 1 if x == y else max(anterior[j], atual[-1]))
        anterior = atual
    return anterior[-1]


def _f(sobre: float, nh: int, nr: int) -> float:
    if not sobre or not nh or not nr:
        return 0.0
    p, r = sobre / nh, sobre / nr
    return 2 * p * r / (p + r)


def _rouge_proprio(hip: str, ref: str) -> Dict[str, float]:
    h, r = hip.lower().split(), ref.lower().split()
    def ng(t, n):
        return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))
    return {
        "rouge-1": _f(sum((ng(h, 1) & ng(r, 1)).values()), len(h), len(r)),
        "rouge-2": _f(sum((ng(h, 2) & ng(r, 2)).values()),
                      max(0, len(h) - 1), max(0, len(r) - 1)),
        "rouge-l": _f(_lcs(h, r), len(h), len(r)),
    }


def _rouge(hip: str, ref: str) -> Dict[str, float]:
    """F de ROUGE-1/2/L, no texto como recebido (sem normalização, como no KILT)."""
    _avisar()
    if not hip.strip() or not ref.strip():
        return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}
    if _ROUGE is not None:
        try:
            s = _ROUGE.get_scores(hip, ref, avg=True)
            return {k: s[k]["f"] for k in ("rouge-1", "rouge-2", "rouge-l")}
        except ValueError:  # "Hypothesis is empty." — o KILT devolve 0.0 aqui
            return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}
        except RecursionError:
            pass
    return _rouge_proprio(hip, ref)


def _stem(texto: str) -> str:
    """Pré-processamento do compute_rouge.py original: split + Porter stemming."""
    tokens = texto.split()
    if _STEMMER is None:
        return " ".join(t.lower() for t in tokens)
    return " ".join(_STEMMER.stem(t) for t in tokens)


def _max(fn, pred: str, golds: Sequence[str]) -> float:
    return max((fn(pred, g) for g in golds), default=0.0)


# ------------------------------------------------------------------------------
# Recuperação (KILT)
# ------------------------------------------------------------------------------
def r_precision(recuperados: Sequence[str], conjuntos_ouro: Sequence[Sequence[str]]
                ) -> Optional[float]:
    """
    R-precision do KILT sobre títulos de página, na ordem recuperada.
    Devolve None quando a questão não tem provenance anotada.
    """
    conjuntos = [set(c) for c in conjuntos_ouro if c]
    if not conjuntos:
        return None
    ordem: List[str] = []
    for t in recuperados:  # deduplica mantendo a ordem (vários chunks da mesma página)
        if t not in ordem:
            ordem.append(t)
    melhor = 0.0
    for ouro in conjuntos:
        r = len(ouro)
        melhor = max(melhor, len(set(ordem[:r]) & ouro) / r)
    return melhor


# ------------------------------------------------------------------------------
# API
# ------------------------------------------------------------------------------
# Nome da métrica na linha de comando -> chave no detalhe de cada pergunta.
# bertscore é calculado por lote no fim da avaliação (metrica_bertscore.py) e as
# de contexto, a partir das páginas entregues ao gerador (metricas_contexto.py).
METRICA_PARA_CHAVE = {
    "rougel": "rouge_l",
    "f1": "f1",
    "kilt_rl": "kilt_rl",
    "kilt_f1": "kilt_f1",
    "bertscore": "bertscore",
    "f1_contexto": "f1_contexto",
    "precisao_contexto": "precisao_contexto",
    "recall_contexto": "recall_contexto",
}


def limpar_resposta(texto: str) -> str:
    """Remove prefixo 'Answer:' e cercas de markdown que o modelo às vezes emite."""
    t = (texto or "").strip()
    t = re.sub(r"^\s*(final\s+)?answer\s*:\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^```\w*\s*|\s*```$", "", t)
    return t.strip()


def avaliar_eli5(
    resposta: str,
    referencias: Sequence[str],
    metrica: str = "rougel",
    recuperados: Optional[Sequence[str]] = None,
    conjuntos_ouro: Optional[Sequence[Sequence[str]]] = None,
    recusa: bool = False,
) -> Dict[str, object]:
    resposta = limpar_resposta(resposta)
    refs = [r for r in referencias if r and r.strip()]

    s: Dict[str, object] = {
        "rouge_l": _max(lambda p, g: _rouge(p, g)["rouge-l"], resposta, refs),
        "f1": _max(f1_score, resposta, refs),
    }
    # registro: ROUGE com stemming, como no artigo original do ELI5
    stem = _max(lambda p, g: _rouge(_stem(p), _stem(g))["rouge-1"], resposta, refs)
    s["rouge_1_stem"] = stem
    s["rouge_l_stem"] = _max(lambda p, g: _rouge(_stem(p), _stem(g))["rouge-l"], resposta, refs)
    if recusa:
        # A mensagem de recusa teria ROUGE e F1 maiores que zero contra as
        # referências; recusar não é responder, então tudo vale 0. KILT-RL e
        # KILT-F1, derivados destes, também zeram.
        for chave in ("rouge_l", "f1", "rouge_1_stem", "rouge_l_stem"):
            s[chave] = 0.0

    rp = r_precision(recuperados or [], conjuntos_ouro or [])
    s["r_precision"] = rp
    s["kilt_rl"] = s["rouge_l"] if rp == 1.0 else (0.0 if rp is not None else None)
    s["kilt_f1"] = s["f1"] if rp == 1.0 else (0.0 if rp is not None else None)

    s["resposta_curta"] = resposta[:160] + ("…" if len(resposta) > 160 else "")
    s["n_palavras"] = len(resposta.split())
    s["em"] = 0.0  # mantém o campo que os gráficos antigos esperam; não se aplica
    valor = s.get(METRICA_PARA_CHAVE.get(metrica, "rouge_l"))
    s["score"] = float(valor) if valor is not None else 0.0
    return s