"""
Precisão, recall e F1 do contexto entregue ao gerador, no nível de página.

Por pergunta:
  T = títulos das páginas dos documentos entregues ao gerador (os mesmos que o
      recall do ouro usa; para a resposta reprovada, os da última geração);
  G = páginas-ouro da pergunta (supporting_titles).

  precisao_contexto = |T ∩ G| / |T|
  recall_contexto   = |T ∩ G| / |G|   (igual ao recall_ouro)
  f1_contexto       = 2PR / (P + R)

T vazio ou recusa: as três valem 0. Sem dependências: o plot e a análise
importam este módulo sem puxar torch nem langchain.
"""

from __future__ import annotations

from typing import Dict, Iterable

ZERO = {"precisao_contexto": 0.0, "recall_contexto": 0.0, "f1_contexto": 0.0}


def metricas_contexto(titulos_entregues: Iterable[str], titulos_ouro: Iterable[str],
                      recusa: bool = False) -> Dict[str, float]:
    # título vazio é documento cuja página não se conseguiu identificar
    entregues = {t for t in titulos_entregues if t}
    ouro = {t for t in titulos_ouro if t}
    if recusa or not entregues or not ouro:
        return dict(ZERO)
    comuns = len(entregues & ouro)
    precisao = comuns / len(entregues)
    recall = comuns / len(ouro)
    f1 = 2 * precisao * recall / (precisao + recall) if comuns else 0.0
    return {"precisao_contexto": precisao, "recall_contexto": recall, "f1_contexto": f1}
