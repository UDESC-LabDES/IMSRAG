"""
Agregação dos resultados por questão (EM/F1 por tipo, nível e método de busca).

Fica isolado num módulo sem dependências porque tanto o `avaliar_final.py`
(que produz os números) quanto o `plot_hpo.py` (que os desenha) precisam da
mesma lógica, e o plot não pode importar o avaliador — este puxa
`hpo_rag_full` e, por tabela, torch, ragas e langchain.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any, Dict, List


def media(valores: List[float]) -> float:
    return statistics.fmean(valores) if valores else 0.0


def bloco(regs: List[Dict]) -> Dict[str, Any]:
    return {
        "n": len(regs),
        "em": media([r.get("em", 0.0) for r in regs]),
        "f1": media([r.get("f1", 0.0) for r in regs]),
        "f1_completo": media([r.get("f1_completo", 0.0) for r in regs]),
        "recall_ouro": media([r.get("recall_ouro", 0.0) for r in regs]),
        "vazias": sum(1 for r in regs if not (r.get("resposta_completa") or "").strip()),
        "erros": sum(1 for r in regs if r.get("erro")),
        "fallback": sum(1 for r in regs if r.get("veio_de_falha")),
        "n_docs_medio": media([r.get("n_docs") or 0 for r in regs]),
        "duracao_media_s": media([r.get("duracao_s") or 0 for r in regs]),
    }


def agregar(registros: List[Dict]) -> Dict[str, Any]:
    """EM/F1 global e por tipo, nível, tipo x nível e método de busca."""
    def por(chave: str) -> Dict[str, Any]:
        valores = sorted(
            {r.get(chave) for r in registros if r.get(chave) is not None}, key=str
        )
        return {str(v): bloco([r for r in registros if r.get(chave) == v]) for v in valores}

    grupos: Dict[str, List[Dict]] = defaultdict(list)
    for r in registros:
        grupos[f"{r.get('type')}/{r.get('level')}"].append(r)

    return {
        "geral": bloco(registros),
        "por_tipo": por("type"),
        "por_nivel": por("level"),
        "por_tipo_nivel": {k: bloco(v) for k, v in sorted(grupos.items())},
        "por_metodo_busca": por("search_method"),
    }


def resumo_de_jsonl(registros: List[Dict], origem: str = "") -> Dict[str, Any]:
    """
    Monta a estrutura de `resumo_*.json` a partir do JSONL por questão.

    As linhas trazem `rotulo` ('otimizado', 'base', 'validacao'...), que é o que
    separa as execuções comparadas.
    """
    rotulos = {r.get("rotulo", "otimizado") for r in registros}
    resumo: Dict[str, Any] = {"split": origem, "n_questoes": len(registros)}
    for rotulo in sorted(rotulos):
        resumo[rotulo] = agregar([r for r in registros if r.get("rotulo", "otimizado") == rotulo])
    if "otimizado" in resumo and "base" in resumo:
        resumo["delta"] = {
            "em": resumo["otimizado"]["geral"]["em"] - resumo["base"]["geral"]["em"],
            "f1": resumo["otimizado"]["geral"]["f1"] - resumo["base"]["geral"]["f1"],
        }
    return resumo