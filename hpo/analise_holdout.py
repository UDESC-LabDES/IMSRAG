#!/usr/bin/env python3
"""
Análise estatística da comparação final no holdout.

Lê os avaliacoes_*.jsonl, pega as avaliações de validação (rotulo "validacao")
de cada configuração (producao, felipe, otimizado), pareia as perguntas pelo id
e, para cada par de configurações e cada métrica:

  * média de cada configuração e Δ médio (segunda menos primeira);
  * IC de 95% do Δ por bootstrap pareado (reamostra as perguntas, semente fixa);
  * teste de Wilcoxon pareado bilateral (scipy.stats.wilcoxon, zero_method
    "wilcox": diferenças nulas saem do teste) e quantas diferenças foram zero;
  * correção de Holm nas duas métricas principais (f1_contexto e bertscore),
    dentro de cada par de configurações.

Perguntas com erro de execução (campo "erro") em qualquer lado do par ficam
fora dele, e a contagem sai no relatório. Se uma configuração aparece em mais
de uma avaliação de validação, vale a mais recente.

Regra de decisão (escrita no relatório): o otimizado substitui a produção se
melhorar pelo menos uma métrica principal com p ajustado < 0,05 e não piorar a
outra de forma significativa (Δ < 0 com p ajustado < 0,05).

Uso:
    python3 analise_holdout.py --logs logs_hpo_eli5/<DATA>/por_estagio/avaliacoes_*.jsonl \\
        --saida-md holdout.md --saida-csv holdout.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon

PRINCIPAIS = ("f1_contexto", "bertscore")
# bertscore é a métrica do HPO, com piso 0; bertscore_bruto (sem o piso) fica
# como secundária, para ver se o piso muda a conclusão
METRICAS = ("f1_contexto", "bertscore", "bertscore_bruto", "precisao_contexto",
            "recall_contexto", "rouge_l", "f1", "kilt_rl", "kilt_f1", "r_precision")
ORDEM = ("producao", "felipe", "otimizado")
ALFA = 0.05
REGRA = ("O otimizado substitui a produção se melhorar pelo menos uma métrica principal "
         "(f1_contexto ou bertscore) com p ajustado < 0,05 e não piorar a outra de forma "
         "significativa (Δ < 0 com p ajustado < 0,05).")

Perguntas = Dict[str, Dict[str, Any]]


# ------------------------------------------------------------------- leitura --
def carregar(caminhos: Sequence[str]) -> Dict[str, Perguntas]:
    """{configuração: {id da pergunta: registro}} das avaliações de validação."""
    linhas = []
    for caminho in caminhos:
        with open(caminho, "r", encoding="utf-8") as f:
            for texto in f:
                if not texto.strip():
                    continue
                linha = json.loads(texto)
                if linha.get("rotulo") == "validacao" and linha.get("configuracao"):
                    linhas.append(linha)
    linhas.sort(key=lambda l: l.get("timestamp", 0.0))
    por_configuracao: Dict[str, Perguntas] = {}
    for linha in linhas:   # a mais recente sobrescreve
        por_configuracao[linha["configuracao"]] = {
            str(p["id"]): p for p in linha.get("perguntas") or []}
    return por_configuracao


def _valor(registro: Dict[str, Any], metrica: str) -> float:
    # mesmo critério do score no HPO: pergunta sem valor conta 0
    valor = registro.get(metrica)
    return float(valor) if valor is not None else 0.0


# ---------------------------------------------------------------- estatística --
def ic_bootstrap(diferencas: np.ndarray, reamostragens: int, semente: int) -> Tuple[float, float]:
    """IC de 95% do Δ médio por bootstrap pareado (percentis 2,5 e 97,5)."""
    rng = np.random.default_rng(semente)
    indices = rng.integers(0, len(diferencas), size=(reamostragens, len(diferencas)))
    medias = diferencas[indices].mean(axis=1)
    inferior, superior = np.percentile(medias, [2.5, 97.5])
    return float(inferior), float(superior)


def teste_wilcoxon(diferencas: np.ndarray) -> Tuple[float, int]:
    """(p bilateral, nº de diferenças zero). Tudo zero: p = 1."""
    zeros = int(np.sum(diferencas == 0.0))
    if zeros == len(diferencas):
        return 1.0, zeros
    resultado = wilcoxon(diferencas, zero_method="wilcox", alternative="two-sided")
    return float(resultado.pvalue), zeros


def holm(pvalores: Dict[str, float]) -> Dict[str, float]:
    """p ajustados pelo método de Holm (passo a passo, com monotonicidade)."""
    ordem = sorted(pvalores, key=lambda nome: pvalores[nome])
    m = len(ordem)
    ajustados: Dict[str, float] = {}
    acumulado = 0.0
    for i, nome in enumerate(ordem):
        acumulado = max(acumulado, min(1.0, (m - i) * pvalores[nome]))
        ajustados[nome] = acumulado
    return ajustados


def comparar(a: Perguntas, b: Perguntas, nome_a: str, nome_b: str,
             metricas: Sequence[str], principais: Sequence[str],
             reamostragens: int, semente: int) -> List[Dict[str, Any]]:
    """Uma linha por métrica para o par (a, b); Δ = b − a."""
    ids = sorted(set(a) & set(b))
    pareados = [i for i in ids if "erro" not in a[i] and "erro" not in b[i]]
    excluidas = len(ids) - len(pareados)
    linhas = []
    for metrica in metricas:
        va = np.array([_valor(a[i], metrica) for i in pareados])
        vb = np.array([_valor(b[i], metrica) for i in pareados])
        # arredonda para que ruído de ponto flutuante não vire diferença
        diferencas = np.round(vb - va, 12)
        if len(pareados):
            inferior, superior = ic_bootstrap(diferencas, reamostragens, semente)
            p, zeros = teste_wilcoxon(diferencas)
        else:
            inferior = superior = p = float("nan")
            zeros = 0
        linhas.append({
            "config_a": nome_a, "config_b": nome_b, "metrica": metrica,
            "principal": metrica in principais, "n": len(pareados),
            "n_excluidas_por_erro": excluidas,
            "media_a": float(va.mean()) if len(va) else float("nan"),
            "media_b": float(vb.mean()) if len(vb) else float("nan"),
            "delta": float(diferencas.mean()) if len(diferencas) else float("nan"),
            "ic_inferior": inferior, "ic_superior": superior,
            "p_wilcoxon": p, "n_zeros": zeros, "p_holm": None,
        })
    ajustados = holm({l["metrica"]: l["p_wilcoxon"] for l in linhas
                      if l["principal"] and not np.isnan(l["p_wilcoxon"])})
    for linha in linhas:
        linha["p_holm"] = ajustados.get(linha["metrica"])
    return linhas


def analisar(por_configuracao: Dict[str, Perguntas], metricas: Sequence[str] = METRICAS,
             principais: Sequence[str] = PRINCIPAIS, reamostragens: int = 10_000,
             semente: int = 20261202) -> List[Dict[str, Any]]:
    """Todas as linhas, para cada par de configurações na ordem de ORDEM."""
    nomes = [n for n in ORDEM if n in por_configuracao]
    nomes += sorted(n for n in por_configuracao if n not in ORDEM)
    linhas: List[Dict[str, Any]] = []
    for nome_a, nome_b in itertools.combinations(nomes, 2):
        linhas += comparar(por_configuracao[nome_a], por_configuracao[nome_b],
                           nome_a, nome_b, metricas, principais, reamostragens, semente)
    return linhas


def decidir(linhas: List[Dict[str, Any]], referencia: str = "producao",
            candidato: str = "otimizado") -> Optional[Dict[str, Any]]:
    """Aplica a regra de decisão ao par referência × candidato."""
    par = [l for l in linhas if l["config_a"] == referencia and l["config_b"] == candidato
           and l["principal"]]
    if not par:
        return None
    melhora = [l["metrica"] for l in par
               if l["delta"] > 0 and l["p_holm"] is not None and l["p_holm"] < ALFA]
    piora = [l["metrica"] for l in par
             if l["delta"] < 0 and l["p_holm"] is not None and l["p_holm"] < ALFA]
    return {"substitui": bool(melhora) and not piora, "melhora": melhora, "piora": piora}


# -------------------------------------------------------------------- saídas --
def _fmt(valor: Optional[float], casas: int = 4) -> str:
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return "—"
    return f"{valor:.{casas}f}"


def markdown(linhas: List[Dict[str, Any]], decisao: Optional[Dict[str, Any]],
             caminhos: Sequence[str], reamostragens: int, semente: int) -> str:
    partes = [
        "# Comparação no holdout",
        "",
        f"- Arquivos: {', '.join(caminhos)}",
        f"- Bootstrap pareado: {reamostragens:,} reamostragens das perguntas, semente "
        f"{semente}".replace(",", "."),
        "- Wilcoxon pareado bilateral (`zero_method=\"wilcox\"`: diferenças nulas saem do teste)",
        f"- Holm sobre as métricas principais ({', '.join(PRINCIPAIS)}), dentro de cada par",
        "- Δ = segunda configuração − primeira; perguntas com erro em qualquer lado ficam fora do par",
        "",
        "## Regra de decisão",
        "",
        REGRA,
        "",
    ]
    if decisao is None:
        partes += ["**Decisão:** não há o par produção × otimizado nos arquivos.", ""]
    else:
        partes += [
            f"**Decisão: o otimizado {'SUBSTITUI' if decisao['substitui'] else 'NÃO substitui'} "
            "a produção.** "
            f"Melhora significativa: {', '.join(decisao['melhora']) or 'nenhuma'}; "
            f"piora significativa: {', '.join(decisao['piora']) or 'nenhuma'}.",
            "",
        ]
    pares = []
    for linha in linhas:
        par = (linha["config_a"], linha["config_b"])
        if par not in pares:
            pares.append(par)
    for nome_a, nome_b in pares:
        do_par = [l for l in linhas if (l["config_a"], l["config_b"]) == (nome_a, nome_b)]
        partes += [
            f"## {nome_a} × {nome_b}",
            "",
            f"{do_par[0]['n']} perguntas pareadas "
            f"({do_par[0]['n_excluidas_por_erro']} excluídas por erro).",
            "",
            f"| Métrica | Média {nome_a} | Média {nome_b} | Δ médio | IC 95% | p Wilcoxon "
            "| p Holm | dif. zero |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for l in do_par:
            nome = f"**{l['metrica']}**" if l["principal"] else l["metrica"]
            partes.append(
                f"| {nome} | {_fmt(l['media_a'])} | {_fmt(l['media_b'])} | "
                f"{_fmt(l['delta'])} | [{_fmt(l['ic_inferior'])}; {_fmt(l['ic_superior'])}] | "
                f"{_fmt(l['p_wilcoxon'])} | {_fmt(l['p_holm'])} | {l['n_zeros']} |")
        partes.append("")
    return "\n".join(partes)


def gravar_csv(linhas: List[Dict[str, Any]], caminho: str) -> None:
    campos = ["config_a", "config_b", "metrica", "principal", "n", "n_excluidas_por_erro",
              "media_a", "media_b", "delta", "ic_inferior", "ic_superior", "p_wilcoxon",
              "p_holm", "n_zeros"]
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        for linha in linhas:
            escritor.writerow({c: linha[c] for c in campos})


def main(argv: Optional[Sequence[str]] = None) -> Optional[Dict[str, Any]]:
    p = argparse.ArgumentParser(description="Comparação estatística no holdout")
    p.add_argument("--logs", nargs="+", required=True, help="avaliacoes_*.jsonl")
    p.add_argument("--saida-md", default="analise_holdout.md")
    p.add_argument("--saida-csv", default="analise_holdout.csv")
    p.add_argument("--metricas", nargs="*", default=list(METRICAS))
    p.add_argument("--reamostragens", type=int, default=10_000)
    p.add_argument("--semente", type=int, default=20261202)
    args = p.parse_args(argv)

    por_configuracao = carregar(args.logs)
    if len(por_configuracao) < 2:
        raise SystemExit(f"Preciso de ao menos duas configurações de validação; achei "
                         f"{sorted(por_configuracao) or 'nenhuma'}.")
    metricas = list(dict.fromkeys(list(PRINCIPAIS) + list(args.metricas)))
    linhas = analisar(por_configuracao, metricas, PRINCIPAIS, args.reamostragens, args.semente)
    decisao = decidir(linhas)
    with open(args.saida_md, "w", encoding="utf-8") as f:
        f.write(markdown(linhas, decisao, args.logs, args.reamostragens, args.semente))
    gravar_csv(linhas, args.saida_csv)
    print(f"Configurações: {', '.join(sorted(por_configuracao))}")
    if decisao is not None:
        print(f"Decisão: {'substitui' if decisao['substitui'] else 'não substitui'} a produção")
    print(f"Relatório: {args.saida_md} | tabela: {args.saida_csv}")
    return decisao


if __name__ == "__main__":
    main()
