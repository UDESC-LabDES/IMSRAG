#!/usr/bin/env python3
"""
Aplica os hiperparâmetros encontrados pelo HPO nos arquivos do projeto.

Lê o `melhores_parametros_*.json` e reescreve os valores em dois lugares:

  GraphState_full.py       temperature, top_k, top_p, num_ctx, repeat_penalty,
                           num_predict (nas duas fábricas de modelo: gemma e llama)
  model_for_tests_full.py  k_docs (no initialize_model), fetch_k, threshold e
                           lambda_mult (nos três partial de recuperação)

O padrão é MOSTRAR o que mudaria sem gravar nada (--aplicar grava). Ao gravar,
cria uma cópia .bak com carimbo de tempo.

Cuidados embutidos:
  * só troca valores dentro das linhas que casam o padrão esperado, e recusa a
    edição se o número de ocorrências for diferente do previsto — arquivo
    editado à mão desde então não é alterado às cegas;
  * ignora linhas comentadas, que no GraphState_full existem em quantidade;
  * avisa sobre `repeat_last_n=-1`, que alguns servidores recusam com HTTP 400.

Uso:
    python3 aplicar_params.py --params logs_hpo/20260911/f1/melhores_parametros_*.json
    python3 aplicar_params.py --params ... --aplicar
    python3 aplicar_params.py --params ... --aplicar --projeto /caminho/do/projeto
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import time
from typing import Any, Dict, List, Tuple

# Funções onde vive o LLM GERADOR. Restringir a elas é essencial: o arquivo tem
# dezenas de linhas comentadas com os mesmos nomes, e os nós de grading e review
# constroem LLMs próprios (temperature=0.0, num_ctx=8196) que NÃO devem receber
# os valores otimizados da geração.
FUNCOES_GERADOR = ("get_model_from_cache_gemma", "get_model_from_cache_llama")

# parâmetro -> (arquivo, regex com grupo 1 = prefixo e grupo 2 = valor,
#               ocorrências esperadas POR BLOCO, funções onde procurar)
REGRAS: Dict[str, Tuple[str, str, int, Tuple[str, ...]]] = {
    "temperature":          ("GraphState_full.py", r"(\btemperature=)([\d.]+)", 1, FUNCOES_GERADOR),
    "top_k":                ("GraphState_full.py", r"(\btop_k=\s*)([\d.]+)", 1, FUNCOES_GERADOR),
    "top_p":                ("GraphState_full.py", r"(\btop_p=)([\d.]+)", 1, FUNCOES_GERADOR),
    "num_ctx":              ("GraphState_full.py", r"(\bnum_ctx=)([\d.]+)", 1, FUNCOES_GERADOR),
    "repeat_penalty":       ("GraphState_full.py", r"(\brepeat_penalty=)([\d.]+)", 1, FUNCOES_GERADOR),
    "num_predict":          ("GraphState_full.py", r"(\bnum_predict=)([\d.]+)", 1, FUNCOES_GERADOR),
    "k_docs":               ("model_for_tests_full.py", r"(initialize_model\(\s*\d+\s*,\s*)(\d+)", 1, ()),
    "fetch_k":              ("model_for_tests_full.py", r"(\bfetch_k=)([\d.]+)", 3, ()),
    "threshold_similarity": ("model_for_tests_full.py", r"(\bthreshold=)([\d.]+)", 1, ()),
    "lambda_mult":          ("model_for_tests_full.py", r"(\blambda_mult=)([\d.]+)", 1, ()),
    "grading_aprovacao":    ("GraphState_full.py", r"(?m)(^GRADING_APROVACAO = )([\d.]+)", 1, ()),
}


def blocos_de_funcao(texto: str, nomes: Tuple[str, ...]) -> List[Tuple[int, int]]:
    """Intervalos [início, fim) de cada `def nome(...)` até o próximo def de topo."""
    linhas = texto.splitlines(keepends=True)
    inicios: List[int] = []
    pos = 0
    posicoes = []
    for linha in linhas:
        posicoes.append(pos)
        pos += len(linha)

    blocos = []
    for i, linha in enumerate(linhas):
        if any(re.match(rf"\s*def\s+{nome}\s*\(", linha) for nome in nomes):
            fim = len(texto)
            for j in range(i + 1, len(linhas)):
                if re.match(r"(def |@|class )", linhas[j]):
                    fim = posicoes[j]
                    break
            blocos.append((posicoes[i], fim))
    return blocos


def substituir(texto: str, padrao: str, valor: str, blocos: List[Tuple[int, int]]):
    """
    Troca o valor só fora de comentários e, se houver blocos, só dentro deles.
    Devolve (novo_texto, valores_antigos_encontrados).
    """
    encontrados: List[str] = []
    saida: List[str] = []
    cursor = 0
    for achado in re.finditer(padrao, texto):
        inicio = achado.start()
        linha_ini = texto.rfind("\n", 0, inicio) + 1
        trecho_antes = texto[linha_ini:inicio]
        comentado = "#" in trecho_antes or texto[linha_ini:].lstrip().startswith("#")
        dentro = (not blocos) or any(a <= inicio < b for a, b in blocos)
        if comentado or not dentro:
            continue
        encontrados.append(achado.group(2))
        saida.append(texto[cursor:inicio] + achado.group(1) + valor)
        cursor = achado.end()
    saida.append(texto[cursor:])
    return "".join(saida), encontrados

INTEIROS = {"top_k", "num_ctx", "num_predict", "k_docs", "fetch_k"}


def carregar_params(padrao: str) -> Dict[str, Any]:
    achados = sorted(glob.glob(padrao))
    if not achados:
        raise SystemExit(f"Nenhum arquivo casou com '{padrao}'.")
    caminho = achados[-1]
    if len(achados) > 1:
        print(f"[i] {len(achados)} arquivos casaram; usando o mais recente: {caminho}")
    with open(caminho, "r", encoding="utf-8") as f:
        dados = json.load(f)
    params = dados.get("melhores_parametros", dados)

    # decisões do HPO, quando presentes, dizem o que foi confirmado
    decisoes = dados.get("decisoes") or []
    if decisoes:
        print("\nDecisões registradas pelo HPO:")
        for d in decisoes:
            print(f"  {d['parametro']:22} {d.get('valor_producao')} -> "
                  f"{d.get('melhor_na_busca')}  [{d.get('decisao')}]")
    validacao = (dados.get("validacao") or {}).get("holdout")
    if validacao:
        base = validacao["base"]["f1_medio"]
        otim = validacao["otimizado"]["f1_medio"]
        print(f"\nHoldout (n={validacao['n']}): F1 {base:.4f} -> {otim:.4f} "
              f"({otim - base:+.4f})")
        if otim <= base:
            print("[!] O otimizado NÃO superou a base no holdout. "
                  "Aplicar estes valores é uma decisão sua.")
    return params


def formatar(nome: str, valor: Any) -> str:
    return str(int(round(float(valor)))) if nome in INTEIROS else f"{float(valor):g}"


def processar(
    caminho: str, mudancas: List[Tuple[str, str, int, Tuple[str, ...], Any]], aplicar: bool
) -> bool:
    """mudancas: (nome, regex, ocorrências esperadas, funções-alvo, valor novo)."""
    if not os.path.exists(caminho):
        print(f"[!] '{caminho}' não encontrado; pulando.")
        return False

    with open(caminho, "r", encoding="utf-8") as f:
        original = f.read()

    texto = original
    houve = False
    for nome, padrao, esperadas_por_bloco, funcoes, valor in mudancas:
        blocos = blocos_de_funcao(texto, funcoes) if funcoes else []
        if funcoes and not blocos:
            print(f"  [!] {nome}: não achei as funções {funcoes}; pulando.")
            continue
        esperadas = esperadas_por_bloco * (len(blocos) or 1)
        novo = formatar(nome, valor)
        candidato, achados = substituir(texto, padrao, novo, blocos)
        if len(achados) != esperadas:
            print(f"  [!] {nome}: esperava {esperadas} ocorrência(s) "
                  f"{'nas funções do gerador' if funcoes else ''}, achei "
                  f"{len(achados)}. Não vou editar — confira o arquivo à mão.")
            continue
        atuais = sorted(set(achados))
        if atuais == [novo]:
            print(f"  = {nome}: já está em {novo}")
            continue
        texto = candidato
        print(f"  ~ {nome}: {', '.join(atuais)} -> {novo}  ({esperadas}x)")
        houve = True

    if not houve:
        print("  (nada a mudar)")
        return False

    if aplicar:
        backup = f"{caminho}.bak.{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copy2(caminho, backup)
        with open(caminho, "w", encoding="utf-8") as f:
            f.write(texto)
        print(f"  -> gravado. Backup em {os.path.basename(backup)}")
    return True


def main() -> None:
    p = argparse.ArgumentParser(
        description="Aplica os parâmetros do HPO em GraphState_full.py e "
                    "model_for_tests_full.py"
    )
    p.add_argument("--params", required=True, help="melhores_parametros_*.json")
    p.add_argument("--projeto", default=".", help="Pasta com os arquivos do projeto")
    p.add_argument("--aplicar", action="store_true",
                   help="Grava as mudanças (sem esta flag, só mostra)")
    p.add_argument("--somente", nargs="*", default=None,
                   help="Aplica só estes parâmetros (ex.: --somente k_docs threshold_similarity)")
    args = p.parse_args()

    params = carregar_params(args.params)

    por_arquivo: Dict[str, List[Tuple[str, str, int, Tuple[str, ...], Any]]] = {}
    for nome, (arquivo, padrao, esperadas, funcoes) in REGRAS.items():
        if nome not in params:
            continue
        if args.somente is not None and nome not in args.somente:
            continue
        por_arquivo.setdefault(arquivo, []).append(
            (nome, padrao, esperadas, funcoes, params[nome])
        )

    print("\n" + ("APLICANDO" if args.aplicar else "SIMULAÇÃO (use --aplicar para gravar)"))
    tocou = False
    for arquivo, mudancas in por_arquivo.items():
        caminho = os.path.join(args.projeto, arquivo)
        print(f"\n{caminho}")
        tocou |= processar(caminho, mudancas, args.aplicar)

    print("\nNão coberto por este script (ajuste à mão se quiser):")
    print("  - repeat_last_n=-1 em GraphState_full.py: alguns servidores recusam "
          "com HTTP 400; troque por 64 ou remova.")
    print("  - correção do threshold: o nó original passa "
          "kwargs={'score_threshold': ...}, que o FAISS ignora — sem isso, o "
          "threshold_similarity otimizado não tem efeito nenhum em produção.")
    print("  - num_docs_per_query = k_docs // 5 com 6 consultas.")
    if tocou and not args.aplicar:
        print("\nNada foi gravado. Repita com --aplicar.")


if __name__ == "__main__":
    main()