#!/usr/bin/env python3
"""Gera gráficos SVG a partir dos JSONL de avaliações do HPO."""

from __future__ import annotations

import argparse
import html
import json
import math
import os
from typing import Any, Dict, Iterable, List, Tuple

from espaco_busca import ESTAGIOS, rotulo


CORES = {
    "limiares": "#2563eb",
    "topk": "#16a34a",
    "llm": "#9333ea",
    "base": "#64748b",
    "otimizado": "#ea580c",
}


def _ler_registros(caminhos: Iterable[str]) -> List[Dict[str, Any]]:
    registros = []
    for caminho in caminhos:
        with open(caminho, "r", encoding="utf-8") as arquivo:
            for numero, linha in enumerate(arquivo, 1):
                if not linha.strip():
                    continue
                try:
                    registros.append(json.loads(linha))
                except json.JSONDecodeError as erro:
                    raise ValueError(f"{caminho}:{numero}: JSON inválido: {erro}") from erro
    return registros


def _texto(x: float, y: float, texto: str, tamanho: int = 12,
           ancora: str = "middle", cor: str = "#334155") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{ancora}" '
        f'font-family="sans-serif" font-size="{tamanho}" fill="{cor}">'
        f"{html.escape(texto)}</text>"
    )


def _eixos(x: float, y: float, largura: float, altura: float,
           xmin: float, xmax: float, ymin: float, ymax: float,
           xlabel: str, ylabel: str) -> Tuple[str, Any, Any]:
    margem_esq, margem_dir, margem_sup, margem_inf = 54, 14, 16, 42
    px = x + margem_esq
    py = y + margem_sup
    pw = largura - margem_esq - margem_dir
    ph = altura - margem_sup - margem_inf
    if xmax == xmin:
        xmin, xmax = xmin - 0.5, xmax + 0.5
    if ymax == ymin:
        ymin, ymax = ymin - 0.5, ymax + 0.5

    def sx(valor: float) -> float:
        return px + (valor - xmin) / (xmax - xmin) * pw

    def sy(valor: float) -> float:
        return py + ph - (valor - ymin) / (ymax - ymin) * ph

    partes = [
        f'<path d="M {px:.1f} {py:.1f} V {py + ph:.1f} H {px + pw:.1f}" '
        'fill="none" stroke="#64748b" stroke-width="1"/>'
    ]
    for i in range(5):
        fracao = i / 4
        valor_y = ymin + (ymax - ymin) * fracao
        yy = sy(valor_y)
        partes.append(
            f'<path d="M {px:.1f} {yy:.1f} H {px + pw:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        partes.append(_texto(px - 7, yy + 4, f"{valor_y:.3g}", 10, "end"))
        valor_x = xmin + (xmax - xmin) * fracao
        partes.append(_texto(sx(valor_x), py + ph + 16, f"{valor_x:.3g}", 10))
    partes.append(_texto(px + pw / 2, y + altura - 4, xlabel, 11))
    partes.append(
        f'<text x="{x + 12:.1f}" y="{py + ph / 2:.1f}" '
        f'transform="rotate(-90 {x + 12:.1f} {py + ph / 2:.1f})" '
        'text-anchor="middle" font-family="sans-serif" font-size="11" '
        'fill="#334155">'
        f"{html.escape(ylabel)}</text>"
    )
    return "".join(partes), sx, sy


def _pontos(registros: List[Dict[str, Any]]) -> List[Tuple[float, float]]:
    pontos = []
    for registro in registros:
        valor = registro.get("score_medio")
        if isinstance(valor, (int, float)) and math.isfinite(valor):
            pontos.append((float(registro.get("timestamp") or len(pontos)),
                           float(valor)))
    return pontos


def _grafico_convergencia(registros: List[Dict[str, Any]], y: float,
                          largura: float) -> Tuple[str, float]:
    h = 250
    buscas = sorted(
        (r for r in registros if r.get("rotulo") == "hpo"),
        key=lambda r: r.get("timestamp", 0),
    )
    partes = [_texto(largura / 2, y + 15, "Convergência da busca", 16)]
    if not buscas:
        partes.append(_texto(largura / 2, y + 125, "Nenhuma avaliação HPO nos logs", 13))
        return "".join(partes), h

    buscas = [
        r for r in buscas
        if isinstance(r.get("score_medio"), (int, float))
        and math.isfinite(r["score_medio"])
    ]
    valores = [float(r["score_medio"]) for r in buscas]
    minimo, maximo = min(valores), max(valores)
    folga = max((maximo - minimo) * 0.12, 0.002)
    eixo, sx, sy = _eixos(
        0, y + 24, largura, h - 24, 1, max(len(valores), 2),
        minimo - folga, maximo + folga, "Avaliação", "Score médio",
    )
    partes.append(eixo)
    for i, (registro, score) in enumerate(zip(buscas, valores), 1):
        etapa = str(registro.get("param_otimizado") or "outros")
        cor = CORES.get(etapa, "#475569")
        partes.append(
            f'<circle cx="{sx(i):.1f}" cy="{sy(score):.1f}" r="4" fill="{cor}">'
            f"<title>{html.escape(etapa)}: score {score:.5f}</title></circle>"
        )
    return "".join(partes), h


def _grafico_parametros(registros: List[Dict[str, Any]], y: float,
                        largura: float) -> Tuple[str, float]:
    parametros = [(etapa, nome) for etapa, nomes in ESTAGIOS for nome in nomes]
    colunas, painel_h, espacamento = 3, 220, 12
    linhas = math.ceil(len(parametros) / colunas)
    altura = linhas * painel_h + (linhas - 1) * espacamento + 30
    partes = [_texto(largura / 2, y + 15, "Score por parâmetro testado", 16)]
    painel_w = (largura - espacamento * (colunas - 1)) / colunas

    for indice, (etapa, nome) in enumerate(parametros):
        coluna, linha = indice % colunas, indice // colunas
        x0 = coluna * (painel_w + espacamento)
        y0 = y + 28 + linha * (painel_h + espacamento)
        candidatas = []
        for registro in registros:
            if registro.get("rotulo") != "hpo" or registro.get("param_otimizado") != etapa:
                continue
            params = registro.get("params") or {}
            xval, score = params.get(nome), registro.get("score_medio")
            if isinstance(xval, (int, float)) and isinstance(score, (int, float)):
                candidatas.append((float(xval), float(score)))

        partes.append(_texto(x0 + painel_w / 2, y0 + 12, rotulo(nome), 12))
        if not candidatas:
            partes.append(_texto(x0 + painel_w / 2, y0 + 110, "Sem dados para este parâmetro", 11))
            continue
        xs, ys = zip(*candidatas)
        folga_y = max((max(ys) - min(ys)) * 0.12, 0.002)
        eixo, sx, sy = _eixos(
            x0, y0 + 20, painel_w, painel_h - 20,
            min(xs), max(xs), min(ys) - folga_y, max(ys) + folga_y,
            nome, "Score",
        )
        partes.append(eixo)
        cor = CORES.get(etapa, "#475569")
        for xv, yv in candidatas:
            partes.append(
                f'<circle cx="{sx(xv):.1f}" cy="{sy(yv):.1f}" r="3.5" '
                f'fill="{cor}" fill-opacity="0.75">'
                f"<title>{nome}={xv:g}; score={yv:.5f}</title></circle>"
            )
    return "".join(partes), altura


def _par_base_otimizado(validacoes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    [base, otimizado] entre as validações (já em ordem de tempo). Desde a
    rodada nova, o holdout tem três configurações marcadas em "configuracao"
    (producao, felipe, otimizado): base é a produção. Sem a marca, vale o
    formato antigo: as duas últimas, nessa ordem.
    """
    marcadas = {r["configuracao"]: r for r in validacoes if r.get("configuracao")}
    if "producao" in marcadas and "otimizado" in marcadas:
        return [marcadas["producao"], marcadas["otimizado"]]
    return validacoes[-2:]


def _grafico_validacao(registros: List[Dict[str, Any]], y: float,
                       largura: float) -> Tuple[str, float]:
    altura = 190
    validacoes = sorted(
        (r for r in registros if r.get("rotulo") == "validacao"),
        key=lambda r: r.get("timestamp", 0),
    )
    partes = [_texto(largura / 2, y + 15, "Validação: base e otimizado", 16)]
    if len(validacoes) < 2:
        partes.append(_texto(largura / 2, y + 95, "Sem par completo de validação", 13))
        return "".join(partes), altura

    validacoes = _par_base_otimizado(validacoes)
    pontos = [
        (0, "base", float(validacoes[0]["score_medio"])),
        (0, "otimizado", float(validacoes[1]["score_medio"])),
    ]

    valores = [p[2] for p in pontos]
    folga = max((max(valores) - min(valores)) * 0.2, 0.002)
    eixo, sx, sy = _eixos(
        0, y + 24, largura, altura - 24,
        -0.5, 0.5,
        min(valores) - folga, max(valores) + folga,
        "Último par de validação", "Score médio",
    )
    partes.append(eixo)
    for par, rotulo_reg, score in pontos:
        cor = CORES[rotulo_reg]
        x_offset = -0.12 if rotulo_reg == "base" else 0.12
        partes.append(
            f'<circle cx="{sx(par + x_offset):.1f}" cy="{sy(score):.1f}" r="5" fill="{cor}">'
            f"<title>{rotulo_reg}: {score:.5f}</title></circle>"
        )
    legenda_y = y + altura - 7
    for legenda_x, nome in ((largura - 190, "base"), (largura - 95, "otimizado")):
        partes.append(
            f'<circle cx="{legenda_x - 32}" cy="{legenda_y - 4}" r="4" '
            f'fill="{CORES[nome]}"/>'
        )
        partes.append(_texto(legenda_x, legenda_y, nome, 11, "start"))
    return "".join(partes), altura


def gerar_figura(registros: List[Dict[str, Any]], destino: str) -> None:
    largura = 1100
    convergencia, h_conv = _grafico_convergencia(registros, 10, largura)
    parametros, h_params = _grafico_parametros(registros, 10 + h_conv + 14, largura)
    validacao, h_val = _grafico_validacao(
        registros, 10 + h_conv + 14 + h_params + 14, largura
    )
    altura = 10 + h_conv + 14 + h_params + 14 + h_val + 10
    conteudo = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{largura}" '
        f'height="{altura}" viewBox="0 0 {largura} {altura}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f"{convergencia}{parametros}{validacao}</svg>"
    )
    with open(destino, "w", encoding="utf-8") as arquivo:
        arquivo.write(conteudo)


def gerar_barras_validacao(registros: List[Dict[str, Any]], destino: str) -> bool:
    validacoes = sorted(
        (
            r for r in registros
            if r.get("rotulo") == "validacao"
            and isinstance(r.get("score_medio"), (int, float))
        ),
        key=lambda r: r.get("timestamp", 0),
    )
    if len(validacoes) < 2:
        return False

    base, otimizado = _par_base_otimizado(validacoes)
    scores = [float(base["score_medio"]), float(otimizado["score_medio"])]
    largura, altura = 760, 440
    esquerda, direita, topo, baixo = 100, 40, 70, 80
    grafico_w, grafico_h = largura - esquerda - direita, altura - topo - baixo
    partes = [
        _texto(largura / 2, 32, "Score no holdout: base x otimizado", 20),
        _texto(largura / 2, 55, "Escala de 0 a 1; barras iniciam em zero", 12),
    ]

    for tick in range(6):
        valor = tick / 5
        yy = topo + grafico_h * (1 - valor)
        partes.append(
            f'<path d="M {esquerda} {yy:.1f} H {esquerda + grafico_w}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        partes.append(_texto(esquerda - 12, yy + 4, f"{valor:.1f}", 11, "end"))

    largura_barra = 110
    centros = [esquerda + grafico_w * 0.34, esquerda + grafico_w * 0.68]
    nomes = ["Base", "Otimizado"]
    cores = [CORES["base"], CORES["otimizado"]]
    for centro, nome, score, cor in zip(centros, nomes, scores, cores):
        bar_h = max(0, score) * grafico_h
        y_barra = topo + grafico_h - bar_h
        partes.append(
            f'<rect x="{centro - largura_barra / 2:.1f}" y="{y_barra:.1f}" '
            f'width="{largura_barra}" height="{bar_h:.1f}" fill="{cor}"/>'
        )
        partes.append(_texto(centro, y_barra - 10, f"{score:.5f}", 13))
        partes.append(_texto(centro, topo + grafico_h + 28, nome, 14))

    delta = scores[1] - scores[0]
    sinal = "+" if delta >= 0 else ""
    partes.append(
        _texto(largura / 2, altura - 18, f"Delta otimizado - base: {sinal}{delta:.5f}", 13)
    )
    conteudo = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{largura}" '
        f'height="{altura}" viewBox="0 0 {largura} {altura}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'{"".join(partes)}</svg>'
    )
    with open(destino, "w", encoding="utf-8") as arquivo:
        arquivo.write(conteudo)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", nargs="+", required=True, help="Arquivos JSONL de avaliações")
    parser.add_argument("--melhores", help="JSON de melhores parâmetros (opcional)")
    parser.add_argument("--saida-dir", required=True, help="Diretório de saída")
    args = parser.parse_args()

    registros = _ler_registros(args.log)
    if not registros:
        raise SystemExit("Nenhuma avaliação encontrada nos logs informados.")
    if args.melhores:
        with open(args.melhores, "r", encoding="utf-8") as arquivo:
            json.load(arquivo)
    os.makedirs(args.saida_dir, exist_ok=True)
    destino = os.path.join(args.saida_dir, "resumo_hpo.svg")
    gerar_figura(registros, destino)
    print(f"Figura salva em: {destino}")
    barras = os.path.join(args.saida_dir, "validacao_barras.svg")
    if gerar_barras_validacao(registros, barras):
        print(f"Figura salva em: {barras}")
    else:
        print("Sem duas avaliações de holdout; figura de barras não gerada.")


if __name__ == "__main__":
    main()
