"""
Fatiamento em chunks contados por TOKENS, para o índice do HotpotQA.

Contexto: os parágrafos do HotpotQA são curtos (~50–90 tokens), então um chunk de
500 tokens quase nunca divide um parágrafo isolado. O fatiamento só passa a ter
efeito quando os parágrafos são agrupados por título (`--agrupar-por-titulo`),
que é o que reproduz o índice "com chunking" do projeto EpagriTEC — lá o
documento inteiro é fatiado, não o parágrafo.

Ordem de preferência para contar tokens:
  1. tokenizer do próprio modelo de embedding (transformers) — é o que importa,
     porque o limite real é o do encoder (512 no e5-large e no mpnet);
  2. tiktoken (cl100k_base), se transformers não estiver disponível;
  3. heurística de ~4 caracteres por token, como último recurso.

Ordem de preferência para o splitter:
  1. RecursiveCharacterTextSplitter do LangChain, com length_function em tokens;
  2. splitter interno por frases (abaixo), que respeita o orçamento de tokens e
     o overlap sem depender de langchain-text-splitters.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

CHARS_POR_TOKEN = 4  # aproximação usada só na ausência de tokenizer real


# ------------------------------------------------------------------------------
# Contagem de tokens
# ------------------------------------------------------------------------------
def criar_contador(modelo_embedding: Optional[str] = None) -> Tuple[Callable[[str], int], str]:
    """Devolve (contador, descrição da fonte de contagem)."""
    if modelo_embedding:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(modelo_embedding)

            def contar(texto: str) -> int:
                return len(tok.encode(texto, add_special_tokens=False))

            return contar, f"tokenizer de {modelo_embedding}"
        except Exception as erro:  # sem transformers, sem rede ou modelo privado
            print(f"[i] Tokenizer de {modelo_embedding} indisponível ({erro.__class__.__name__}).")

    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return (lambda texto: len(enc.encode(texto))), "tiktoken cl100k_base"
    except Exception:
        pass

    print(f"[i] Contando tokens por aproximação (~{CHARS_POR_TOKEN} chars/token).")
    return (lambda texto: max(1, len(texto) // CHARS_POR_TOKEN)), "aproximação chars/4"


# ------------------------------------------------------------------------------
# Splitter interno (reserva)
# ------------------------------------------------------------------------------
_FIM_DE_FRASE = re.compile(r"(?<=[.!?])\s+")


def _fatiar_por_frases(
    texto: str, contar: Callable[[str], int], chunk_size: int, overlap: int
) -> List[str]:
    """
    Agrupa frases até o orçamento de tokens e recua para produzir o overlap.

    Frase mais longa que o chunk é cortada por palavras, para nunca devolver um
    pedaço acima do limite do encoder.
    """
    frases = [f.strip() for f in _FIM_DE_FRASE.split(texto.strip()) if f.strip()]
    if not frases:
        return []

    # quebra frases gigantes em pedaços que caibam
    unidades: List[str] = []
    for frase in frases:
        if contar(frase) <= chunk_size:
            unidades.append(frase)
            continue
        palavras, atual = frase.split(), []
        for palavra in palavras:
            # testa ANTES de anexar, senão o último pedaço estoura o limite
            if atual and contar(" ".join(atual + [palavra])) > chunk_size:
                unidades.append(" ".join(atual))
                atual = []
            atual.append(palavra)
        if atual:
            unidades.append(" ".join(atual))

    chunks: List[str] = []
    i = 0
    while i < len(unidades):
        atual: List[str] = []
        j = i
        while j < len(unidades):
            candidato = atual + [unidades[j]]
            if atual and contar(" ".join(candidato)) > chunk_size:
                break
            atual = candidato
            j += 1
        chunks.append(" ".join(atual))
        if j >= len(unidades):
            break

        # recua unidades até chegar o mais perto possível do overlap pedido
        # (pode passar um pouco: 84 tokens está mais perto de 80 do que 56)
        recuo, acumulado = j - 1, 0
        melhor_recuo, melhor_erro = j - 1, float("inf")
        while recuo > i:
            acumulado += contar(unidades[recuo])
            erro = abs(acumulado - overlap)
            if erro < melhor_erro:
                melhor_erro, melhor_recuo = erro, recuo
            if acumulado >= overlap:
                break
            recuo -= 1
        i = max(melhor_recuo, i + 1)  # garante progresso, mesmo com overlap grande
    return chunks


# ------------------------------------------------------------------------------
# API
# ------------------------------------------------------------------------------
def criar_fatiador(
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    modelo_embedding: Optional[str] = None,
) -> Tuple[Callable[[str], List[str]], str]:
    """
    Devolve (fatiador, descrição). O fatiador recebe texto e devolve chunks.

    Texto que já cabe no chunk é devolvido intacto — sem chunk de 1 frase solta,
    que é o efeito colateral clássico de fatiar parágrafo curto.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap tem de ser menor que chunk_size.")

    contar, fonte = criar_contador(modelo_embedding)

    splitter = None
    for caminho in ("langchain_text_splitters", "langchain.text_splitter"):
        try:
            modulo = __import__(caminho, fromlist=["RecursiveCharacterTextSplitter"])
            splitter = modulo.RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=contar,
                separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
                keep_separator=True,
            )
            descricao = (
                f"RecursiveCharacterTextSplitter, {chunk_size}/{chunk_overlap} tokens, "
                f"contados por {fonte}"
            )
            break
        except (ImportError, AttributeError):
            continue

    if splitter is not None:
        def fatiar(texto: str) -> List[str]:
            texto = texto.strip()
            if not texto:
                return []
            if contar(texto) <= chunk_size:
                return [texto]
            return [c.strip() for c in splitter.split_text(texto) if c.strip()]
    else:
        descricao = (
            f"splitter interno por frases, {chunk_size}/{chunk_overlap} tokens, "
            f"contados por {fonte}"
        )

        def fatiar(texto: str) -> List[str]:
            texto = texto.strip()
            if not texto:
                return []
            if contar(texto) <= chunk_size:
                return [texto]
            return _fatiar_por_frases(texto, contar, chunk_size, chunk_overlap)

    return fatiar, descricao


def estatisticas_tokens(
    textos: List[str], contar: Callable[[str], int], limite: int
) -> dict:
    """Resumo para o log: mostra se o chunk_size escolhido está de fato cortando algo."""
    if not textos:
        return {}
    tamanhos = sorted(contar(t) for t in textos)
    n = len(tamanhos)
    return {
        "n": n,
        "media": round(sum(tamanhos) / n, 1),
        "mediana": tamanhos[n // 2],
        "p95": tamanhos[min(n - 1, int(0.95 * n))],
        "max": tamanhos[-1],
        "acima_do_limite": sum(1 for t in tamanhos if t > limite),
    }