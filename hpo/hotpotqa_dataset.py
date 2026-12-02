"""
Amostragem do HotpotQA (split de treino) para o HPO do RAG.

Mantém a lógica do script original — frações iguais de perguntas 'bridge' e
'comparison', com semente fixa para que o warm-start e todos os indivíduos do
algoritmo genético sejam avaliados exatamente nas mesmas questões — e acrescenta
o que o projeto real precisa:

  * os parágrafos de contexto de cada questão são preservados, porque o corpus
    do índice FAISS usado no HPO tem que ser o do HotpotQA (o índice EpagriTEC
    não contém nada sobre as entidades das perguntas);
  * as métricas oficiais do HotpotQA (Exact Match e F1 de tokens) ficam aqui,
    junto da normalização SQuAD-style;
  * `extrair_corpus` monta os documentos do índice já com os metadados que os
    nós de recuperação de GraphState_full.py esperam ('titulo', 'arquivo_origem').

Formato de cada item devolvido:
    {
      "id": "5a8b57f25542995d1e6f1371",
      "type": "bridge" | "comparison",
      "level": "easy" | "medium" | "hard",
      "question": "...",
      "answer": "...",                     # ground-truth curto do HotpotQA
      "history": "...",                    # query crua, sem condensação
      "context": [[titulo, [frases...]], ...],
      "supporting_titles": ["...", "..."],
    }
"""

from __future__ import annotations

import json
import random
import re
import string
from collections import Counter
from typing import Dict, List, Optional, Tuple

# ==========================================
# 1. CARGA E AMOSTRAGEM BALANCEADA
# ==========================================
def _amostrar_celulas(
    celulas: Dict[Tuple, List[Dict]], total: int, rng: random.Random
) -> List[Dict]:
    """
    Round-robin entre células de estratificação até completar `total`.

    Garante frações o mais iguais possível entre os tipos (e níveis, quando
    pedido) e redistribui automaticamente quando uma célula tem menos itens do
    que a cota — o que aconteceria com um simples `total // n_celulas`.
    """
    for lista in celulas.values():
        rng.shuffle(lista)
    chaves = sorted(celulas, key=lambda k: tuple(map(str, k)))
    rng.shuffle(chaves)

    selecionados: List[Dict] = []
    indice = 0
    while len(selecionados) < total:
        adicionou = False
        for chave in chaves:
            if indice < len(celulas[chave]):
                selecionados.append(celulas[chave][indice])
                adicionou = True
                if len(selecionados) == total:
                    break
        if not adicionou:  # esgotaram-se todas as células
            break
        indice += 1
    return selecionados


def _celulas(data: List[Dict], por_nivel: bool) -> Dict[Tuple, List[Dict]]:
    celulas: Dict[Tuple, List[Dict]] = {}
    for item in data:
        chave = (item.get("type", "?"), item.get("level", "?")) if por_nivel else (
            item.get("type", "?"),
        )
        celulas.setdefault(chave, []).append(item)
    return celulas


def _resumo(itens: List[Dict], por_nivel: bool) -> str:
    if por_nivel:
        contagem = Counter((i["type"], i["level"]) for i in itens)
        return ", ".join(f"{t}/{n}={v}" for (t, n), v in sorted(contagem.items()))
    contagem = Counter(i["type"] for i in itens)
    return ", ".join(f"{t}={v}" for t, v in sorted(contagem.items()))


def load_balanced_hotpotqa(
    file_path: str = "hotpot_train_v1.1.json",
    total_samples: int = 1000,
    seed: int = 42,
    verbose: bool = True,
    estratificar_nivel: bool = False,
) -> List[Dict]:
    """
    Coleta frações iguais de perguntas 'bridge' e 'comparison'.

    Com `estratificar_nivel=True` o balanceamento é por célula tipo x nível
    (bridge/easy, bridge/medium, ..., comparison/hard), útil porque no HotpotQA
    a dificuldade é muito desigual entre os tipos — uma amostra equilibrada só
    por tipo ainda pode ficar concentrada nos itens 'easy' de um deles.

    A semente fixa garante que o warm-start e todos os indivíduos do algoritmo
    genético sejam avaliados exatamente nas mesmas questões.
    """
    if verbose:
        print(f"Carregando e balanceando o dataset de {file_path}...")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rng = random.Random(seed)
    sampled = _amostrar_celulas(_celulas(data, estratificar_nivel), total_samples, rng)
    rng.shuffle(sampled)
    processed = [_processar(item) for item in sampled]

    if verbose:
        print(
            f"Amostra criada: {len(processed)} perguntas de {len(data)} disponíveis "
            f"({_resumo(processed, estratificar_nivel)})."
        )
        if len(processed) < total_samples:
            print(f"[!] Só havia {len(processed)} questões para os {total_samples} pedidos.")
    return processed


def subamostra_estratificada(
    itens: List[Dict],
    total: int,
    seed: int = 42,
    estratificar_nivel: bool = False,
    verbose: bool = True,
) -> List[Dict]:
    """
    Recorte estratificado do pool de HPO, para avaliar cada indivíduo.

    Avaliar 1000 questões por indivíduo é inviável (cada questão roda o grafo
    inteiro: 6 sub-queries, grading documento a documento e review). O pool de
    1000 fica fixo para o relatório final, e a busca usa este recorte — sorteado
    UMA vez, com semente, de modo que todos os indivíduos disputem nas mesmas
    questões. Sortear um recorte diferente por indivíduo, como fazia o script
    original, mistura ruído de amostragem com efeito de hiperparâmetro.
    """
    if total <= 0 or total >= len(itens):
        return list(itens)
    rng = random.Random(seed)
    recorte = _amostrar_celulas(_celulas(itens, estratificar_nivel), total, rng)
    rng.shuffle(recorte)
    if verbose:
        print(
            f"Recorte de busca: {len(recorte)} questões do pool de {len(itens)} "
            f"({_resumo(recorte, estratificar_nivel)})."
        )
    return recorte


def _processar(item: Dict) -> Dict:
    return {
        "id": item.get("_id", ""),
        "type": item.get("type", ""),
        "level": item.get("level", ""),
        "question": item["question"],
        "answer": item["answer"],
        "history": item["question"],  # sem condensação, a query crua entra aqui
        "context": item.get("context", []),
        "supporting_titles": sorted({t for t, _ in item.get("supporting_facts", [])}),
    }


def amostra_disjunta(
    file_path: str,
    total_samples: int,
    excluir_ids: List[str],
    seed: int = 43,
    estratificar_nivel: bool = False,
) -> List[Dict]:
    """
    Amostra balanceada que não repete IDs já usados.

    Útil para separar o conjunto de HPO do conjunto de validação final: ajustar e
    reportar na mesma amostra superestima o ganho dos hiperparâmetros.
    """
    excluidos = set(excluir_ids)
    with open(file_path, "r", encoding="utf-8") as f:
        data = [item for item in json.load(f) if item.get("_id") not in excluidos]
    rng = random.Random(seed)
    sampled = _amostrar_celulas(_celulas(data, estratificar_nivel), total_samples, rng)
    rng.shuffle(sampled)
    return [_processar(i) for i in sampled]


# ==========================================
# 2. CORPUS PARA O ÍNDICE FAISS
# ==========================================
def slug(titulo: str) -> str:
    limpo = re.sub(r"[^\w\s-]", "", titulo).strip().replace(" ", "_")
    return (limpo[:120] or "sem_titulo").lower()


def extrair_corpus(itens: List[Dict]) -> List[Dict]:
    """
    Reúne os parágrafos de contexto (ouro + distratores) em documentos únicos.

    Cada questão do HotpotQA traz 10 parágrafos: 2 relevantes e 8 distratores.
    Indexar o pool inteiro é o que torna a recuperação uma tarefa real — se só os
    parágrafos ouro entrassem no índice, qualquer valor de k_docs/threshold
    pareceria ótimo.

    Os metadados seguem o que os nós de GraphState_full.py leem: 'titulo' e
    'arquivo_origem'. O page_content é o texto puro do parágrafo, sem o marcador
    '-- DESCRIÇÃO --' (ver nota sobre _internal_extrair_descricao no README).
    """
    docs: Dict[str, Dict] = {}
    for item in itens:
        for titulo, frases in item.get("context", []):
            texto = " ".join(s.strip() for s in frases).strip()
            if not texto or titulo in docs:
                continue
            docs[titulo] = {
                "page_content": texto,
                "metadata": {
                    "titulo": titulo,
                    "arquivo_origem": f"{slug(titulo)}.txt",
                    "fonte": "hotpotqa_train",
                },
            }
    return list(docs.values())


# ==========================================
# 3. MÉTRICAS OFICIAIS DO HOTPOTQA
# ==========================================
def normalizar(texto: str) -> str:
    """Normalização SQuAD/HotpotQA: minúsculas, sem artigos, pontuação e espaço extra."""
    texto = texto.lower()
    texto = "".join(ch for ch in texto if ch not in set(string.punctuation))
    texto = re.sub(r"\b(a|an|the)\b", " ", texto)
    return " ".join(texto.split())


def exact_match(predicao: str, ground_truth: str) -> float:
    return float(normalizar(predicao) == normalizar(ground_truth))


def f1_tokens(predicao: str, ground_truth: str) -> float:
    pred_tokens = normalizar(predicao).split()
    gt_tokens = normalizar(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return float(pred_tokens == gt_tokens)

    # 'yes'/'no'/'noanswer' só contam em correspondência exata (regra do HotpotQA)
    for especial in ("yes", "no", "noanswer"):
        if (especial in pred_tokens) != (especial in gt_tokens):
            return 0.0

    comuns = Counter(pred_tokens) & Counter(gt_tokens)
    n_iguais = sum(comuns.values())
    if n_iguais == 0:
        return 0.0
    precisao = n_iguais / len(pred_tokens)
    recall = n_iguais / len(gt_tokens)
    return 2 * precisao * recall / (precisao + recall)


# Tolera marcação do gerador: "**Answer:** X", "- Answer - X", "### Resposta: X"
_PREFIXOS = re.compile(
    r"^[\s>*_#\-•]*(final answer|answer|resposta final|resposta)[\s*_]*[:\-–]\s*",
    re.IGNORECASE,
)


def extrair_resposta_curta(resposta: str, max_palavras: int = 12) -> str:
    """
    Reduz a saída do grafo a um span comparável com o ground-truth do HotpotQA.

    O gerador do projeto é instruído a responder de forma completa e usa
    num_predict alto, então EM/F1 sobre o texto inteiro seria sempre ~0. Aqui a
    heurística é: procurar uma linha 'Answer: X'; se não houver, usar a última
    linha não vazia; e truncar a poucas palavras.
    """
    if not resposta or not resposta.strip():
        return ""
    linhas = [l.strip() for l in resposta.strip().splitlines() if l.strip()]

    candidata = None
    for linha in reversed(linhas):
        if _PREFIXOS.match(linha):
            candidata = _PREFIXOS.sub("", linha)
            break
    if candidata is None:
        candidata = linhas[-1]

    candidata = candidata.strip(" *_`#>\"'.").strip()
    palavras = candidata.split()
    if len(palavras) > max_palavras:
        candidata = " ".join(palavras[:max_palavras])
    return candidata


def avaliar_hotpot(predicao: str, ground_truth: str) -> Dict[str, float]:
    curta = extrair_resposta_curta(predicao)
    return {
        "resposta_curta": curta,
        "em": exact_match(curta, ground_truth),
        "f1": f1_tokens(curta, ground_truth),
        # F1 sobre a resposta completa: útil para diagnosticar se o span está só
        # mal extraído (f1_completo alto e f1 baixo) e não de fato errado.
        "f1_completo": f1_tokens(predicao, ground_truth),
    }


if __name__ == "__main__":
    import sys

    caminho = sys.argv[1] if len(sys.argv) > 1 else "hotpot_train_v1.1.json"
    amostra = load_balanced_hotpotqa(caminho, total_samples=6)
    corpus = extrair_corpus(amostra)
    print(f"Corpus da amostra: {len(corpus)} parágrafos únicos.")
    for item in amostra[:3]:
        print(f"\n[{item['type']}/{item['level']}] {item['question']}")
        print(f"  -> {item['answer']}  (apoio: {', '.join(item['supporting_titles'])})")
