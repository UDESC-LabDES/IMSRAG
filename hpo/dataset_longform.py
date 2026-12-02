"""
ASQA e ELI5 para o HPO: carga, amostragem estratificada, corpus e métricas.

Por que estes dois datasets mudam o desenho do HPO, e não só o arquivo de dados:

  * As respostas são LONGAS (um parágrafo explicativo), não spans. EM/F1 de span
    deixam de fazer sentido, e o formato "Answer: <span>" dos prompts do
    HotpotQA passa a atrapalhar.
  * Por isso mesmo, eles se parecem muito mais com o uso real do projeto
    (respostas explicativas do EpagriTEC) do que o HotpotQA — e o nó de review
    com RAGAS volta a ser aplicável.
  * As métricas usadas na literatura (ALCE, Gao et al. 2023) são:
      ASQA: STR-EM — fração das respostas curtas das perguntas desambiguadas que
            aparecem na resposta longa; e ROUGE-L contra as respostas longas.
      ELI5: claim recall — fração das afirmações de referência que a resposta
            implica, medida por um modelo de NLI; e ROUGE-L.
    STR-EM e ROUGE-L estão implementadas aqui sem dependências. Claim recall
    exige um modelo de NLI e fica como gancho (`nli_fn`).

Formatos aceitos:

  ASQA, versão HuggingFace (din0s/asqa):
    {"sample_id", "ambiguous_question",
     "qa_pairs": [{"question", "short_answers": [...], "wikipage", "context"}],
     "wikipages": [{"title", "url"}],
     "annotations": [{"long_answer", "knowledge": [{"content", "wikipage"}]}]}

  ASQA e ELI5, versão ALCE (asqa_eval_*.json / eli5_eval_*.json):
    {"question", "answer", "qa_pairs" (ASQA) | "claims" (ELI5),
     "docs": [{"title", "text"}, ...]}

  ELI5, versão KILT (facebook/kilt_tasks, config eli5):
    {"id", "input", "output": [{"answer", "provenance": [{"title", ...}]}]}

Formato devolvido (o mesmo para os dois):
    {"id", "dataset", "type", "level", "question", "answers": [str, ...],
     "short_answers": [[str, ...], ...]   # ASQA: uma lista por desambiguação
     "claims": [str, ...]                 # ELI5 (ALCE)
     "gold_titles": [str, ...],           # páginas de apoio, quando houver
     "docs": [{"title", "text"}, ...]}    # contexto para o índice
"""

from __future__ import annotations

import json
import random
import re
import string
from collections import Counter, defaultdict
from typing import Callable, Dict, List, Optional, Tuple

# ==============================================================================
# 1. CARGA
# ==============================================================================
def _ler(caminho: str):
    with open(caminho, "r", encoding="utf-8") as f:
        texto = f.read().strip()
    if not texto:
        raise SystemExit(f"'{caminho}' está vazio.")
    if texto[0] == "[":
        return json.loads(texto)
    if texto[0] == "{":
        try:
            dados = json.loads(texto)
        except json.JSONDecodeError:
            dados = None
        if isinstance(dados, dict):
            # dict de split (ex.: {"train": [...], "dev": [...]}) ou dict de id -> item
            for chave in ("data", "train", "dev", "validation"):
                if isinstance(dados.get(chave), list):
                    return dados[chave]
            if all(isinstance(v, dict) for v in dados.values()):
                return [{"sample_id": k, **v} for k, v in dados.items()]
            return [dados]
    # JSONL
    return [json.loads(l) for l in texto.splitlines() if l.strip()]


def _faixa_ambiguidade(n: int) -> str:
    """Estrato do ASQA: quantas interpretações a pergunta tem."""
    return "2" if n <= 2 else ("3" if n == 3 else "4+")


def normalizar_asqa(item: Dict, i: int) -> Dict:
    pergunta = item.get("ambiguous_question") or item.get("question")
    if not pergunta:
        raise ValueError(f"Item ASQA {i} sem 'ambiguous_question'/'question'.")
    qa = item.get("qa_pairs") or []
    curtas = [list(p.get("short_answers") or []) for p in qa]

    longas: List[str] = []
    titulos: List[str] = []
    docs: List[Dict] = []
    if "annotations" in item:  # formato HuggingFace
        for anot in item.get("annotations") or []:
            if anot.get("long_answer"):
                longas.append(anot["long_answer"])
            for k in anot.get("knowledge") or []:
                titulo = k.get("wikipage") or ""
                if k.get("content"):
                    docs.append({"title": titulo, "text": k["content"]})
                if titulo:
                    titulos.append(titulo)
        titulos += [w.get("title", "") for w in item.get("wikipages") or [] if w.get("title")]
    if item.get("answer"):  # formato ALCE
        longas.append(item["answer"])
    for d in item.get("docs") or []:
        docs.append({"title": d.get("title", ""), "text": d.get("text", "")})
    titulos += [p.get("wikipage", "") for p in qa if p.get("wikipage")]

    return {
        "id": str(item.get("sample_id") or item.get("id") or f"asqa_{i}"),
        "dataset": "asqa",
        "type": f"ambiguidade_{_faixa_ambiguidade(len(qa))}",
        "level": "-",
        "question": pergunta,
        "answers": longas,
        "short_answers": curtas,
        "claims": [],
        "gold_titles": sorted({t for t in titulos if t}),
        "docs": docs,
    }


def normalizar_eli5(item: Dict, i: int) -> Dict:
    pergunta = item.get("question") or item.get("input") or item.get("title")
    if not pergunta:
        raise ValueError(f"Item ELI5 {i} sem 'question'/'input'.")
    longas: List[str] = []
    titulos: List[str] = []
    conjuntos: List[List[str]] = []   # um conjunto de provenance por output (KILT)
    ids_wiki: List[str] = []
    if isinstance(item.get("output"), list):  # KILT
        for o in item["output"]:
            if o.get("answer"):
                longas.append(o["answer"])
            prov = o.get("provenance") or []
            if prov:
                conjuntos.append(sorted({p.get("title", "") for p in prov if p.get("title")}))
                ids_wiki += [str(p["wikipedia_id"]) for p in prov if p.get("wikipedia_id")]
            titulos += [p.get("title", "") for p in prov]
    if item.get("answer"):  # ALCE
        longas.append(item["answer"])
    if isinstance(item.get("answers"), dict):  # versão antiga do HF (answers.text)
        longas += list(item["answers"].get("text") or [])

    docs = [{"title": d.get("title", ""), "text": d.get("text", "")}
            for d in item.get("docs") or []]
    claims = list(item.get("claims") or [])
    # estrato: tamanho da pergunta, que no ELI5 acompanha a complexidade
    tam = len(pergunta.split())
    faixa = "curta" if tam <= 10 else ("media" if tam <= 18 else "longa")
    return {
        "id": str(item.get("id") or item.get("q_id") or f"eli5_{i}"),
        "dataset": "eli5",
        "type": f"pergunta_{faixa}",
        "level": "-",
        "question": pergunta,
        "answers": longas,
        "short_answers": [],
        "claims": claims,
        "gold_titles": sorted({t for t in titulos if t}),
        "gold_sets": conjuntos,
        "wikipedia_ids": sorted(set(ids_wiki)),
        "docs": docs,
    }


def como_item_hpo(x: Dict) -> Dict:
    """
    Adapta um item de resposta longa ao formato que o hpo_rag_full já consome
    (o do HotpotQA): `answer` é a primeira referência, para log; as métricas usam
    `answers` inteiro. `supporting_titles` alimenta o recall do ouro existente.
    """
    return {
        **x,
        "answer": (x["answers"][0] if x["answers"] else ""),
        "supporting_titles": x.get("gold_titles", []),
    }


def carregar(caminho: str, dataset: str) -> List[Dict]:
    brutos = _ler(caminho)
    norm = normalizar_asqa if dataset == "asqa" else normalizar_eli5
    itens, problemas = [], 0
    for i, item in enumerate(brutos):
        try:
            itens.append(norm(item, i))
        except ValueError as erro:
            problemas += 1
            if problemas <= 3:
                print(f"[!] {erro}")
    if not itens:
        raise SystemExit(f"Nenhum item válido em '{caminho}' para {dataset}.")
    sem_ref = sum(1 for x in itens if not x["answers"])
    if sem_ref == len(itens):
        raise SystemExit(
            f"Nenhum item de '{caminho}' tem resposta de referência — é um split de "
            "teste cego? Use train/dev."
        )
    print(f"[i] {dataset}: {len(itens)} itens ({problemas} descartados, "
          f"{sem_ref} sem resposta de referência).")
    return itens


# ==============================================================================
# 2. AMOSTRAGEM ESTRATIFICADA (mesmo princípio do hotpotqa_dataset)
# ==============================================================================
def amostra_balanceada(itens: List[Dict], total: int, seed: int = 42) -> List[Dict]:
    """Round-robin entre estratos de `type`, com semente fixa."""
    rng = random.Random(seed)
    celulas: Dict[str, List[Dict]] = defaultdict(list)
    for x in itens:
        if x["answers"]:
            celulas[x["type"]].append(x)
    for v in celulas.values():
        rng.shuffle(v)
    chaves = sorted(celulas)
    rng.shuffle(chaves)
    escolhidos: List[Dict] = []
    i = 0
    while len(escolhidos) < total:
        adicionou = False
        for c in chaves:
            if i < len(celulas[c]):
                escolhidos.append(celulas[c][i])
                adicionou = True
                if len(escolhidos) == total:
                    break
        if not adicionou:
            break
        i += 1
    rng.shuffle(escolhidos)
    contagem = Counter(x["type"] for x in escolhidos)
    print(f"[i] Amostra: {len(escolhidos)} itens ("
          + ", ".join(f"{k}={v}" for k, v in sorted(contagem.items())) + ")")
    return escolhidos


def corpus(itens: List[Dict]) -> List[Dict]:
    """
    Documentos para o índice FAISS, deduplicados por (título, início do texto).

    O ASQA (HF) traz os trechos que os anotadores usaram; as versões ALCE de
    ambos trazem os top-100 recuperados por questão — que funcionam como os
    distratores do HotpotQA: sem eles a recuperação seria trivial.
    """
    vistos, docs = set(), []
    for x in itens:
        for d in x["docs"]:
            chave = (d["title"], d["text"][:200])
            if d["text"] and chave not in vistos:
                vistos.add(chave)
                docs.append({"page_content": d["text"],
                             "metadata": {"titulo": d["title"] or "sem_titulo",
                                          "arquivo_origem": "",
                                          "fonte": x["dataset"]}})
    return docs


# ==============================================================================
# 3. MÉTRICAS
# ==============================================================================
def normalizar(texto: str) -> str:
    """Mesma normalização SQuAD do HotpotQA (e do ALCE para STR-EM)."""
    texto = texto.lower()
    texto = "".join(ch for ch in texto if ch not in set(string.punctuation))
    texto = re.sub(r"\b(a|an|the)\b", " ", texto)
    return " ".join(texto.split())


def str_em(resposta: str, short_answers: List[List[str]]) -> float:
    """
    STR-EM do ASQA (ALCE): fração das perguntas desambiguadas cuja resposta curta
    — qualquer um dos aliases — aparece como substring da resposta longa.
    """
    if not short_answers:
        return 0.0
    alvo = normalizar(resposta)
    acertos = sum(
        1 for aliases in short_answers
        if any(normalizar(a) and normalizar(a) in alvo for a in aliases)
    )
    return acertos / len(short_answers)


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


def rouge_l(resposta: str, referencias: List[str]) -> float:
    """ROUGE-L F1 (LCS de tokens), máximo sobre as referências."""
    pred = normalizar(resposta).split()
    melhor = 0.0
    for ref in referencias:
        r = normalizar(ref).split()
        lcs = _lcs(pred, r)
        if not lcs:
            continue
        p, c = lcs / len(pred), lcs / len(r)
        melhor = max(melhor, 2 * p * c / (p + c))
    return melhor


def claim_recall(resposta: str, claims: List[str],
                 nli_fn: Optional[Callable[[str, str], bool]] = None) -> Optional[float]:
    """
    Claim recall do ELI5 (ALCE): fração das afirmações implicadas pela resposta.

    Exige um modelo de NLI (`nli_fn(premissa, hipotese) -> bool`). O ALCE usa um
    T5-XXL treinado em TRUE; um DeBERTa-NLI menor serve para comparação relativa
    entre configurações do HPO. Sem `nli_fn`, devolve None em vez de inventar.
    """
    if not claims or nli_fn is None:
        return None
    return sum(1 for c in claims if nli_fn(resposta, c)) / len(claims)


def avaliar(resposta: str, item: Dict, nli_fn=None) -> Dict[str, Optional[float]]:
    saida = {"rouge_l": rouge_l(resposta, item["answers"]) if item["answers"] else None}
    if item["dataset"] == "asqa":
        saida["str_em"] = str_em(resposta, item["short_answers"])
    else:
        saida["claim_recall"] = claim_recall(resposta, item["claims"], nli_fn)
    return saida


def score_principal(metricas: Dict[str, Optional[float]], dataset: str) -> float:
    """
    Métrica que guia a busca. Segue o ALCE: STR-EM no ASQA; no ELI5, claim
    recall quando há NLI, senão ROUGE-L (com a ressalva de que ROUGE-L premia
    sobreposição lexical, não correção).
    """
    if dataset == "asqa":
        return metricas.get("str_em") or 0.0
    cr = metricas.get("claim_recall")
    return cr if cr is not None else (metricas.get("rouge_l") or 0.0)