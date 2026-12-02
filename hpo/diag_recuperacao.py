#!/usr/bin/env python3
"""
Diagnóstico de recuperação, sem LLM nenhum.

Responde três perguntas, em ordem, e cada uma elimina uma hipótese:

  1. Os parágrafos-ouro ESTÃO no índice? Se não estiverem, nada mais importa —
     é problema de construção do índice (pool, semente, estratificação), não de
     recuperação nem de hiperparâmetro.
  2. Com a PERGUNTA CRUA, o ouro aparece no top-k? Esta é a recuperação no seu
     melhor caso: sem expansão de consulta, sem limiar, sem grading. Se o recall
     já é baixo aqui, o problema é embedding/corpus, e mexer em k_docs,
     threshold ou grading não resolve.
  3. Qual a faixa de relevância do ouro contra a do ruído? É o que diz se
     `threshold_similarity` tem algum valor útil — e qual.

Roda em segundos por questão (só embedding + FAISS), então dá para usar 50 a 200
questões e ter um número confiável.

Uso:
    python3 diag_recuperacao.py \\
        --faiss-path bd/faiss_hotpot_train_multilingual-e5-large_pool2000_chunk500o80 \\
        --hotpot data/hotpot_train_v1.1.json --amostra 50

    # compara o efeito dos prefixos do e5 (só faz sentido se o índice usar 'passage: ')
    python3 diag_recuperacao.py ... --prefixo-consulta "query: "
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from typing import Dict, List, Set

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from hotpotqa_dataset import load_balanced_hotpotqa

EMBEDDINGS = {
    1: "sentence-transformers/all-mpnet-base-v2",
    2: "sentence-transformers/all-mpnet-base-v2",
    3: "sentence-transformers/all-mpnet-base-v2",
    4: "intfloat/multilingual-e5-large",
}


def titulos_do_indice(store: FAISS) -> Set[str]:
    """Lê os títulos direto do docstore — é a prova de que o ouro está (ou não) lá."""
    titulos = set()
    for doc in store.docstore._dict.values():
        titulo = doc.metadata.get("titulo") or doc.metadata.get("title")
        if titulo:
            titulos.add(str(titulo))
    return titulos


def main() -> None:
    p = argparse.ArgumentParser(description="Diagnóstico de recuperação (sem LLM)")
    p.add_argument("--faiss-path", required=True)
    p.add_argument("--hotpot", default="data/hotpot_train_v1.1.json")
    p.add_argument("--dataset", choices=("hotpot", "eli5"), default="hotpot")
    p.add_argument("--eli5", default="data/eli5/eli5-dev-kilt.jsonl")
    p.add_argument("--emb", type=int, default=4, choices=sorted(EMBEDDINGS))
    p.add_argument("--amostra", type=int, default=50)
    p.add_argument("--seed", type=int, default=42,
                   help="Use a MESMA semente do HPO para olhar as mesmas questões")
    p.add_argument("--estratificar-nivel", action="store_true")
    p.add_argument("--ks", nargs="+", type=int, default=[5, 10, 30, 50, 100])
    p.add_argument("--prefixo-consulta", default="",
                   help="Ex.: 'query: ' para modelos e5")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    modelo = EMBEDDINGS[args.emb]
    print(f"Carregando índice '{args.faiss_path}' com {modelo}...")
    embedder = HuggingFaceEmbeddings(
        model_name=modelo, model_kwargs={"device": args.device}
    )
    store = FAISS.load_local(
        args.faiss_path, embeddings=embedder, allow_dangerous_deserialization=True
    )

    manifesto = os.path.join(args.faiss_path, "manifesto.json")
    if os.path.exists(manifesto):
        with open(manifesto, "r", encoding="utf-8") as f:
            info = json.load(f)
        print(f"Manifesto: pool={info.get('pool_questoes')} seed={info.get('seed')} "
              f"estratificado={info.get('estratificar_nivel')} "
              f"docs={info.get('n_documentos')} chunking={info.get('chunking', {}).get('estrategia')}")

    indexados = titulos_do_indice(store)
    print(f"Títulos distintos no índice: {len(indexados)}")

    if args.dataset == "eli5":
        import dataset_longform as dl

        brutos = [x for x in dl.carregar(args.eli5, "eli5") if x.get("gold_sets")]
        itens = [dl.como_item_hpo(x) for x in
                 dl.amostra_balanceada(brutos, args.amostra, seed=args.seed)]
    else:
        itens = load_balanced_hotpotqa(
            args.hotpot, total_samples=args.amostra, seed=args.seed,
            estratificar_nivel=args.estratificar_nivel,
        )

    # ---------------- 1. o ouro está no índice? ----------------
    presentes, ausentes = 0, 0
    faltando_exemplos: List[str] = []
    for item in itens:
        for titulo in item["supporting_titles"]:
            if titulo in indexados:
                presentes += 1
            else:
                ausentes += 1
                if len(faltando_exemplos) < 5:
                    faltando_exemplos.append(f"{item['id']}: {titulo!r}")
    total_ouro = presentes + ausentes
    print(f"\n[1] Parágrafos-ouro presentes no índice: {presentes}/{total_ouro} "
          f"({presentes/total_ouro:.0%})")
    if ausentes:
        print("    Exemplos ausentes:")
        for e in faltando_exemplos:
            print(f"      {e}")
        print("    -> O índice não cobre estas questões. Reconstrua com o mesmo "
              "--seed/--estratificar-nivel do HPO e --pool maior; nenhuma "
              "configuração de recuperação recupera o que não foi indexado.")
        if presentes == 0:
            return

    # ---------------- 2. recall@k com a pergunta crua ----------------
    maior_k = max(args.ks)
    acertos = {k: [] for k in args.ks}
    rank_do_ouro: List[int] = []
    rel_ouro: List[float] = []
    rel_ruido: List[float] = []

    try:
        relevancia = store._select_relevance_score_fn()
    except Exception:
        relevancia = None

    nota_prefixo = f" com prefixo {args.prefixo_consulta!r}" if args.prefixo_consulta else ""
    print(f"\n[2] Recuperando top-{maior_k} para {len(itens)} perguntas cruas{nota_prefixo}...")
    for n, item in enumerate(itens, 1):
        vetor = embedder.embed_query(args.prefixo_consulta + item["question"])
        resultados = store.similarity_search_with_score_by_vector(vetor, k=maior_k)
        titulos = [
            str(d.metadata.get("titulo") or d.metadata.get("title") or "")
            for d, _ in resultados
        ]
        ouro = set(item["supporting_titles"]) & indexados
        if not ouro:
            continue

        for k in args.ks:
            achou = len(ouro & set(titulos[:k]))
            acertos[k].append(achou / len(ouro))

        for posicao, (titulo, (_, score)) in enumerate(zip(titulos, resultados), 1):
            rel = relevancia(score) if relevancia else score
            if titulo in ouro:
                rank_do_ouro.append(posicao)
                rel_ouro.append(rel)
            else:
                rel_ruido.append(rel)

        if n % 10 == 0:
            print(f"    {n}/{len(itens)}...")

    print("\n    recall do ouro por k (pergunta crua, sem limiar e sem grading):")
    for k in args.ks:
        if acertos[k]:
            print(f"      recall@{k:<4} = {statistics.fmean(acertos[k]):.3f}")

    if rank_do_ouro:
        rank_do_ouro.sort()
        print(f"\n    posição do ouro quando aparece: mediana={rank_do_ouro[len(rank_do_ouro)//2]}, "
              f"melhor={rank_do_ouro[0]}, pior={rank_do_ouro[-1]} "
              f"({len(rank_do_ouro)} ocorrências)")
    else:
        print("\n    [!] O ouro NÃO apareceu em nenhum top-k, e ele está no índice. "
              "Isso aponta para o embedding: modelo diferente do usado na indexação, "
              "ou prefixos do e5 ('query: '/'passage: ') inconsistentes entre índice "
              "e consulta.")

    # ---------------- 3. faixa de relevância ----------------
    if rel_ouro and rel_ruido:
        print(f"\n[3] Relevância (a régua do threshold_similarity):")
        print(f"      ouro : média={statistics.fmean(rel_ouro):.3f} "
              f"min={min(rel_ouro):.3f} max={max(rel_ouro):.3f}")
        print(f"      ruído: média={statistics.fmean(rel_ruido):.3f} "
              f"min={min(rel_ruido):.3f} max={max(rel_ruido):.3f}")
        sugerido = statistics.fmean(rel_ouro) - 2 * (statistics.pstdev(rel_ouro) or 0.01)
        print(f"      -> um limiar acima de {min(rel_ouro):.2f} já descarta parte do ouro; "
              f"como ponto de partida, algo em torno de {max(0.0, sugerido):.2f}.")


if __name__ == "__main__":
    main()