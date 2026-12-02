#!/usr/bin/env python3
"""
Constrói o índice FAISS do HotpotQA usado pelo HPO.

O grafo de GraphState_full.py recupera de um FAISS local carregado por
`FAISS.load_local`. Para otimizar hiperparâmetros contra o HotpotQA é preciso um
índice com o corpus do HotpotQA e com os mesmos metadados que os nós do projeto
leem ('titulo', 'arquivo_origem') — é o que este script gera.

O índice é construído UMA vez e reutilizado por todas as avaliações do HPO: o
corpus tem que ser fixo, senão a variação da recuperação se confunde com o
efeito dos hiperparâmetros.

Exemplo:
    python3 build_faiss_hotpot.py --emb 4 --pool 2000 \
        --hotpot hotpot_train_v1.1.json

Isso indexa os parágrafos (ouro + distratores) de 2000 questões balanceadas,
cobrindo com folga qualquer amostra de HPO tirada com a mesma semente.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from chunking import criar_contador, criar_fatiador, estatisticas_tokens
from hotpotqa_dataset import extrair_corpus, load_balanced_hotpotqa

# Mesmos modelos de embedding do _constroeGrafo original.
EMBEDDINGS = {
    1: "sentence-transformers/all-mpnet-base-v2",
    2: "sentence-transformers/all-mpnet-base-v2",
    3: "sentence-transformers/all-mpnet-base-v2",
    4: "intfloat/multilingual-e5-large",
}


def caminho_padrao(emb_switch: int, pool: int, split: str, chunk: str) -> str:
    nome = EMBEDDINGS[emb_switch].split("/")[-1]
    marca = "dev" if "dev" in os.path.basename(split) else "train"
    sufixo = "todas" if pool <= 0 else f"pool{pool}"
    return f"bd/faiss_hotpot_{marca}_{nome}_{sufixo}_{chunk}"


def main() -> None:
    p = argparse.ArgumentParser(description="Indexa o corpus do HotpotQA em FAISS")
    p.add_argument("--hotpot", default="data/hotpot_train_v1.1.json",
                   help="Split do HotpotQA (padrão: onde o download_datasets.py grava)")
    p.add_argument("--emb", type=int, default=4, choices=sorted(EMBEDDINGS),
                   help="Switch de embedding (o mesmo usado no HPO)")
    p.add_argument("--pool", type=int, default=4000,
                   help="Nº de questões cujos parágrafos entram no índice "
                        "(0 = todas as questões do arquivo)")
    p.add_argument("--seed", type=int, default=42,
                   help="Deve ser a mesma semente da amostra do HPO")
    p.add_argument("--estratificar-nivel", action="store_true",
                   help="TEM de casar com a flag usada no HPO: a estratificação muda "
                        "as células do sorteio e, com ela, QUAIS questões entram — "
                        "índice e pool divergentes deixam parágrafos-ouro de fora")
    p.add_argument("--saida", default=None)
    p.add_argument("--corpus-jsonl", default=None,
                   help="Corpus pronto (ex.: data/eli5/eli5_corpus.jsonl do download_eli5.py), "
                        "uma linha {page_content, metadata} por parágrafo. Substitui o HotpotQA")
    p.add_argument("--itens-jsonl", default=None,
                   help="Questões cobertas pelo corpus (ex.: data/eli5/eli5-dev-kilt.jsonl); "
                        "os ids vão ao manifesto para a verificação de cobertura do HPO")
    p.add_argument("--chunk-size", type=int, default=500,
                   help="Tamanho do chunk em TOKENS (padrão: 500)")
    p.add_argument("--chunk-overlap", type=int, default=80,
                   help="Sobreposição entre chunks em TOKENS (padrão: 80)")
    p.add_argument("--sem-chunking", action="store_true",
                   help="Um documento por parágrafo, como antes")
    p.add_argument("--agrupar-por-titulo", action="store_true",
                   help="Concatena os parágrafos de um mesmo título antes de fatiar "
                        "(é o que faz o chunk de 500 tokens ter efeito no HotpotQA)")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", default="cpu",
                   help="'cuda' aqui vale muito: na CPU o e5-large leva horas, "
                        "e a GPU está livre antes do HPO começar")
    args = p.parse_args()

    marca_chunk = (
        "sem_chunking" if args.sem_chunking
        else f"chunk{args.chunk_size}o{args.chunk_overlap}"
        + ("_agrupado" if args.agrupar_por_titulo else "")
    )
    if args.corpus_jsonl:
        nome_emb = EMBEDDINGS[args.emb].split("/")[-1]
        base = os.path.splitext(os.path.basename(args.corpus_jsonl))[0]
        saida = args.saida or f"bd/faiss_{base}_{nome_emb}_{marca_chunk}"
    else:
        saida = args.saida or caminho_padrao(args.emb, args.pool, args.hotpot, marca_chunk)
    if os.path.exists(saida):
        raise SystemExit(f"'{saida}' já existe. Apague ou use --saida.")

    if args.corpus_jsonl:
        with open(args.corpus_jsonl, "r", encoding="utf-8") as f:
            corpus = [json.loads(l) for l in f if l.strip()]
        itens = []
        if args.itens_jsonl:
            with open(args.itens_jsonl, "r", encoding="utf-8") as f:
                itens = [{"id": str(json.loads(l).get("id"))} for l in f if l.strip()]
        print(f"Corpus pronto: {len(corpus)} parágrafos de '{args.corpus_jsonl}' "
              f"({len(itens)} questões no manifesto).")
        args.hotpot = args.corpus_jsonl
    # pool <= 0 indexa o arquivo inteiro (necessário para o split de avaliação,
    # cujo corpus precisa cobrir todas as questões que serão perguntadas).
    total = args.pool if args.pool > 0 else 10**9
    if args.corpus_jsonl:
        pass
    elif not os.path.exists(args.hotpot):
        raise SystemExit(
            f"Dataset não encontrado: '{args.hotpot}'.\n"
            "Baixe primeiro:  python3 download_datasets.py --dataset treino dev\n"
            "Ou aponte o arquivo com --hotpot <caminho>."
        )
    if not args.corpus_jsonl:
        itens = load_balanced_hotpotqa(
            args.hotpot, total_samples=total, seed=args.seed,
            estratificar_nivel=args.estratificar_nivel,
        )
        corpus = extrair_corpus(itens)
        print(f"Corpus: {len(corpus)} parágrafos únicos de {len(itens)} questões.")

    modelo = EMBEDDINGS[args.emb]

    # Agrupamento opcional: no HotpotQA cada "documento" chega partido em
    # parágrafos de ~50-90 tokens, então fatiar em 500 não cortaria nada. Juntar
    # os parágrafos do mesmo título antes de fatiar reproduz o índice "com
    # chunking" do projeto, onde o documento inteiro é que é fatiado.
    if args.agrupar_por_titulo:
        agrupado: Dict[str, Dict] = {}
        for d in corpus:
            titulo = d["metadata"]["titulo"]
            if titulo in agrupado:
                agrupado[titulo]["page_content"] += " " + d["page_content"]
            else:
                agrupado[titulo] = {"page_content": d["page_content"],
                                    "metadata": dict(d["metadata"])}
        unidades = list(agrupado.values())
        print(f"Agrupados por título: {len(corpus)} parágrafos -> {len(unidades)} documentos.")
    else:
        unidades = corpus

    contar, fonte_contagem = criar_contador(None if args.sem_chunking else modelo)
    stats_entrada = estatisticas_tokens(
        [u["page_content"] for u in unidades], contar, args.chunk_size
    )
    print(f"Tokens por documento de entrada ({fonte_contagem}): {stats_entrada}")

    if args.sem_chunking:
        descricao_chunk = "sem chunking (1 documento por unidade)"
        docs = [Document(page_content=u["page_content"], metadata=u["metadata"])
                for u in unidades]
    else:
        fatiar, descricao_chunk = criar_fatiador(
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            modelo_embedding=modelo,
        )
        print(f"Fatiando: {descricao_chunk}")
        docs = []
        for u in unidades:
            pedacos = fatiar(u["page_content"])
            for i, pedaco in enumerate(pedacos):
                metadados = dict(u["metadata"])
                metadados.update({"chunk": i, "n_chunks": len(pedacos)})
                docs.append(Document(page_content=pedaco, metadata=metadados))
        fatiados = sum(1 for u in unidades if contar(u["page_content"]) > args.chunk_size)
        print(f"Chunks: {len(unidades)} documentos -> {len(docs)} chunks "
              f"({fatiados} documentos precisaram ser divididos).")
        if not fatiados:
            print(f"[!] Nenhum documento passou de {args.chunk_size} tokens: o chunking "
                  "não teve efeito. Considere --agrupar-por-titulo ou um chunk menor.")

    stats_saida = estatisticas_tokens([d.page_content for d in docs], contar, args.chunk_size)
    print(f"Tokens por chunk indexado: {stats_saida}")
    if stats_saida.get("acima_do_limite"):
        print(f"[!] {stats_saida['acima_do_limite']} chunks acima de {args.chunk_size} tokens "
              "serão truncados pelo encoder.")

    # Aviso de contexto: k_docs chunks grandes podem estourar o num_ctx do gerador.
    orcamento = 8192 - 3096  # num_ctx - num_predict dos parâmetros de produção
    if stats_saida.get("media"):
        cabem = int(orcamento / max(1.0, stats_saida["media"]))
        print(f"[i] Com ~{stats_saida['media']:.0f} tokens/chunk, cabem ~{cabem} chunks "
              f"no contexto do gerador (num_ctx 8192 - num_predict 3096). "
              f"k_docs acima disso será truncado na geração.")

    print(f"Embedding com {modelo} em {args.device}...")
    embedder = HuggingFaceEmbeddings(
        model_name=modelo,
        model_kwargs={"device": args.device},
        encode_kwargs={"batch_size": args.batch, "normalize_embeddings": True},
    )

    inicio = time.perf_counter()
    store = FAISS.from_documents(docs, embedder)
    os.makedirs(os.path.dirname(saida) or ".", exist_ok=True)
    store.save_local(saida)
    duracao = time.perf_counter() - inicio

    with open(os.path.join(saida, "manifesto.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "fonte": args.hotpot,
                "embedding_model": modelo,
                "emb_switch": args.emb,
                "pool_questoes": (len(itens) if args.corpus_jsonl
                                  else (args.pool if args.pool > 0 else len(itens))),
                "seed": args.seed,
                "estratificar_nivel": args.estratificar_nivel,
                "n_documentos": len(docs),
                "chunking": {
                    "ativo": not args.sem_chunking,
                    "chunk_size_tokens": None if args.sem_chunking else args.chunk_size,
                    "chunk_overlap_tokens": None if args.sem_chunking else args.chunk_overlap,
                    "agrupado_por_titulo": args.agrupar_por_titulo,
                    "estrategia": descricao_chunk,
                    "contagem_tokens": fonte_contagem,
                    "tokens_por_chunk": stats_saida,
                },
                "ids_questoes": [i["id"] for i in itens],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Índice salvo em '{saida}' ({len(docs)} chunks, {duracao/60:.1f} min).")
    print("Passe este caminho ao HPO com --faiss-path.")


if __name__ == "__main__":
    main()