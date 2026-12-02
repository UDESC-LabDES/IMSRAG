#!/usr/bin/env python3
"""
Download do ELI5 para o HPO.

O QUE O REPOSITÓRIO facebookresearch/ELI5 OFERECE (verificado clonando-o):
o repositório NÃO hospeda os dados. O README diz literalmente "No, we are not
allowed to host processed Reddit or CommonCrawl data". Ele traz scripts que:

  1. baixam perguntas e respostas dos dumps do Reddit em files.pushshift.io
     (2011-07 a 2018-07; até 72 h numa máquina);
  2. baixam e tokenizam páginas do CommonCrawl CC-MAIN-2018-34 como documentos
     de suporte (cluster SLURM com 100 threads, ~48 h, >100 GB de saída);
  3. selecionam trechos por TF-IDF e fazem o split train/valid/test.

Esse caminho não roda numa máquina só, e o passo 1 depende do Pushshift, que
deixou de servir os dumps publicamente em 2023.

O MESMO README aponta a alternativa: "ELI5 is part of the KILT Benchmark. As
part of KILT, we provide annotations for the dev and test sets grounded into a
fixed Wikipedia snapshot" (github.com/facebookresearch/KILT). É a versão que
este script usa, porque é a que serve a um RAG:

  * perguntas e respostas de referência do ELI5 (mesmos ids de submissão do
    Reddit da lista oficial de splits);
  * PROVENANCE: as páginas da Wikipédia que sustentam a resposta — o que
    permite medir recall de recuperação e R-precision, como fizemos com os
    supporting facts do HotpotQA;
  * um corpus fixo (o KILT knowledge source, snapshot de 2019-08-01).

Etapas (todas idempotentes; rode uma de cada vez ou --etapas todas):

  repo    clona facebookresearch/ELI5 (lista de splits, exemplos públicos,
          compute_rouge.py de referência)
  kilt    baixa eli5-dev-kilt.jsonl (1.507 questões com respostas)
  corpus  percorre o kilt_knowledgesource.json (34,76 GiB) UMA vez e guarda só
          as páginas de provenance + uma amostra de páginas distratoras. Aceita
          o arquivo local (recomendado: baixe com `wget -c`, que retoma) ou lê
          direto da URL, sem gravar os 35 GB.

Uso:
    python3 download_eli5.py --etapas repo kilt
    wget -c http://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json -P data/eli5
    python3 download_eli5.py --etapas corpus --ks data/eli5/kilt_knowledgesource.json

Saídas em --dir (padrão data/eli5):
    eli5-dev-kilt.jsonl          split original do KILT
    eli5_corpus.jsonl            parágrafos indexáveis {page_content, metadata}
    eli5_corpus_manifesto.json   o que entrou no corpus e por quê
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from typing import Dict, Iterator, List, Optional, Set

URL_REPO_ELI5 = "https://github.com/facebookresearch/ELI5.git"
URL_KILT = "http://dl.fbaipublicfiles.com/KILT/"
ARQUIVOS_KILT = {
    "dev": "eli5-dev-kilt.jsonl",            # 1.507 linhas, 14,1 MiB, com respostas
    "train": "eli5-train-kilt.jsonl",        # 272.634 linhas, 548 MiB
    "test": "eli5-test_without_answers-kilt.jsonl",  # sem respostas: não serve ao HPO
}
URL_KS = URL_KILT + "kilt_knowledgesource.json"  # 34,76 GiB


# ------------------------------------------------------------------------------
# utilitários
# ------------------------------------------------------------------------------
def baixar(url: str, destino: str) -> None:
    if os.path.exists(destino) and os.path.getsize(destino) > 0:
        print(f"[=] {os.path.basename(destino)} já existe ({os.path.getsize(destino)/2**20:.1f} MiB).")
        return
    print(f"[↓] {url}")
    temporario = destino + ".parcial"
    inicio = time.time()
    with urllib.request.urlopen(url, timeout=60) as resp, open(temporario, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        lido = 0
        while True:
            bloco = resp.read(1 << 20)
            if not bloco:
                break
            f.write(bloco)
            lido += len(bloco)
            if total:
                print(f"\r    {lido/2**20:.1f}/{total/2**20:.1f} MiB", end="", flush=True)
    os.replace(temporario, destino)
    print(f"\n    ok em {time.time()-inicio:.0f}s")


def ler_jsonl(caminho: str) -> List[Dict]:
    with open(caminho, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def linhas_ks(origem: str) -> Iterator[str]:
    """Linhas do knowledge source, de arquivo local ou direto da URL."""
    if os.path.exists(origem):
        with open(origem, "r", encoding="utf-8") as f:
            yield from f
        return
    print("[i] Lendo o knowledge source direto da URL (sem gravar os 35 GB). Uma "
          "queda de conexão obriga a recomeçar — com arquivo local, `wget -c` retoma.")
    with urllib.request.urlopen(origem, timeout=120) as resp:
        for linha in resp:
            yield linha.decode("utf-8")


# ------------------------------------------------------------------------------
# etapas
# ------------------------------------------------------------------------------
def etapa_repo(diretorio: str) -> None:
    destino = os.path.join(diretorio, "ELI5_repo")
    if os.path.isdir(os.path.join(destino, ".git")):
        print(f"[=] Repositório já clonado em {destino}.")
    else:
        print(f"[↓] Clonando {URL_REPO_ELI5}")
        subprocess.run(["git", "clone", "--depth", "1", URL_REPO_ELI5, destino], check=True)
    splits = os.path.join(destino, "data_creation", "pre_computed",
                          "explainlikeimfive_split_keys.json")
    if os.path.exists(splits):
        with open(splits, "r", encoding="utf-8") as f:
            chaves = json.load(f)
        print("[i] Splits oficiais: " + ", ".join(f"{k}={len(v)}" for k, v in chaves.items()))
    print("[i] O repositório não contém os dados processados (Reddit/CommonCrawl não "
          "podem ser redistribuídos). Os scripts de criação dependem do Pushshift e de "
          "um cluster SLURM; este pipeline usa a versão KILT, indicada no próprio README.")


def etapa_kilt(diretorio: str, splits: List[str]) -> None:
    for split in splits:
        if split == "test":
            print("[!] O test do KILT vem sem respostas; não serve para o HPO. Pulando.")
            continue
        destino = os.path.join(diretorio, ARQUIVOS_KILT[split])
        baixar(URL_KILT + ARQUIVOS_KILT[split], destino)
        itens = ler_jsonl(destino)
        com_resp = sum(1 for x in itens if any(o.get("answer") for o in x.get("output", [])))
        com_prov = sum(1 for x in itens if any(o.get("provenance") for o in x.get("output", [])))
        n_resp = [sum(1 for o in x.get("output", []) if o.get("answer")) for x in itens]
        print(f"[i] {split}: {len(itens)} questões | {com_resp} com resposta "
              f"(média {sum(n_resp)/max(1,len(n_resp)):.1f} referências) | "
              f"{com_prov} com provenance na Wikipédia")
        if com_prov == 0:
            print("[!] Nenhuma questão com provenance: recall do ouro e R-precision "
                  "ficarão indefinidos, e o corpus terá só distratores.")


def _paragrafos(pagina: Dict, min_palavras: int, max_paragrafos: int) -> List[str]:
    """Parágrafos úteis de uma página do KILT (o 0 é o título; 'Section::::' são cabeçalhos)."""
    saida = []
    for texto in (pagina.get("text") or [])[1:]:
        texto = texto.strip()
        if not texto or texto.startswith("Section::::") or texto.startswith("BULLET::::"):
            continue
        if len(texto.split()) < min_palavras:
            continue
        saida.append(texto)
        if len(saida) >= max_paragrafos:
            break
    return saida


def etapa_corpus(diretorio: str, ks: str, distratores: int, min_palavras: int,
                 max_paragrafos: int, seed: int, limite_linhas: Optional[int]) -> None:
    dev = os.path.join(diretorio, ARQUIVOS_KILT["dev"])
    if not os.path.exists(dev):
        raise SystemExit("Rode antes a etapa 'kilt'.")
    itens = ler_jsonl(dev)

    ouro: Set[str] = set()
    for x in itens:
        for o in x.get("output", []):
            for p in o.get("provenance") or []:
                if p.get("wikipedia_id"):
                    ouro.add(str(p["wikipedia_id"]))
    print(f"[i] {len(ouro)} páginas de provenance a recuperar do knowledge source.")

    # Distratores por amostragem de reservatório: uniforme sobre o snapshot inteiro
    # numa única passada. Páginas aleatórias são distratores mais FÁCEIS que os do
    # HotpotQA (que eram tematicamente próximos) — registrado no manifesto.
    rng = random.Random(seed)
    reservatorio: List[Dict] = []
    paginas_ouro: Dict[str, Dict] = {}
    vistos = 0
    inicio = time.time()
    for linha in linhas_ks(ks):
        vistos += 1
        if limite_linhas and vistos > limite_linhas:
            break
        try:
            pagina = json.loads(linha)
        except json.JSONDecodeError:
            continue
        wid = str(pagina.get("wikipedia_id"))
        if wid in ouro:
            paginas_ouro[wid] = pagina
        elif distratores > 0:
            if len(reservatorio) < distratores:
                reservatorio.append(pagina)
            else:
                j = rng.randint(0, vistos - 1)
                if j < distratores:
                    reservatorio[j] = pagina
        if vistos % 200_000 == 0:
            print(f"    {vistos:,} páginas lidas | ouro {len(paginas_ouro)}/{len(ouro)} | "
                  f"{(time.time()-inicio)/60:.1f} min", flush=True)

    faltando = len(ouro) - len(paginas_ouro)
    print(f"[i] Lidas {vistos:,} páginas em {(time.time()-inicio)/60:.1f} min. "
          f"Ouro encontrado: {len(paginas_ouro)}/{len(ouro)}"
          + (f" ({faltando} ausentes do snapshot)" if faltando else "") + ".")

    saida = os.path.join(diretorio, "eli5_corpus.jsonl")
    n_par = 0
    with open(saida, "w", encoding="utf-8") as f:
        for origem, paginas in (("ouro", paginas_ouro.values()), ("distrator", reservatorio)):
            for pagina in paginas:
                titulo = pagina.get("wikipedia_title") or ""
                for i, texto in enumerate(_paragrafos(pagina, min_palavras, max_paragrafos)):
                    f.write(json.dumps({
                        "page_content": texto,
                        "metadata": {"titulo": titulo, "wikipedia_id": str(pagina.get("wikipedia_id")),
                                     "paragrafo": i, "arquivo_origem": "", "fonte": origem},
                    }, ensure_ascii=False) + "\n")
                    n_par += 1

    manifesto = {
        "fonte": ks,
        "snapshot": "KILT knowledge source (Wikipedia 2019-08-01)",
        "questoes_dev": len(itens),
        "paginas_ouro": len(paginas_ouro),
        "paginas_ouro_ausentes": faltando,
        "paginas_distratoras": len(reservatorio),
        "distratores": "amostra uniforme do snapshot (mais fáceis que distratores temáticos)",
        "paragrafos": n_par,
        "min_palavras_paragrafo": min_palavras,
        "max_paragrafos_por_pagina": max_paragrafos,
        "seed": seed,
        "paginas_lidas": vistos,
    }
    with open(os.path.join(diretorio, "eli5_corpus_manifesto.json"), "w", encoding="utf-8") as f:
        json.dump(manifesto, f, ensure_ascii=False, indent=2)
    print(f"[✓] {n_par} parágrafos ({len(paginas_ouro)} páginas-ouro + "
          f"{len(reservatorio)} distratoras) em {saida}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download do ELI5 (versão KILT) para o HPO")
    ap.add_argument("--etapas", nargs="+", default=["repo", "kilt"],
                    choices=["repo", "kilt", "corpus", "todas"])
    ap.add_argument("--dir", default="data/eli5")
    ap.add_argument("--splits", nargs="+", default=["dev"], choices=["dev", "train", "test"])
    ap.add_argument("--ks", default=URL_KS,
                    help="kilt_knowledgesource.json local (recomendado) ou URL")
    ap.add_argument("--distratores", type=int, default=20_000,
                    help="Páginas aleatórias somadas às de provenance (dificulta a busca)")
    ap.add_argument("--min-palavras", type=int, default=20)
    ap.add_argument("--max-paragrafos", type=int, default=20,
                    help="Teto de parágrafos por página (as primeiras seções concentram o conteúdo)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limite-linhas", type=int, default=None,
                    help="Só para teste: para depois de N páginas do knowledge source")
    args = ap.parse_args()

    etapas = ["repo", "kilt", "corpus"] if "todas" in args.etapas else args.etapas
    os.makedirs(args.dir, exist_ok=True)
    if "repo" in etapas:
        etapa_repo(args.dir)
    if "kilt" in etapas:
        etapa_kilt(args.dir, args.splits)
    if "corpus" in etapas:
        etapa_corpus(args.dir, args.ks, args.distratores, args.min_palavras,
                     args.max_paragrafos, args.seed, args.limite_linhas)


if __name__ == "__main__":
    main()