# HPO do RAG no ELI5

Otimização de hiperparâmetros (HPO) de um sistema RAG construído com LangGraph e Ollama, avaliada no dataset **ELI5 (versão KILT)**: perguntas abertas com respostas longas e páginas da Wikipédia anotadas como fonte.

> **Reexecução (branch `hpo-reexecucao`).** Este README descreve a rodada de 22/10/2026. As mudanças da rodada nova (métrica por estágio com F1 de contexto e BERTScore, recusa com mensagem fixa, holdout de 200 com análise estatística, latência) e os comandos do piloto estão em [docs/MUDANCAS_REEXECUCAO.md](docs/MUDANCAS_REEXECUCAO.md).

A busca é **bayesiana** (processo gaussiano + Expected Improvement) e roda em três estágios, nesta ordem:

1. **limiares:** `threshold_similarity`, `lambda_mult` e `grading_aprovacao`, que decidem *quais* documentos chegam ao gerador;
2. **topk:** `k_docs` e `fetch_k`, que decidem *quantos* documentos entram;
3. **llm:** `temperature`, `top_p`, `top_k` e `repeat_penalty`, que controlam a decodificação.

Cada estágio parte dos valores atuais de produção. Um candidato só substitui o valor atual se vencer por mais de um erro padrão e se repetir a vitória numa amostra separada. No fim, produção e resultado otimizado são comparados em 100 questões que não participaram do ajuste.

O passo a passo detalhado de cada etapa está em [docs/DOCUMENTACAO_TECNICA.md](docs/DOCUMENTACAO_TECNICA.md).

```text
download ELI5/KILT → corpus (páginas-ouro + distratoras) → chunking + FAISS
   → HPO por métrica (ROUGE-L, F1) → validação em holdout → gráficos SVG
```

## Requisitos

- **Python 3.9+** com: `langchain-core`, `langchain-community`, `langchain-huggingface`, `langchain-ollama`, `langgraph`, `faiss-cpu` (ou `faiss-gpu`), `sentence-transformers`, `transformers`, `torch`, `ragas`, `numpy`, `httpx`, `requests`, `psutil`, `pynvml`, `rouge` e `nltk`.
- **Ollama** em execução (`OLLAMA_HOST`, padrão `http://localhost:11434`) com os modelos:
  - `gemma4:26b`: gerador e grader;
  - `qwen3.5:9b`: juiz do review (RAGAS).
- **GPU** para construir o índice. O embedding do corpus com `multilingual-e5-large` leva horas na CPU.
- **Disco:** cerca de 35 GiB para o *knowledge source* do KILT, usado só para montar o corpus.

> O [requirements.txt](requirements.txt) traz o `pip freeze` do servidor em que a rodada antiga rodou, mais o `bert-score` (e `scipy`, já no freeze, para a análise do holdout). As pastas `data/` e `bd/` estão no `.gitignore` e são criadas pelo pipeline.

### Módulos da raiz do repositório

Dentro do repositório IMSRAG, o HPO fica em `hpo/` e usa o `GraphState_full.py`, o `prompts.py` e o `extract_functions.py` da raiz, os mesmos da produção. Para rodar os scripts a partir de `hpo/`, a raiz precisa estar no `PYTHONPATH`:

```bash
cd hpo
export PYTHONPATH="$(git rev-parse --show-toplevel)"
python3 hpo_rag_full.py --dataset eli5 --prompts projeto ...
```

O `run_hpo_eli5.sh` faz isso sozinho. Use `--prompts projeto`: com o `GraphState_full.py` do repositório, `--prompts eli5` para com erro, porque os prompts do `prompts_eli5.py` já são os do `prompts.py`.

## Início rápido

```bash
# 1. Baixar o knowledge source do KILT uma vez (34,76 GiB; o -c permite retomar)
wget -c http://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json -P data/eli5

# 2. Rodar um piloto para medir o tempo por questão
python3 download_eli5.py --etapas repo kilt
python3 download_eli5.py --etapas corpus --ks data/eli5/kilt_knowledgesource.json
python3 build_faiss_hotpot.py --corpus-jsonl data/eli5/eli5_corpus.jsonl \
    --itens-jsonl data/eli5/eli5-dev-kilt.jsonl --emb 4 \
    --chunk-size 500 --chunk-overlap 80 --device cuda \
    --saida bd/faiss_eli5_corpus_multilingual-e5-large_chunk500o80
python3 hpo_rag_full.py --dataset eli5 --metrica rougel --review --prompts projeto \
    --faiss-path bd/faiss_eli5_corpus_multilingual-e5-large_chunk500o80 \
    --estagios limiares --trials limiares=1 --subamostra 4 \
    --saida-dir logs_hpo_eli5/piloto

# 3. Rodar o pipeline completo em segundo plano (ROUGE-L e F1)
MIN_QUESTAO=<minutos por questão medidos no piloto> \
    nohup ./run_hpo_eli5.sh > run_hpo_eli5.txt 2>&1 &
```

O [run_hpo_eli5.sh](run_hpo_eli5.sh) cobre todas as etapas. Ele pula download, corpus e índice quando os arquivos já existem e imprime uma estimativa de custo antes de começar. A rodada completa leva dias.

### Variáveis úteis do `run_hpo_eli5.sh`

| Variável | Padrão | Para quê |
|---|---|---|
| `METRICAS` | `por_estagio` | Uma rodada completa por item; `por_estagio` usa `METRICA_POR_ESTAGIO`, e `rougel f1` reproduz a rodada antiga |
| `METRICA_POR_ESTAGIO` | `limiares=f1_contexto,topk=f1_contexto,llm=bertscore` | Métrica que julga cada estágio |
| `BERTSCORE_DEVICE` | `cpu` | Dispositivo do BERTScore |
| `POOL_HPO` / `SUBAMOSTRA` | 600 / 30 | Questões no pool e questões por avaliação |
| `TRIALS_LIMIARES` / `TRIALS_TOPK` / `TRIALS_LLM` | 25 / 20 / 25 | Avaliações por estágio |
| `CONFIRMAR` / `VALIDAR` | 30 / 200 | Questões da confirmação e do holdout final |
| `MARGEM` | 1.0 | Múltiplo do erro padrão exigido para trocar de líder |
| `LIMITES` | `threshold_similarity=0.65,0.78` | Faixa de busca; recalcule com `diag_recuperacao.py` no servidor antes da rodada |
| `REVIEW` | 1 | Liga o review com RAGAS |
| `MIN_QUESTAO` | 1.5 | Minutos por questão usados na estimativa de custo |
| `RETOMAR` | 0 | Continua do checkpoint (use com `DATA=<data do início>`) |
| `PULAR_DOWNLOAD` / `PULAR_CORPUS` / `PULAR_INDICE` / `PULAR_HPO` | 0 | Pula etapas |
| `CONFIRMA` | 0 | Dispensa a pausa de 20 s antes de iniciar |

Para retomar uma rodada interrompida:

```bash
DATA=20261022 RETOMAR=1 PULAR_DOWNLOAD=1 PULAR_CORPUS=1 PULAR_INDICE=1 CONFIRMA=1 \
    nohup ./run_hpo_eli5.sh > retomada.txt 2>&1 &
```

Todas as opções do script principal: `python3 hpo_rag_full.py --help`.

## Saídas

| Caminho | Conteúdo |
|---|---|
| `logs_hpo_eli5/<DATA>/<metrica>/melhores_parametros_*.json` | Parâmetros finais, decisão de cada estágio e resultado da validação |
| `logs_hpo_eli5/<DATA>/<metrica>/avaliacoes_*.jsonl` | Uma linha por avaliação, com o detalhe de cada questão |
| `logs_hpo_eli5/<DATA>/<metrica>/checkpoint_hpo.json` | Estado do otimizador, usado para retomar |
| `logs_hpo_eli5/<DATA>/<metrica>/cache_grading.json` | Notas do grader reaproveitadas entre avaliações |
| `logs_hpo_eli5/<DATA>/<metrica>/hpo_full.txt` | Log completo |
| `figuras_eli5/<DATA>/<metrica>/*.svg` | Convergência, varredura dos parâmetros e validação |

Para levar os parâmetros vencedores ao projeto principal:

```bash
python3 aplicar_params.py --params logs_hpo_eli5/<DATA>/<metrica>/melhores_parametros_*.json            # mostra o diff
python3 aplicar_params.py --params logs_hpo_eli5/<DATA>/<metrica>/melhores_parametros_*.json --aplicar  # grava, com backup .bak
```

## Estrutura

| Arquivo | Papel |
|---|---|
| `run_hpo_eli5.sh` | Orquestra o pipeline completo |
| `hpo_rag_full.py` | Núcleo: executor do RAG, função objetivo, otimizadores e validação |
| `bayes_opt.py` | Processo gaussiano + Expected Improvement em numpy |
| `espaco_busca.py` | Valores de produção, limites e estágios dos hiperparâmetros |
| `GraphState_full.py` | Nós do grafo LangGraph do projeto |
| `grading_paralelo.py` | Grading paralelo com cache persistente de notas |
| `metricas_eli5.py` | ROUGE-L, F1, R-precision e KILT-RL (protocolo KILT) |
| `download_eli5.py`, `dataset_longform.py` | Download, normalização e amostragem do ELI5 |
| `chunking.py`, `build_faiss_hotpot.py` | Chunking por tokens e construção do índice FAISS |
| `diag_recuperacao.py` | Diagnóstico de recuperação sem LLM (faixa útil do limiar) |
| `prompts_eli5.py` | Prompts em inglês para resposta longa |
| `plot_hpo.py`, `aplicar_params.py`, `agregacao.py` | Gráficos, aplicação dos parâmetros e agregação de resultados |
| `hotpotqa_dataset.py`, `prompts_hotpot.py`, `prompts.py` | Modo HotpotQA (`--dataset hotpot`) e prompts originais do projeto |

## Resultados da rodada 20261022

### Parâmetros: warm-start × otimizado

O warm-start são os valores de produção usados como ponto de partida. Em negrito, o que o HPO alterou.

| Estágio | Parâmetro | Warm-start (produção) | Otimizado (ROUGE-L) | Otimizado (F1) |
|---|---|---|---|---|
| limiares | `threshold_similarity` | 0,90 | **0,65** | 0,90 |
| limiares | `lambda_mult` | 0,50 | **0,90** | 0,50 |
| limiares | `grading_aprovacao` | 0,60 | **0,26** | 0,60 |
| topk | `k_docs` | 30 | 30 | 30 |
| topk | `fetch_k` | 50 | 50 | 50 |
| llm | `temperature` | 0,20 | 0,20 | 0,20 |
| llm | `top_p` | 0,90 | 0,90 | 0,90 |
| llm | `top_k` | 40 | 40 | 40 |
| llm | `repeat_penalty` | 1,22 | 1,22 | 1,22 |
| fixo | `num_predict` / `num_ctx` | 3096 / 8192 | 3096 / 8192 | 3096 / 8192 |
| **score** | ROUGE-L — busca (30 questões) | 0,2069 | 0,2138 (**Δ +0,0069**) | — |
| **score** | F1 — busca (30 questões) | 0,2489 | — | 0,2489 (Δ 0) |
| **score** | ROUGE-L — confirmação (30) | 0,1968 | 0,2027 (**Δ +0,0058**) | não executada |
| **score** | F1 — confirmação (30) | 0,2383 | 0,2537 (**Δ +0,0154**) | não executada |
| **score** | ROUGE-L — holdout (100) | 0,2075 · 0,2100 | 0,2068 (**Δ −0,0007**) | 0,2126 (Δ +0,0026) |
| **score** | F1 — holdout (100) | 0,2552 · 0,2593 | 0,2612 (**Δ +0,0061**) | 0,2623 (Δ +0,0030) |

Cada Δ compara com o warm-start da mesma rodada. No holdout, o warm-start foi reexecutado em cada rodada e aparece como "rodada ROUGE-L · rodada F1"; a diferença entre as duas execuções é ruído do LLM. Na coluna F1 os parâmetros finais são iguais ao warm-start, então os Δ dela medem só esse ruído.

O único Δ estatisticamente diferente de zero é o F1 da configuração ROUGE-L na confirmação (IC 95% +0,0015 a +0,0294). No holdout, maior e separado das questões usadas na busca, esse ganho cai para +0,0061, com IC cruzando zero. Os intervalos de confiança de todas as linhas estão na seção 15.2 da [documentação técnica](docs/DOCUMENTACAO_TECNICA.md).

### Validação no holdout

| Métrica | Parâmetros alterados | Holdout (100 questões): produção → otimizado | Δ pareado (IC 95%) |
|---|---|---|---|
| ROUGE-L | `threshold_similarity=0.65`, `lambda_mult=0.9`, `grading_aprovacao=0.26` | 0,2075 → 0,2068 | −0,0007 (−0,0066; +0,0053) |
| F1 | nenhum (produção mantida nos três estágios) | 0,2593 → 0,2623 | +0,0030 (−0,0032; +0,0092), só ruído: parâmetros idênticos |

Nenhuma das duas métricas de resposta mudou de forma mensurável. Os limiares otimizados, porém, melhoraram muito a recuperação no holdout: recall das páginas-ouro de 0,32 para 0,55, R-precision de 0,37 para 0,50, e respostas geradas sem nenhum documento de 38% para 0%. ROUGE-L e F1 contra as respostas do Reddit quase não distinguem uma resposta ancorada de uma sem contexto. A análise completa está nas seções 15 e 16 da [documentação técnica](docs/DOCUMENTACAO_TECNICA.md).
