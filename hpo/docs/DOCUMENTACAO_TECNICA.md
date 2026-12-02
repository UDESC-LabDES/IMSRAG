# Documentação técnica — HPO do RAG no ELI5

Este documento descreve, etapa por etapa, o código de **otimização de hiperparâmetros (HPO)** do sistema RAG deste repositório, avaliado no dataset **ELI5 (versão KILT)**. O objetivo é explicar *o que* cada peça faz, *por que* ela existe e *como* elas se conectam, sem descer ao nível de cada linha de código.

---

## Sumário

1. [Visão geral](#1-visão-geral)
2. [Mapa dos arquivos](#2-mapa-dos-arquivos)
3. [Etapa 1 — Dados (ELI5/KILT)](#3-etapa-1--dados-eli5kilt)
4. [Etapa 2 — Corpus de documentos](#4-etapa-2--corpus-de-documentos)
5. [Etapa 3 — Chunking e índice FAISS](#5-etapa-3--chunking-e-índice-faiss)
6. [Etapa 4 — O sistema RAG avaliado (grafo LangGraph)](#6-etapa-4--o-sistema-rag-avaliado-grafo-langgraph)
7. [Etapa 5 — Espaço de busca](#7-etapa-5--espaço-de-busca)
8. [Etapa 6 — Função objetivo](#8-etapa-6--função-objetivo)
9. [Etapa 7 — Métricas (protocolo KILT)](#9-etapa-7--métricas-protocolo-kilt)
10. [Etapa 8 — Otimização bayesiana (GP + EI)](#10-etapa-8--otimização-bayesiana-gp--ei)
11. [Etapa 9 — Otimizador em estágios, margem e confirmação](#11-etapa-9--otimizador-em-estágios-margem-e-confirmação)
12. [Etapa 10 — Validação final e artefatos de saída](#12-etapa-10--validação-final-e-artefatos-de-saída)
13. [Etapa 11 — Gráficos e aplicação dos parâmetros](#13-etapa-11--gráficos-e-aplicação-dos-parâmetros)
14. [Controle de custo e robustez](#14-controle-de-custo-e-robustez)
15. [Resultados da rodada 20261022](#15-resultados-da-rodada-20261022)
16. [Observações e pontos de atenção](#16-observações-e-pontos-de-atenção)
17. [Referência rápida de comandos](#17-referência-rápida-de-comandos)

---

## 1. Visão geral

O sistema otimizado é um RAG (*Retrieval-Augmented Generation*): dada uma pergunta, ele expande a consulta, busca trechos num índice vetorial, filtra esses trechos com um LLM avaliador ("grader"), gera uma resposta longa e, opcionalmente, revisa a resposta com RAGAS.

Cada um desses passos tem hiperparâmetros (limiar de similaridade, quantos documentos buscar, temperatura do gerador etc.). O HPO procura a combinação que maximiza uma métrica de qualidade da resposta, medida contra as respostas de referência do ELI5.

```mermaid
flowchart LR
    A[1. Download<br/>ELI5 dev KILT] --> B[2. Corpus<br/>páginas-ouro + distratoras]
    B --> C[3. Chunking +<br/>índice FAISS]
    C --> D[4. Estimativa<br/>de custo dry-run]
    D --> E{5. HPO<br/>por métrica}
    E -->|rougel| F[Otimizador bayesiano<br/>em 3 estágios]
    E -->|f1| F
    F --> G[Validação em<br/>holdout disjunto]
    G --> H[melhores_parametros.json<br/>+ gráficos SVG]
```

Características centrais do desenho:

| Decisão | Motivo |
|---|---|
| **Warm-start** nos valores de produção | O valor atual sempre é avaliado primeiro e só é substituído se for superado com folga. |
| **Otimização em estágios** (limiares → top-k → LLM) | Recuperação define *que contexto* chega ao gerador; ajustar o gerador antes disso otimiza sobre um contexto que ainda vai mudar. |
| **Busca bayesiana conjunta** dentro de cada estágio | Cada avaliação custa minutos; GP + EI é eficiente em amostras e captura interação entre parâmetros. |
| **Margem de erro padrão** para trocar de líder | Evita a "maldição do vencedor" (escolher o máximo de várias estimativas ruidosas). |
| **Confirmação em amostra disjunta** | Separa "ganhou de fato" de "ganhou nas 30 perguntas da busca". |
| **Validação final em holdout** | Reporta o ganho em questões que nunca participaram do ajuste. |
| **Checkpoint + caches** | Rodadas de dias via `nohup` sobrevivem a quedas e não repetem avaliações. |

---

## 2. Mapa dos arquivos

| Arquivo | Papel | Etapa |
|---|---|---|
| [run_hpo_eli5.sh](../run_hpo_eli5.sh) | Orquestrador do pipeline completo (dados → índice → HPO → gráficos). | todas |
| [download_eli5.py](../download_eli5.py) | Baixa o split dev do ELI5/KILT e monta o corpus a partir do *knowledge source* do KILT. | 1, 2 |
| [dataset_longform.py](../dataset_longform.py) | Carrega/normaliza ELI5 (e ASQA), amostragem estratificada, adaptação ao formato do HPO. | 1 |
| [chunking.py](../chunking.py) | Fatiamento dos textos em chunks contados por **tokens**. | 3 |
| [build_faiss_hotpot.py](../build_faiss_hotpot.py) | Gera o índice FAISS (apesar do nome, também indexa o corpus do ELI5 via `--corpus-jsonl`). | 3 |
| [diag_recuperacao.py](../diag_recuperacao.py) | Diagnóstico de recuperação sem LLM; mede a faixa útil do limiar. | 3 (apoio) |
| [GraphState_full.py](../GraphState_full.py) | Nós do grafo LangGraph do projeto (estado, recuperação, grading, geração, review). | 4 |
| [prompts_eli5.py](../prompts_eli5.py) | Prompts em inglês para resposta longa (gerador, graders, expansão de consulta). | 4 |
| [grading_paralelo.py](../grading_paralelo.py) | Nó de grading reescrito: paralelo, com cache persistente de notas. | 4 |
| [espaco_busca.py](../espaco_busca.py) | Valores de produção, limites, estágios e arredondamento dos hiperparâmetros. | 5 |
| [hpo_rag_full.py](../hpo_rag_full.py) | Núcleo do HPO: executor do RAG, função objetivo, otimizadores, laço principal. | 4, 6, 9, 10 |
| [metricas_eli5.py](../metricas_eli5.py) | ROUGE-L, F1, R-precision e KILT-RL no protocolo oficial do KILT. | 7 |
| [bayes_opt.py](../bayes_opt.py) | Processo gaussiano + Expected Improvement em numpy puro. | 8 |
| [plot_hpo.py](../plot_hpo.py) | Gera os SVGs de convergência, varredura de parâmetros e validação. | 11 |
| [aplicar_params.py](../aplicar_params.py) | Reescreve os hiperparâmetros vencedores nos arquivos do projeto. | 11 |
| [agregacao.py](../agregacao.py) | Agregação de resultados por tipo/método de busca (usada por relatórios). | 11 |
| `hotpotqa_dataset.py`, `prompts_hotpot.py`, `prompts.py` | Suporte ao modo HotpotQA (`--dataset hotpot`) e prompts originais em português. | — |

> **Por que `espaco_busca.py` é um módulo separado?** `hpo_rag_full.py` importa `GraphState_full`, que puxa torch, ragas e langchain. Os scripts de gráfico só precisam dos nomes e limites dos parâmetros, então importam o módulo leve.

---

## 3. Etapa 1 — Dados (ELI5/KILT)

**Arquivos:** `download_eli5.py --etapas repo kilt`, `dataset_longform.py`

### Como o ELI5 foi formado

O ELI5 (*Explain Like I'm Five*) foi proposto por Fan et al., *ELI5: Long Form Question Answering* (ACL 2019, [arXiv:1907.09190](https://arxiv.org/abs/1907.09190)). O que este projeto usa é a versão reempacotada pelo KILT (Petroni et al., *KILT: a Benchmark for Knowledge Intensive Language Tasks*, NAACL 2021, [arXiv:2009.02252](https://arxiv.org/abs/2009.02252)). A formação tem três camadas.

**1. Perguntas e respostas (Fan et al., seção 3.1).**
- As perguntas vêm do subreddit r/explainlikeimfive, até julho de 2018. Nele os usuários pedem explicações "compreensíveis para uma criança de cinco anos", então as respostas tendem a ser autocontidas e em linguagem simples.
- Filtro por votos: só entram perguntas com score ≥ 2 (duas avaliações positivas a mais que negativas) e com pelo menos uma resposta também com score ≥ 2. Isso resultou em **272 mil perguntas**.
- A resposta de referência de cada pergunta é a mais votada, e 63% das perguntas têm outras respostas válidas pelo mesmo critério. Por isso uma pergunta pode ter **várias referências**, de estilos e vocabulários diferentes.
- Em média, as perguntas têm 42,2 palavras e as respostas 130,6.
- Os splits de validação e teste foram sorteados entre perguntas **sem vizinho próximo por TF-IDF** no restante do dataset, para evitar que um modelo acerte por memorizar perguntas parecidas do treino. Divisão original: 237 mil de treino, 10 mil de validação e 25 mil de teste.

**2. Documentos de suporte (Fan et al., seção 3.1; não usados aqui).**
- Para cada pergunta, os autores buscaram as 100 páginas web mais relevantes num índice Lucene do Common Crawl de julho de 2018, excluindo o Reddit.
- Dessas páginas, extraíram 15 trechos com maior similaridade TF-IDF com a pergunta, mais uma frase de contexto antes e depois de cada um. Os trechos foram concatenados num "documento de suporte" de ~858 palavras em média.
- Numa amostra anotada pelos autores, 65% dos documentos de suporte continham a resposta completa e 92% continham informação relevante.
- Esse caminho dependia dos dumps do Reddit no Pushshift (fora do ar desde 2023) e de processar o Common Crawl em cluster. Por isso não é reproduzível numa máquina só (ver docstring de `download_eli5.py`).

**3. Ancoragem na Wikipédia (KILT, seções 3.4 e 4).**
- O KILT fixou um único snapshot da Wikipédia, de **2019-08-01**, como base de conhecimento de todas as suas tarefas.
- No ELI5 não havia provenance prévia. Ela foi coletada **do zero, só para o dev e o test**, numa campanha no Amazon Mechanical Turk.
- Para cada pergunta, os anotadores julgaram se **quatro passagens pré-selecionadas** continham evidência suficiente para responder. As passagens vieram dos recuperadores de base do KILT (TF-IDF, DPR, RAG e BLINK + flair) e só entraram as que tinham pelo menos 10% de tokens em comum com as respostas.
- Cada passagem recebeu três anotações e virou provenance quando pelo menos duas a aprovaram. Instâncias com pouca sobreposição entre provenance e resposta (ROUGE-L < 0,15) foram revisadas manualmente.
- Divisão no KILT: **272.634** questões de treino (sem provenance anotada), **1.507** de dev e **600** de test (sem respostas públicas). No dev e no test há, em média, **4,69 respostas** e **1,18 página de provenance** por questão.

Duas consequências diretas para a leitura dos resultados deste HPO:

- **A provenance do ELI5 é ruidosa.** A concordância entre anotadores foi de 0,1 de kappa de Cohen no ELI5, contra 0,3 no Natural Questions. Os próprios autores observam que a resposta do ELI5 é uma explicação livre que "nem sempre pode ser ancorada na Wikipédia". Recall do ouro, R-precision e KILT-RL herdam esse ruído.
- **O ouro favorece o que os recuperadores de base encontram.** Como só passagens pré-selecionadas por TF-IDF/DPR/RAG/BLINK podiam virar provenance, uma página relevante que nenhum deles trouxe não conta como ouro. Isso pode subestimar a recuperação de um sistema que a encontre.

No formato KILT, cada linha do `eli5-dev-kilt.jsonl` tem `id`, `input` (a pergunta) e uma lista `output`. Cada item de `output` tem uma `answer` e a sua lista de `provenance` (`wikipedia_id`, `title`…). É desse formato que saem as **várias referências** usadas no máximo do ROUGE-L/F1 e os **vários conjuntos-ouro** usados na R-precision.

**Números observados na rodada 20261022** (log `hpo_full.txt`): o dev carregou 1.507 itens, sem descartes, e **todos os 1.507 têm provenance**. Por isso o filtro `--incluir-sem-provenance` não teve efeito.

### Por que a versão KILT

O repositório original do ELI5 não hospeda os dados (dependia do Pushshift, que saiu do ar). O próprio README aponta a versão **KILT**, que tem duas vantagens essenciais para um RAG:

- **Provenance:** para cada resposta, as páginas da Wikipédia que a sustentam. Isso permite medir se a recuperação trouxe o documento certo (recall do ouro, R-precision).
- **Corpus fixo:** um snapshot da Wikipédia (2019-08-01), o *knowledge source* do KILT.

Usa-se o **split dev** (`eli5-dev-kilt.jsonl`, 1.507 questões), porque o test do KILT não tem respostas.

### Normalização (`normalizar_eli5`)

Cada item do KILT é convertido para um formato comum:

```text
{ id, dataset: "eli5", type, question,
  answers:     [respostas de referência],
  gold_titles: [títulos das páginas de provenance],
  gold_sets:   [[títulos do conjunto 1], [conjunto 2], ...],   # um por resposta
  ... }
```

O campo `type` é um **estrato** pelo tamanho da pergunta (`pergunta_curta` ≤ 10 palavras, `pergunta_media` ≤ 18, `pergunta_longa`), usado como proxy de complexidade na amostragem.

### Amostragem

O laço principal (`main()` em `hpo_rag_full.py`) monta três conjuntos **disjuntos**:

| Conjunto | Tamanho (padrão do shell) | Uso | Como é sorteado |
|---|---|---|---|
| **Pool** | 600 (`POOL_HPO`) | Universo do HPO | `amostra_balanceada` — round-robin entre estratos, `seed=42` |
| **Busca** | 30 (`SUBAMOSTRA`) | Avaliar cada trial | `subamostra_estratificada` do pool, sorteada **uma vez** |
| **Confirmação** | 30 (`CONFIRMAR`) | Reconfirmar o vencedor de cada estágio | do pool, excluindo a busca, `seed+101` |
| **Holdout** | 100 (`VALIDAR`) | Validação final base × otimizado | das questões fora do pool, `seed+1` |

Na rodada 20261022 o pool saiu perfeitamente balanceado: 200 perguntas curtas, 200 médias e 200 longas. O recorte de busca ficou com 10 de cada.

Ponto importante: **todos os trials disputam nas mesmas 30 questões**. Sortear um recorte diferente a cada trial misturaria ruído de amostragem com efeito de hiperparâmetro.

Por padrão, questões sem provenance são descartadas (`--incluir-sem-provenance` as aceita).

---

## 4. Etapa 2 — Corpus de documentos

**Arquivo:** `download_eli5.py --etapas corpus`

O *knowledge source* do KILT tem ~35 GiB (toda a Wikipédia). Indexá-lo inteiro seria inviável, então `etapa_corpus` faz **uma única passada** no arquivo e guarda:

1. **Páginas-ouro:** todas as páginas citadas como provenance em alguma questão do dev.
2. **Páginas distratoras:** 20.000 (`DISTRATORES`) páginas aleatórias, escolhidas por **amostragem de reservatório** — uniforme sobre o snapshot inteiro sem precisar saber o total de antemão.

Sem distratores a recuperação seria trivial (só existiriam documentos relevantes). O manifesto registra uma ressalva: distratores aleatórios são **mais fáceis** que distratores temáticos.

De cada página, `_paragrafos` extrai parágrafos úteis: ignora o título, cabeçalhos (`Section::::`), listas (`BULLET::::`) e parágrafos curtos demais.

**Saídas:** `data/eli5/eli5_corpus.jsonl` (um parágrafo por linha, com `titulo`, `wikipedia_id`, `fonte: ouro|distrator`) e `eli5_corpus_manifesto.json`.

---

## 5. Etapa 3 — Chunking e índice FAISS

**Arquivos:** `chunking.py`, `build_faiss_hotpot.py`, `diag_recuperacao.py`

### Chunking por tokens

`criar_fatiador` fatia textos em chunks de **500 tokens com sobreposição de 80** (`CHUNK_SIZE`, `CHUNK_OVERLAP`). A contagem é feita em tokens, não em caracteres, porque o limite real é o do encoder (512 tokens no e5-large). A fonte de contagem segue uma ordem de preferência:

1. tokenizer do próprio modelo de embedding (`transformers`);
2. `tiktoken` (`cl100k_base`);
3. heurística de ~4 caracteres por token.

O splitter preferido é o `RecursiveCharacterTextSplitter` do LangChain (corta primeiro em `\n\n`, depois `\n`, depois fim de frase…). Texto que já cabe no chunk é devolvido intacto.

### Embedding e índice

- **Modelo de embedding:** `intfloat/multilingual-e5-large` (`EMB=4`), executado em GPU na construção do índice (em CPU leva horas).
- **Índice:** `FAISS.from_documents`, salvo em `bd/faiss_eli5_corpus_multilingual-e5-large_chunk500o80/`.
- **`manifesto.json`:** registra o modelo de embedding usado. O `ExecutorRAG` confere esse campo ao carregar o índice e **aborta** se o `--emb` do HPO for diferente — embeddings de modelos distintos não são comparáveis.

O índice é construído **uma vez** e reutilizado em todos os trials: se o corpus mudasse, a variação da recuperação se confundiria com o efeito dos hiperparâmetros.

### Diagnóstico da faixa útil do limiar

`diag_recuperacao.py` roda só embedding + FAISS (sem LLM) e responde: o ouro está no índice? Aparece no top-k com a pergunta crua? Qual a faixa de relevância do ouro contra a do ruído?

Neste índice, as relevâncias do e5 ficaram entre **~0,67 e ~0,84** (ouro 0,68–0,84; ruído 0,68–0,82). Por isso o shell restringe `threshold_similarity` a **[0,65; 0,85]**: abaixo disso nada é cortado e acima tudo é, e o GP gastaria trials onde nada muda.

---

## 6. Etapa 4 — O sistema RAG avaliado (grafo LangGraph)

**Arquivos:** `hpo_rag_full.py` (`ExecutorRAG`), `GraphState_full.py`, `grading_paralelo.py`, `prompts_eli5.py`

### 6.1 Estado do grafo

`GraphState` (Pydantic) é o objeto que circula entre os nós:

| Campo | Conteúdo |
|---|---|
| `question`, `model_id` | Pergunta e modelo gerador |
| `answer` | Resposta gerada |
| `search_method` | Último método de recuperação (`similarity_threshold`, `Similarity`, `mmr`, `Falha`) |
| `documents` | Documentos atuais (após o grading, só os aprovados) |
| `sub_queries_str`, `sub_queries_embedded` | Consultas expandidas e seus vetores |
| `docs_avaliados` | Pares (documento, nota) já julgados nesta questão |
| `chat_history`, `sources`, `gen_lock` | Histórico, fontes citadas e trava de geração |

### 6.2 Topologia

`ExecutorRAG.construir_grafo(params)` reconstrói o grafo a cada trial, injetando os hiperparâmetros com `functools.partial`:

```mermaid
flowchart TD
    S([START]) --> GM[get_model]
    GM --> RA[reset_answer_field]
    RA --> SQ[gen_subqueries<br/>pergunta + 3 expansões]
    SQ --> TH[retrieve_docs_threshold<br/>threshold_similarity, k_docs, fetch_k]
    TH --> GR[grading<br/>grading_aprovacao]
    GR --> CH{choice_gen}
    CH -->|há documentos| GEN[gen_resp_without_hist<br/>temperature, top_p, top_k, repeat_penalty]
    CH -->|vazio após threshold| SIM[retrieve_docs_sim<br/>k_docs, fetch_k]
    CH -->|vazio após similarity| MMR[retrieve_docs_mmr<br/>lambda_mult, k_docs, fetch_k]
    CH -->|vazio após MMR| FAULT[gen_response_fault]
    SIM --> GR
    MMR --> GR
    GEN --> RV{review<br/>RAGAS}
    RV -->|aprovada| E([END])
    RV -->|reprovada| SIM
    RV -->|reprovada| MMR
    RV -->|reprovada após MMR| FAULT
    FAULT --> E
```

A ideia é uma **escada de recuperação**: começa pela busca com limiar; se nada sobreviver ao grading, tenta similaridade pura; depois MMR; por fim, gera uma resposta "de falha" sem documentos.

**Caminho final de cada questão.** O campo `search_method` do estado final, registrado por questão no JSONL como `via=...` no log, diz por onde a resposta saiu. Ele é essencial para ler os resultados:

| `search_method` final | `veio_de_falha` | Significado |
|---|---|---|
| `similarity_threshold` | não | Documentos aprovados já na busca com limiar; review aprovou |
| `Similarity` | não | Limiar não deixou nada (ou review reprovou), similaridade pura resolveu |
| `mmr` | não | Chegou ao MMR, com documentos, e terminou ali |
| `mmr` | **sim** | Nenhum documento sobreviveu ao grading em nenhum caminho; resposta gerada **sem contexto** por `gen_response_fault` |
| `Falha` | não | Havia resposta com documentos, mas o review reprovou até o MMR; `gen_response_fault` **mantém** a última resposta e marca `Falha` |

### 6.3 Expansão de consulta (`_sub_queries_node`, modo `tres`)

A pergunta original é complementada por três consultas geradas pelo LLM, uma por eixo:

- **assunto principal** (`PROMPT_EXP_ASSUNTO`);
- **termos alternativos/sinônimos** (`PROMPT_EXP_SINONIMOS`);
- **tópicos que a resposta deve abordar** (`PROMPT_EXP_TOPICOS`).

As 4 consultas são normalizadas (uma linha, até 300 caracteres) e embutidas com o mesmo e5-large. O embedder é **cacheado por processo** (`_embedder`); o nó original recarregava os pesos a cada questão.

Outros modos (`--sub-queries`): `pergunta` (só a pergunta crua), `projeto` (as 5 meta-descrições do projeto), `entidades` (para multi-hop), `projeto_original` (função original sem alterações).

### 6.4 Recuperação com limiar (`_retrieve_threshold_corrigido`)

Esta é uma **versão corrigida** do nó original. No original o limiar era passado como `kwargs={"score_threshold": ...}`, o FAISS ignorava o argumento e **o limiar nunca filtrava nada**. Aqui:

1. O orçamento `k_docs` é dividido entre os vetores de consulta (`k_docs // n_consultas` por vetor).
2. Para cada vetor, `similarity_search_with_score_by_vector(k, fetch_k)` traz os candidatos com a distância.
3. A distância é convertida em relevância [0, 1] pela função de relevância do próprio vectorstore.
4. Só passam os documentos com relevância ≥ `threshold_similarity`; duplicatas são removidas pelo conteúdo.
5. O log mostra a faixa de relevância vista e avisa quando o limiar cortou tudo.

`--sem-correcao-threshold` volta ao comportamento original, para comparação.

### 6.5 Recuperação de fallback

- **Similaridade** (`retrieve_docs_similarity_node`): top-k puro, sem limiar.
- **MMR** (`retrieve_docs_mmr_node`): *Maximal Marginal Relevance*. Busca `fetch_k` candidatos e escolhe, entre eles, os que equilibram relevância e diversidade. `lambda_mult` controla esse equilíbrio: 1,0 = só relevância; 0,0 = só diversidade.

### 6.6 Grading paralelo (`GradingParalelo`)

O grader é um LLM (`gemma4:26b`, temperatura 0) que dá a cada documento uma **nota de 0 a 1** sobre o quanto ele ajuda a responder. O prompt usa **penalidades progressivas**: começa em 1,0 e desconta 0,1 / 0,1 / 0,5 conforme faltam conteúdo-chave, detalhes ou profundidade; documento de outro assunto recebe 0,0 direto.

Documentos com nota ≥ `grading_aprovacao` seguem para o gerador. Esse corte é **hiperparâmetro otimizado**.

A reescrita resolve cinco problemas do nó original:

| Problema no original | Solução |
|---|---|
| Descarregava o modelo de 26B da VRAM a cada voto (~108 recargas por questão) | Nenhum descarregamento; `keep_alive=-1` |
| Um documento por vez | `ThreadPoolExecutor` com `workers` documentos em paralelo |
| Cache só reaproveitava notas ≥ 0,8 | Qualquer nota é reaproveitada, e o cache persiste em disco |
| Falha de parse virava nota 1,0 (aprovava o documento) | Configurável; padrão 0,0, e falhas **não** vão para o cache |
| `num_ctx` exagerado | Padrão = mesmo `num_ctx` do gerador (evita recarregar o modelo) |

**Cache de notas (`CacheNotas`).** A chave é `sha1(config do grader + sha1(prompt) + pergunta + documento)`. Como a nota não depende dos hiperparâmetros de recuperação nem de geração, ela é **reaproveitada entre trials**. E, como o cache guarda **notas** e não decisões, mudar o corte `grading_aprovacao` não invalida nada. A escrita em disco é atômica (`.tmp` + `os.replace`).

**Extração da nota (`extrair_nota`).** Como o modelo às vezes ecoa a escala do prompt antes de responder, a ordem de busca importa: (1) número após `Score:`/`Nota:`; (2) resultado de um cálculo no fim (`… = 0.8`); (3) único número; (4) primeiro número. Valores > 1 são tratados como escala 0–10.

### 6.7 Geração

`instalar_llm(params)` cria um `OllamaLLM` com os hiperparâmetros do trial e o **injeta no cache de modelos** de `GraphState_full` (`gs._model_cache`). Assim todos os nós que chamam `get_model_from_cache` passam a usar os parâmetros do trial, sem editar o arquivo do projeto.

Detalhes relevantes:

- `reasoning=False` (`--reasoning off`): modelos com bloco de *thinking* gastavam o orçamento de `num_predict` antes de escrever a resposta, e o texto voltava vazio.
- O prompt do gerador (`prompts_eli5.py`) pede um parágrafo em prosa de ~100–200 palavras, sem markdown nem listas. ROUGE-L e F1 caem tanto com respostas curtas (baixa cobertura) quanto longas (baixa precisão).
- `verificar_llm` faz uma **chamada de fumaça** antes de gastar avaliações. Ela carrega o modelo na VRAM com o mesmo `num_ctx` (o carregamento de um 26B leva minutos) e diagnostica respostas vazias ou parâmetros recusados.

### 6.8 Review com RAGAS (`--review`, ligado no ELI5)

O nó `review_answer_node` usa o RAGAS com `qwen3.5:9b` como juiz:

- **ContextUtilization**: o contexto foi bem aproveitado? Se ficar abaixo de 0,9, o score de relevância é zerado.
- **ResponseRelevancy** (`strictness=3`): gera perguntas a partir da resposta e compara com a pergunta original.

Se a nota final ficar abaixo de 0,9, o grafo tenta outra recuperação (Similarity → MMR → falha).

> No HotpotQA o review fica **desligado**: com respostas de uma palavra, o ResponseRelevancy fica perto de zero e reprova respostas corretas. No ELI5, com respostas longas, ele volta a fazer sentido e é parte da arquitetura real, por isso é ligado. Custo: com o servidor atendendo uma requisição por vez (`-np 1`), o Ollama troca entre o 26B e o 9B a cada questão.

---

## 7. Etapa 5 — Espaço de busca

**Arquivo:** `espaco_busca.py`

### Valores de produção (warm-start)

```python
PARAMETROS_BASE = {
    "temperature": 0.2, "top_p": 0.9, "top_k": 40, "repeat_penalty": 1.22,
    "num_predict": 3096, "num_ctx": 8192,            # fixos, fora da busca
    "k_docs": 30, "fetch_k": 50,
    "threshold_similarity": 0.9, "lambda_mult": 0.5,
    "grading_aprovacao": 0.6,
}
```

### Estágios, parâmetros e limites

| Estágio | Parâmetro | O que controla | Limites | Trials |
|---|---|---|---|---|
| **1. limiares** | `threshold_similarity` | Relevância mínima para um documento ser recuperado | [0,30; 0,95] → **[0,65; 0,85]** no shell | 25 |
| | `lambda_mult` | Relevância × diversidade no MMR | [0,1; 0,9] | |
| | `grading_aprovacao` | Nota mínima do grader para chegar ao gerador | [0,25; 0,95] | |
| **2. topk** | `k_docs` | Quantos documentos recuperar no total | [10; 50] (inteiro) | 20 |
| | `fetch_k` | Candidatos considerados antes de filtrar/MMR | [20; 120] (inteiro) | |
| **3. llm** | `temperature` | Aleatoriedade da amostragem | [0,0; 1,2] | 25 |
| | `top_p` | *Nucleus sampling*: massa de probabilidade considerada | [0,5; 1,0] | |
| | `top_k` | Nº máximo de tokens candidatos por passo | [10; 100] (inteiro) | |
| | `repeat_penalty` | Penalidade para tokens repetidos | [1,0; 1,5] | |

**Ordem dos estágios.** Os limiares decidem *o que* passa; com o limiar errado, nenhum `k_docs` traz o documento certo. Depois vem *quantos* documentos entram. Só com a evidência estável faz sentido ajustar a decodificação.

**Arredondamento (`DECIMAIS`).** Parâmetros contínuos são arredondados a 2 casas. Isso faz trials quase idênticos caírem na mesma chave de cache.

`presence_penalty` e `frequency_penalty` ficaram de fora de propósito: o `OllamaLLM` não os repassa à API do Ollama.

---

## 8. Etapa 6 — Função objetivo

**Arquivo:** `hpo_rag_full.py` — `criar_funcao_objetivo`

É a função que o otimizador chama: recebe um dicionário de hiperparâmetros e devolve `(score, resumo)`.

```text
objetivo(params):
    instalar_llm(params)              # OllamaLLM com os parâmetros do trial
    app = construir_grafo(params)     # grafo com k_docs/threshold/lambda/corte do grader
    para cada questão da amostra:
        repetir até 1 + retentativas vezes:
            saída = responder(app, pergunta)
            score, detalhe = avaliar(resposta, referências, títulos recuperados)
        registrar recall do ouro, ROUGE-L, F1, R-precision, KILT-RL, nº de palavras
    média, desvio, erro padrão = estatísticas dos scores
    anexar uma linha ao JSONL de avaliações
    devolver média, resumo
```

Elementos importantes:

- **Erro padrão da média** (`desvio / √n`): é a régua usada pelo otimizador para decidir se uma diferença entre trials é real ou ruído. Também alimenta o GP como estimativa do ruído de cada observação.
- **Recall do ouro**: fração das páginas de provenance que aparecem entre os títulos recuperados. Separa os diagnósticos: recall baixo com score baixo indica problema de **recuperação**; recall alto com score baixo indica problema de **geração**. A função imprime esse diagnóstico automaticamente.
- **Detecção de fallback** (`veio_de_falha`): resposta não vazia sem documentos é a assinatura de `gen_response_fault`.
- **Retentativas por questão**: timeouts do Ollama costumam ser transitórios. Esgotadas as tentativas, a questão entra com score 0.
- **Aborto em falha total**: se *todas* as questões de um trial falharem, o problema é de configuração (Ollama fora do ar, parâmetro recusado). O script aborta em vez de alimentar o otimizador com zeros sem significado.
- **`contexto`**: dicionário mutável em que o otimizador escreve o estágio e o nº do trial correntes. Esses campos vão para o JSONL e permitem ao `plot_hpo.py` reconstruir a busca.

---

## 9. Etapa 7 — Métricas (protocolo KILT)

**Arquivo:** `metricas_eli5.py` — `avaliar_eli5`

As métricas seguem `kilt/eval_downstream.py`. Para comparar com números publicados, use o pacote `rouge`, o mesmo do KILT; há um fallback próprio, com aviso.

| Métrica | Definição | Guia a busca? |
|---|---|---|
| **ROUGE-L** (`rougel`) | F-measure da maior subsequência comum (LCS) entre resposta e referência, **sem normalização**, **máximo** sobre as referências | Sim (rodada 1) |
| **F1** (`f1`) | F1 de tokens com normalização SQuAD (minúsculas, sem pontuação, sem artigos *a/an/the*), máximo sobre as referências | Sim (rodada 2) |
| **R-precision** | Das *R* primeiras páginas recuperadas (R = nº de páginas de provenance), fração que está no conjunto-ouro; máximo entre os conjuntos | Não (registro) |
| **KILT-RL / KILT-F1** | ROUGE-L / F1 **só se** R-precision = 1, senão 0 | Não (registro) |
| ROUGE-1/L com stemming | Pré-processamento do artigo original do ELI5 (Porter stemmer) | Não (registro) |

Antes de pontuar, `limpar_resposta` remove prefixos como `Answer:` e cercas de markdown.

**Por que o máximo sobre as referências?** O ELI5 tem várias respostas humanas por pergunta, todas válidas. A resposta gerada é comparada com a referência mais parecida.

**Limitação conhecida:** ROUGE-L e F1 premiam sobreposição lexical, não correção factual. Os valores absolutos ficam baixos (~0,2–0,26) mesmo para boas respostas, porque as referências do Reddit têm estilo e vocabulário muito variados.

---

## 10. Etapa 8 — Otimização bayesiana (GP + EI)

**Arquivo:** `bayes_opt.py`

Implementação própria em numpy, para não adicionar dependências ao servidor. Funciona assim:

### 10.1 Espaço normalizado (`Espaco`)

Cada parâmetro é mapeado para [0, 1] (`para_cubo`), e o GP trabalha num hipercubo [0, 1]^d. Na volta (`para_params`), inteiros são arredondados e contínuos recebem as casas decimais de `DECIMAIS`. A amostragem inicial usa **Latin Hypercube**: divide cada eixo em *n* faixas e sorteia uma vez em cada uma, cobrindo o espaço melhor que um sorteio uniforme.

### 10.2 Modelo substituto: processo gaussiano (`GP`)

Um GP é um modelo que, a partir dos pontos já avaliados, prevê para qualquer ponto novo uma **média** (score esperado) e uma **incerteza** (desvio). Escolhas desta implementação:

- **Kernel RBF isotrópico:** `k(a, b) = exp(−‖a − b‖² / (2ℓ²))`. Pontos próximos têm scores parecidos; o comprimento de escala ℓ diz quão "perto" é perto.
- **ℓ escolhido por verossimilhança marginal** numa grade curta `{0,1; 0,2; 0,3; 0,5; 0,8; 1,2}`. Com poucas dezenas de pontos, otimizar mais que isso seria ajustar ruído.
- **Ruído heterogêneo:** a diagonal da matriz de covariância recebe o **erro padrão de cada avaliação** (ao quadrado, normalizado). Avaliações mais ruidosas pesam menos.
- **Resolução via Cholesky**, com *jitter* de 1e-8 para estabilidade numérica.
- Scores são padronizados (média 0, desvio 1) antes do ajuste.

### 10.3 Critério de aquisição: Expected Improvement

```text
z  = (μ − melhor − ξ) / σ
EI = (μ − melhor − ξ) · Φ(z) + σ · φ(z)          com ξ = 0,01
```

O EI é alto onde a média prevista é boa (**refinar**) ou onde a incerteza é grande (**explorar**). `ξ` empurra levemente para exploração.

### 10.4 Sugestão do próximo ponto (`sugerir`)

1. Com menos de 3 observações (ou todas iguais), sorteia um ponto aleatório.
2. Ajusta o GP às observações.
3. Gera **4.000 candidatos aleatórios** e mais **1.000 perturbações gaussianas** (σ = 0,08) em torno do melhor ponto. Isso permite refinar localmente sem depender de sorte.
4. Calcula o EI de todos e devolve o de maior EI.

### 10.5 Quem escolhe cada ponto, trial a trial

Dentro de um estágio, a sequência de pontos avaliados é sempre esta:

| Momento | Observações no GP | Quem escolhe o ponto |
|---|---|---|
| Antes do trial 1 | as do checkpoint compatíveis com este estágio (ver abaixo) | — |
| Warm-start | +1 | Valores de produção, ou os congelados pelo estágio anterior |
| Trials 1 e 2 (se o GP tiver < 3 observações) | 1–2 | **Aleatório** uniforme no cubo |
| Trial 3 em diante | ≥ 3 | **GP + EI** sobre 5.000 candidatos |

**Observações reaproveitadas do checkpoint.** Ao abrir um estágio, o otimizador percorre o histórico e injeta no GP toda avaliação em que os parâmetros **dos outros estágios** são iguais aos congelados. Na prática, a avaliação que fechou o estágio anterior já tem os valores de produção deste estágio, então ela entra como cópia do warm-start (o warm-start em si vem do cache). Por isso `gp.n_observacoes` é 22 no `topk` (20 trials + warm-start + 1 do histórico) e 27 no `llm`.

**Ponto escolhido ≠ ponto avaliado.** O candidato de maior EI é um ponto contínuo no cubo. `para_params` o converte para a escala real e arredonda (inteiros para `k_docs`, `fetch_k` e `top_k`; 2 casas nos demais). Se o arredondamento cair num ponto já avaliado, a avaliação vem do **cache** e o trial não traz informação nova. O ponto ainda é registrado de novo no GP, com o mesmo score. Isso aconteceu sobretudo no estágio `topk`, que tem só duas dimensões inteiras: na métrica F1, só 13 dos 20 trials foram avaliações novas.

**Sementes.** Cada estágio usa `seed + nº de estágios já concluídos` (42, 43, 44), o que torna a sequência de sugestões reprodutível para um mesmo histórico.

**Transição entre estágios ("próximo grupo").** O grupo seguinte só começa depois que o estágio atual passa pela margem e pela confirmação e tem seus valores congelados. O espaço do novo estágio é outro hipercubo, com outras dimensões, e um GP novo. As observações dos estágios anteriores não entram nele, porque mediam outros parâmetros, exceto o ponto congelado descrito acima.

### 10.6 Parâmetros do próprio procedimento de busca

| Parâmetro | Valor | Onde |
|---|---|---|
| Observações mínimas para usar o GP | 3 | `OtimizadorBayesianoGP.sugerir` |
| Candidatos aleatórios / locais | 4.000 / 1.000 | `n_candidatos`, `n_candidatos // 4` |
| Desvio das perturbações locais | 0,08 (no cubo [0, 1]) | `sugerir` |
| `ξ` do Expected Improvement | 0,01 | `xi` |
| Grade do comprimento de escala | 0,1; 0,2; 0,3; 0,5; 0,8; 1,2 | `GP.ajustar` |
| Ruído mínimo na diagonal | 1e-4 (escala padronizada) | `GP.ruido_min` |
| Semente base | 42 | `--seed` |
| Margem para trocar de líder | 1,0 × erro padrão | `--margem` |
| Trials por estágio | 25 / 20 / 25 | `--trials` |

---

## 11. Etapa 9 — Otimizador em estágios, margem e confirmação

**Arquivo:** `hpo_rag_full.py` — `OtimizadorEmEstagios`

Para cada estágio (limiares → topk → llm):

```mermaid
sequenceDiagram
    participant O as OtimizadorEmEstagios
    participant B as OtimizadorBayesianoGP
    participant F as Função objetivo (30 questões)
    participant C as Confirmação (30 disjuntas)

    O->>B: registra observações compatíveis do checkpoint
    O->>F: avalia warm-start (valores de produção)
    F-->>O: score, erro padrão
    O->>B: registrar(produção)
    loop n_trials
        O->>B: sugerir()
        B-->>O: candidato
        O->>F: avaliar(congelados + candidato)
        F-->>O: score, erro padrão
        O->>B: registrar(candidato)
        O->>O: troca o líder só se score > líder + margem·EP
    end
    alt líder ≠ produção
        O->>C: avalia candidato e produção
        C-->>O: mantém o candidato só se vencer
    end
    O->>O: congela os parâmetros do estágio e salva o checkpoint
```

### Margem (`--margem 1.0`)

Um candidato só vira líder se superar o líder atual por mais que `margem × max(EP_candidato, EP_líder)`. Sem isso, escolher o maior entre dezenas de médias ruidosas tende a escolher o trial que teve mais *sorte*, e o "ótimo" fica inflado (**maldição do vencedor**). Com margem 0 volta-se ao "maior score vence".

### Confirmação (`--confirmar 30`)

Se o líder final for diferente da produção, os dois são reavaliados em **30 questões disjuntas** da busca. O candidato só é aceito se vencer ali também. As decisões possíveis registradas são:

| Decisão | Significado |
|---|---|
| `producao_mantida` | Nenhum candidato superou a produção pela margem |
| `confirmado` | Candidato venceu na busca **e** na confirmação |
| `revertido` | Venceu na busca, mas perdeu na confirmação; volta para a produção |
| `aceito_sem_confirmacao` | Venceu na busca e a confirmação estava desligada |

### Congelamento entre estágios

Ao fechar um estágio, seus valores são congelados em `frozen_params` e usados por todos os estágios seguintes.

### Memoização e checkpoint

- `_chave(params)` gera um JSON ordenado e arredondado; avaliações repetidas vêm do cache (`(cache) score=…`).
- `checkpoint_hpo.json` guarda parâmetros congelados, estágios concluídos, cache, decisões e histórico completo, gravado de forma atômica a cada avaliação.
- Com `--retomar` (`RETOMAR=1` no shell), estágios concluídos são pulados, e as observações compatíveis de um estágio interrompido são reinjetadas no GP.

### Otimizador alternativo (`--otimizador genetico`)

`OtimizadorSequencialWarmStart` é a versão anterior: um algoritmo genético que otimiza **um parâmetro por vez** com população, torneio binário e mutação uniforme. Mantém warm-start, margem e confirmação, mas gasta ~33 avaliações por parâmetro e não captura interações. Ficou como opção para comparação.

---

## 12. Etapa 10 — Validação final e artefatos de saída

Depois de todos os estágios, com `--validar 100`, o script avalia **produção × otimizado** em 100 questões que **nunca** fizeram parte do pool. Reportar o ganho na mesma amostra do ajuste superestimaria o efeito.

### Artefatos por métrica (`logs_hpo_eli5/<DATA>/<metrica>/`)

| Arquivo | Conteúdo |
|---|---|
| `avaliacoes_<carimbo>.jsonl` | Uma linha por avaliação: `params`, `rotulo` (`hpo`/`confirmacao`/`validacao`), estágio, trial, médias de todas as métricas, erro padrão, duração e o detalhe **por questão** |
| `checkpoint_hpo.json` | Estado do otimizador para retomada |
| `cache_grading.json` | Notas do grader reaproveitáveis |
| `melhores_parametros_<carimbo>.json` | Parâmetros finais, decisões por estágio (com resumo do GP), configuração completa, ids das questões e resultado da validação |
| `hpo_full.txt` | Log completo da execução |

---

## 13. Etapa 11 — Gráficos e aplicação dos parâmetros

- **`plot_hpo.py`** lê os JSONL e gera, em `figuras_eli5/<DATA>/<metrica>/`:
  - `resumo_hpo.svg`: convergência do score, varredura de cada parâmetro (com o rótulo do estágio) e validação;
  - `validacao_barras.svg`: barras base × otimizado no holdout.
- **`aplicar_params.py`** reescreve os vencedores no código do projeto (`GraphState_full.py` e `model_for_tests_full.py`). Por padrão só **mostra** o diff; `--aplicar` grava, com backup `.bak`. Ele só altera linhas dentro das funções esperadas, ignora linhas comentadas e recusa a edição se o número de ocorrências não bater com o previsto.

---

## 14. Controle de custo e robustez

Cada questão roda o grafo inteiro (expansão, grading de dezenas de documentos, geração longa e review), então o custo domina o desenho.

| Mecanismo | Onde | Efeito |
|---|---|---|
| `--dry-run` | etapa 4 do shell | Imprime o plano: `(trials + 1 warm-start) × questões` por estágio, mais confirmação e validação, convertido em horas por `MIN_QUESTAO` |
| Subamostra fixa de 30 questões | `subamostra_estratificada` | Custo por trial limitado e comparável |
| Cache de avaliações + arredondamento | `_chave`, `DECIMAIS` | Não repete trials equivalentes |
| Cache de notas do grader | `CacheNotas` | Reaproveita notas entre trials e entre estágios |
| Embedder e vectorstore cacheados | `_embedder`, `_CACHE_VECTORSTORE` | Sem recarregar pesos a cada questão |
| `keep_alive=-1` e `num_ctx` igual no grader | `ExecutorRAG`, `ConfigGrading` | Evita recargas do modelo de 26B |
| Chamada de fumaça | `verificar_llm` | Falha cedo e com diagnóstico, antes de gastar trials |
| Timeouts e retentativas | `--timeout-geracao`, `--grading-timeout`, `--retentativas-questao` | Tolerância a lentidão transitória |
| Checkpoint atômico + `--retomar` | `_salvar`, `retomar` | Sobrevive a quedas em execuções de dias |
| Limites estreitos (`--limites`) | `aplicar_limites` | Concentra os trials na região onde o parâmetro tem efeito |

---

## 15. Resultados da rodada 20261022

Todos os números desta seção foram recalculados a partir de `checkpoint_hpo.json` e dos `avaliacoes_*.jsonl` de `logs_hpo_eli5/20261022/`. Score = métrica que guia a busca (ROUGE-L ou F1), média nas 30 questões; "±" = erro padrão (EP).

### 15.1 Configuração e custo

| Item | `rougel` | `f1` |
|---|---|---|
| Pool / busca / confirmação / holdout | 600 / 30 / 30 / 100 | 600 / 30 / 30 / 100 |
| Trials planejados (limiares + topk + llm, + warm-starts) | 25 + 20 + 25 (+3) | 25 + 20 + 25 (+3) |
| Avaliações novas de busca (sem cache) | 68 | 61 |
| Tempo de avaliação somado (`duracao_s`) | 37,8 h | 20,5 h |
| Minutos por questão (mediana por estágio) | 0,63 – 1,13 | 0,52 – 0,83 |
| Período no calendário | 22/10 a 06/11/2026, com interrupções e retomadas | 23/10 a 06/11/2026 |

A estimativa do `--dry-run` usou 1,5 min por questão; o valor medido ficou entre 0,5 e 1,1. O `duracao_horas` ≈ 0 no `melhores_parametros_*.json` não é a duração real: ele mede só a última retomada, em que todas as avaliações vieram do cache.

### 15.2 Decisões por estágio

**Parâmetros: warm-start × otimizado.** O warm-start são os valores de produção (`PARAMETROS_BASE`); "otimizado" é o `melhores_parametros` final de cada rodada. Em negrito, o que mudou.

| Estágio | Parâmetro | Warm-start (produção) | Otimizado `rougel` | Otimizado `f1` |
|---|---|---|---|---|
| limiares | `threshold_similarity` | 0,90 | **0,65** (−0,25) | 0,90 |
| limiares | `lambda_mult` | 0,50 | **0,90** (+0,40) | 0,50 |
| limiares | `grading_aprovacao` | 0,60 | **0,26** (−0,34) | 0,60 |
| topk | `k_docs` | 30 | 30 | 30 |
| topk | `fetch_k` | 50 | 50 | 50 |
| llm | `temperature` | 0,20 | 0,20 | 0,20 |
| llm | `top_p` | 0,90 | 0,90 | 0,90 |
| llm | `top_k` | 40 | 40 | 40 |
| llm | `repeat_penalty` | 1,22 | 1,22 | 1,22 |
| fixo | `num_predict` | 3096 | 3096 | 3096 |
| fixo | `num_ctx` | 8192 | 8192 | 8192 |
| **score** | ROUGE-L — busca (30 questões) | 0,2069 | 0,2138 (**Δ +0,0069**) | — |
| **score** | F1 — busca (30 questões) | 0,2489 | — | 0,2489 (Δ 0) |
| **score** | ROUGE-L — confirmação (30 disjuntas) | 0,1968 | 0,2027 (**Δ +0,0058**; IC 95% −0,0035 a +0,0151) | não executada |
| **score** | F1 — confirmação (30 disjuntas) | 0,2383 | 0,2537 (**Δ +0,0154**; IC 95% +0,0015 a +0,0294) | não executada |
| **score** | ROUGE-L — holdout (100) | 0,2075 · 0,2100 | 0,2068 (**Δ −0,0007**; IC 95% −0,0066 a +0,0053) | 0,2126 (Δ +0,0026; IC 95% −0,0026 a +0,0077) |
| **score** | F1 — holdout (100) | 0,2552 · 0,2593 | 0,2612 (**Δ +0,0061**; IC 95% −0,0016 a +0,0137) | 0,2623 (Δ +0,0030; IC 95% −0,0032 a +0,0092) |

Como ler as linhas de score:

- **Referência do Δ.** Cada Δ compara com o warm-start da **mesma rodada**. No holdout, o warm-start foi reexecutado em cada rodada e aparece como "rodada `rougel` · rodada `f1`". A diferença entre as duas execuções (0,2075 × 0,2100 em ROUGE-L) é ruído do LLM, porque os parâmetros são os mesmos.
- **Δ e IC.** São pareados: diferença média por questão, nas mesmas questões, com IC 95% normal.
- **Busca.** Não há IC, porque o vencedor da busca é escolhido como máximo entre vários trials e o seu Δ é enviesado para cima (seção 15.3).
- **Coluna `f1`.** Os parâmetros finais são idênticos ao warm-start, então os Δ dessa coluna medem só o ruído de execução.
- **Único intervalo que não cruza zero.** É o F1 da configuração `rougel` na confirmação (+0,0154). No holdout, maior e disjunto, o mesmo efeito cai para +0,0061, com IC cruzando zero.

Na rodada `f1` nenhum valor mudou: em todos os estágios o melhor trial ficou abaixo da margem (tabela abaixo). Na `rougel`, só o estágio de limiares mudou, e o efeito prático foi **ligar** o nó de limiar, que com 0,90 não aprovava nenhum documento (seção 16, item 1).

**Decisão de cada estágio:**

| Métrica | Estágio | Avaliações novas | Produção | Melhor trial | Ganho | Margem exigida | Decisão |
|---|---|---|---|---|---|---|---|
| rougel | limiares | 24 | 0,2069 ± 0,0063 | `th=0.65, λ=0.90, corte=0.26` → 0,2138 ± 0,0053 | +0,0069 | 0,0063 | **confirmado** (0,2027 × 0,1968) |
| rougel | topk | 19 | 0,2138 ± 0,0053 | `k_docs=12, fetch_k=50` → 0,2177 ± 0,0069 | +0,0039 | 0,0069 | produção mantida |
| rougel | llm | 25 | 0,2138 ± 0,0053 | `T=0.11, top_p=0.87, top_k=35, rp=1.16` → 0,2130 | −0,0008 | — | produção mantida |
| f1 | limiares | 24 | 0,2489 ± 0,0096 | `th=0.68, λ=0.89, corte=0.27` → 0,2583 ± 0,0077 | +0,0094 | 0,0096 | produção mantida (por 0,0002) |
| f1 | topk | 13 | 0,2489 ± 0,0096 | `k_docs=50, fetch_k=120` → 0,2549 ± 0,0089 | +0,0060 | 0,0096 | produção mantida |
| f1 | llm | 24 | 0,2489 ± 0,0096 | `T=0.01, top_p=0.56, top_k=15, rp=1.02` → 0,2565 ± 0,0081 | +0,0076 | 0,0096 | produção mantida |

"Produção" nos estágios 2 e 3 é o ponto congelado pelo estágio anterior. A margem exigida é `1,0 × max(EP do candidato, EP do líder)`.

### 15.3 Distribuição dos scores

| Métrica | Estágio | Mín. | Mediana | Máx. | Trials acima da produção |
|---|---|---|---|---|---|
| rougel | limiares | 0,2005 | 0,2075 | 0,2138 | 13 de 24 |
| rougel | topk | 0,2003 | 0,2078 | 0,2177 | 1 de 19 |
| rougel | llm | 0,1994 | 0,2067 | 0,2130 | 0 de 25 |
| f1 | limiares | 0,2352 | 0,2504 | 0,2583 | 13 de 24 |
| f1 | topk | 0,2384 | 0,2460 | 0,2549 | 6 de 13 |
| f1 | llm | 0,2438 | 0,2499 | 0,2565 | 15 de 24 |

A amplitude de cada estágio fica entre 0,013 e 0,023, ou seja, 2 a 3 erros padrão. É o que se espera do **puro ruído** de 20–25 medições com EP de 0,007–0,009: o máximo de 25 sorteios fica, em média, cerca de 2 desvios acima da média. Por isso o "melhor trial" de cada estágio ganha da produção por ~1 EP, e a margem descarta quase todos. É a maldição do vencedor que a margem foi desenhada para conter.

### 15.4 Relação entre parâmetros e score (Spearman)

Correlação de postos entre cada parâmetro e o score, dentro de cada estágio. Valores críticos aproximados (p < 0,05, bicaudal): |ρ| ≈ 0,41 com n = 24, 0,46 com n = 19 e 0,56 com n = 13.

| Métrica | Estágio | Parâmetro | ρ | n |
|---|---|---|---|---|
| rougel | limiares | `threshold_similarity` / `lambda_mult` / `grading_aprovacao` | −0,23 / +0,26 / −0,18 | 24 |
| rougel | topk | `k_docs` / `fetch_k` | **−0,52** / −0,06 | 19 |
| rougel | llm | `temperature` / `top_p` / `top_k` / `repeat_penalty` | −0,22 / −0,24 / −0,10 / +0,20 | 25 |
| f1 | limiares | `threshold_similarity` / `lambda_mult` / `grading_aprovacao` | +0,01 / +0,13 / **−0,50** | 24 |
| f1 | topk | `k_docs` / `fetch_k` | **+0,58** / +0,29 | 13 |
| f1 | llm | `temperature` / `top_p` / `top_k` / `repeat_penalty` | −0,14 / −0,09 / −0,09 / −0,32 | 24 |

Leitura com cautela: são 18 testes, então um ou dois "significativos" são esperados por acaso. Dois padrões merecem registro:

- **`k_docs` com sinais opostos.** No `rougel`, o estágio topk rodou com o limiar já em 0,65 (documentos passam pelo limiar). No `f1`, rodou com o limiar 0,9, que corta tudo, e então `k_docs` age sobre os caminhos de fallback (similaridade/MMR). O mesmo parâmetro atua em nós diferentes nos dois casos; não é contradição da métrica.
- **Corte do grader mais baixo tende a ajudar** (ρ = −0,50 em F1, −0,18 em ROUGE-L). Isso é coerente com os vencedores dos dois estágios de limiares (corte 0,26–0,27): deixar mais documentos chegarem ao gerador reduz as respostas geradas sem contexto.

### 15.5 Por onde as respostas saíram

Fração de questões por caminho final (ver tabela da seção 6.2), somando todas as avaliações de busca de cada estágio:

| Métrica | Estágio | Limiar ativo? | Sem nenhum documento (`mmr` + fallback) | `Falha` (review reprovou até o MMR) | Docs médios no gerador | Recall do ouro |
|---|---|---|---|---|---|---|
| rougel | limiares | varia | 40% | 28% | 2,9 | 0,27 |
| rougel | topk | sim (0,65) | 9% | 43% | 4,9 | 0,40 |
| rougel | llm | sim (0,65) | 4% | 43% | 5,9 | 0,45 |
| f1 | limiares | varia | 30% | 32% | 3,5 | 0,32 |
| f1 | topk | não (0,9) | 45% | 25% | 1,8 | 0,28 |
| f1 | llm | não (0,9) | 43% | 22% | 1,9 | 0,27 |

Score médio por caminho final, em todas as avaliações de busca:

| Caminho final | ROUGE-L (n) | F1 (n) |
|---|---|---|
| `similarity_threshold` | **0,2127** (568) | **0,2636** (108) |
| `Similarity` | 0,2053 (205) | 0,2572 (398) |
| `Falha` | 0,2053 (768) | 0,2530 (482) |
| `mmr` com documentos | 0,2043 (129) | 0,2476 (135) |
| `mmr` **sem documentos** | 0,2044 (370) | 0,2406 (707) |

Uma resposta gerada **sem nenhum documento** perde só ~0,008 de ROUGE-L e ~0,023 de F1 em relação à melhor rota. E mesmo essa diferença não é causal: as questões que caem no fallback são justamente aquelas em que a recuperação falhou, possivelmente as mais difíceis (viés de seleção).

### 15.6 Validação no holdout (100 questões)

Comparação **pareada** (mesmas 100 questões, diferença por questão):

| Métrica | Produção | Otimizado | Δ pareado | IC 95% | Questões que melhoraram / pioraram |
|---|---|---|---|---|---|
| ROUGE-L | 0,2075 ± 0,0042 | 0,2068 ± 0,0042 | −0,0007 (EP 0,0030) | [−0,0066; +0,0053] | 48 / 52 |
| F1 (parâmetros **idênticos**) | 0,2593 ± 0,0054 | 0,2623 ± 0,0054 | +0,0030 (EP 0,0032) | [−0,0032; +0,0092] | 55 / 45 |

Na rodada `rougel` a avaliação "produção" do holdout foi executada duas vezes (antes e depois de uma retomada): 0,2072 e 0,2075. Junto com a linha F1, isso mostra que repetir **exatamente** a mesma configuração varia 0,0003–0,003, por não determinismo do LLM e do review.

Métricas de recuperação no holdout da rodada `rougel`, em que os parâmetros de fato mudaram:

| Indicador | Produção (`th=0.9`, corte 0,6) | Otimizado (`th=0.65`, `λ=0.9`, corte 0,26) |
|---|---|---|
| Recall do ouro | 0,316 | **0,550** |
| R-precision | 0,370 | **0,500** |
| KILT-RL | 0,078 | **0,106** (+35%) |
| Respostas sem nenhum documento | 38 de 100 | **0 de 100** |
| Caminho final | mmr 48, Similarity 21, Falha 31 | Falha 55, similarity_threshold 34, Similarity 9, mmr 2 |
| Palavras por resposta | 141 | 167 |
| **ROUGE-L** | 0,2075 | 0,2068 |

### 15.7 Análise

1. **A recuperação melhorou muito e a métrica de resposta não percebeu.** Com os limiares otimizados, o recall do ouro subiu de 0,32 para 0,55, a R-precision de 0,37 para 0,50, e as respostas sem contexto caíram de 38% para zero. O ROUGE-L ficou igual. ROUGE-L e F1 contra respostas do Reddit medem sobreposição de palavras com um texto de estilo livre. Uma resposta do conhecimento paramétrico do modelo pontua quase o mesmo que uma resposta ancorada nos documentos certos (seção 15.5). Esse é o fator que mais limita este HPO: **a função objetivo é quase insensível ao que a recuperação faz**.
2. **As diferenças entre trials estão dentro do ruído.** Os ganhos dos melhores trials (0,004–0,009) ficam em torno de 1 erro padrão, a amplitude por estágio em 2–3 EP, e o teste pareado no holdout tem IC 95% cruzando zero nas duas métricas. O GP chegou à mesma conclusão por outro caminho: o comprimento de escala terminou em 1,2 (o máximo da grade) em 5 dos 6 estágios, ou seja, o modelo não encontrou estrutura local no score.
3. **As duas buscas convergiram para a mesma região de limiares.** De forma independente, `rougel` e `f1` acharam o melhor ponto em `threshold_similarity` 0,65–0,68, `lambda_mult` 0,89–0,90 e corte do grader 0,26–0,27. Concordância de duas buscas independentes, somada à melhora clara de recall/R-precision/KILT-RL no holdout, é evidência de que essa região é melhor **para a recuperação**, ainda que ROUGE-L/F1 não a recompensem. Ressalva: o ouro do ELI5 tem baixa concordância entre anotadores (kappa 0,1; seção 3), então o tamanho exato do ganho de recall é incerto. O sentido do ganho, porém, aparece nos três indicadores (recall, R-precision e KILT-RL) e no fim das respostas sem contexto, que não depende do ouro.
4. **O estágio LLM não tem sinal.** Nenhuma combinação de decodificação superou a produção pela margem. No `rougel`, nenhum trial sequer ficou acima dela.
5. **O review com RAGAS reprova muito.** Entre 22% e 43% das questões terminam como `Falha` (a resposta foi reprovada até no MMR). Como o review também troca o modelo carregado na VRAM a cada questão, ele é um dos maiores custos do pipeline e merece avaliação própria: o corte de 0,9 do ResponseRelevancy pode estar rígido demais para respostas do ELI5.

### 15.8 Recomendações

- **Adotar os limiares encontrados** (`threshold_similarity≈0.65`, `lambda_mult≈0.9`, `grading_aprovacao≈0.26`) se o objetivo for respostas ancoradas em fonte: não pioram ROUGE-L/F1 e melhoram todas as métricas de recuperação.
- **Trocar ou complementar a função objetivo.** KILT-RL, que só conta o ROUGE-L quando a recuperação acertou, *claim recall* com NLI (gancho já existe em `dataset_longform.claim_recall`) ou o juiz LLM (`--metrica juiz`, hoje só no HotpotQA) recompensariam a ancoragem.
- **Reduzir o ruído antes de buscar mais.** Com EP ≈ 0,007–0,009, detectar ganhos de 0,005 exige ~3–4× mais questões por trial (o EP cai com √n). Fixar `seed` nas chamadas ao Ollama (gerador e review) também ajuda: repetir a mesma configuração hoje varia até 0,003 (seção 15.6).
- **Rever a faixa de busca do estágio topk com o limiar já ativo**, porque o efeito de `k_docs` depende de qual nó de recuperação está em uso.

---

## 16. Observações e pontos de atenção

Pontos encontrados durante a leitura do código e dos logs que afetam a interpretação dos resultados:

1. **Produção fora da faixa do limiar.** O valor de produção `threshold_similarity=0.9` está acima da relevância máxima observada (~0,82–0,84) e fora dos limites [0,65; 0,85]. Os logs confirmam: as 300 chamadas ao nó de limiar com 0,9 registradas no `hpo_full.txt` (100 no `rougel`, 200 no `f1`) aprovaram **0** documentos, e em nenhuma avaliação com 0,9 a resposta saiu por `similarity_threshold`. A "produção" mede, portanto, o sistema **sem** o nó de limiar, caindo sempre em similaridade/MMR. O GP registra esse ponto na borda 0,85 do cubo (`para_cubo` faz *clip*), o que mistura no modelo dois regimes diferentes no mesmo ponto.

   A metade de cima da faixa também quase não tem efeito. Fração das respostas que saíram pelo nó de limiar, por faixa de `threshold_similarity` nas avaliações de busca:

   | Faixa | Avaliações (`rougel` / `f1`) | Saída por `similarity_threshold` (`rougel` / `f1`) |
   |---|---|---|
   | < 0,75 | 56 / 12 | 33% / 28% |
   | 0,75 – 0,80 | 1 / 1 | 13% / 13% |
   | 0,80 – 0,85 | 10 / 10 | 2% / 1% |
   | 0,9 (produção) | 1 / 38 | 0% / 0% |

   O GP gastou 10 avaliações por métrica na faixa 0,80–0,85, onde o nó praticamente não deixa nada passar. Isso provavelmente acontece porque o warm-start, registrado em 0,85, puxa a busca para essa borda. Um teto de ~0,78 concentraria os trials onde o limiar de fato atua.
2. **A métrica não enxerga a ancoragem.** Ver seções 15.5–15.7: responder sem documento custa pouco em ROUGE-L/F1.
3. **MMR divide `k_docs` por 5 fixo.** `retrieve_docs_mmr_node` (em `GraphState_full.py`) usa `k_docs // 5` por consulta, enquanto o nó de limiar divide pelo número real de consultas (4 no modo `tres`). Assim, o MMR recupera menos documentos que os outros caminhos para o mesmo `k_docs`.
4. **Sugestões repetidas no estágio topk.** Com duas dimensões inteiras, o arredondamento faz o GP sugerir pontos já avaliados: no `f1`, 7 dos 20 trials vieram do cache (seção 10.5). Uma correção simples seria descartar candidatos cujo ponto arredondado já foi observado antes de escolher o de maior EI.
5. **`hpo_full.txt` guarda só a última execução.** O shell redireciona com `>`, então cada retomada sobrescreve o log anterior. O histórico completo fica só no checkpoint e nos JSONL. Trocar por `>>` preservaria os logs.
6. **`duracao_horas` no JSON final** mede só a última retomada (≈ 0 quando tudo vem do cache). A duração real é a soma de `duracao_s` dos JSONL (seção 15.1).
7. **`analise_documentos.py` não existe no repositório.** O shell o chama após os gráficos com `|| true`, então a falha passa em silêncio.
8. **Docstrings desatualizadas.** O cabeçalho de `hpo_rag_full.py` ainda descreve o fluxo do HotpotQA com algoritmo genético; o caminho padrão hoje é ELI5 + bayesiano em estágios. A docstring de `OtimizadorEmEstagios` fala em "dois estágios"; hoje são três.
9. **Ruído vs. tamanho da amostra.** Com 30 questões, o EP medido nos trials ficou entre 0,005 e 0,008 em ROUGE-L (mediana 0,007) e entre 0,007 e 0,011 em F1 (mediana 0,0085). A margem de 1·EP exige ganhos dessa ordem para trocar de líder. Aumentar `SUBAMOSTRA` reduz o EP (cai com √n), ao custo de tempo proporcional.

---

## 17. Referência rápida de comandos

```bash
# Pipeline completo em segundo plano (ambas as métricas)
nohup ./run_hpo_eli5.sh > run_hpo_eli5.txt 2>&1 &

# Só estimar o custo
python3 hpo_rag_full.py --dataset eli5 --metrica rougel --dry-run \
    --amostra 600 --subamostra 30 --trials limiares=25 topk=20 llm=25 \
    --confirmar 30 --validar 100 --min-por-questao 1.5

# Piloto barato para medir minutos por questão
python3 hpo_rag_full.py --dataset eli5 --faiss-path <índice> \
    --estagios limiares --trials limiares=1 --subamostra 4 --saida-dir logs_hpo_eli5/piloto

# Retomar uma rodada interrompida (mesma data de início)
DATA=20261022 RETOMAR=1 PULAR_DOWNLOAD=1 PULAR_CORPUS=1 PULAR_INDICE=1 CONFIRMA=1 \
    nohup ./run_hpo_eli5.sh > retomada.txt 2>&1 &

# Só uma métrica, com limites próprios
METRICAS="f1" LIMITES="threshold_similarity=0.70,0.84" ./run_hpo_eli5.sh

# Regerar gráficos
python3 plot_hpo.py --log logs_hpo_eli5/20261022/rougel/avaliacoes_*.jsonl \
    --melhores logs_hpo_eli5/20261022/rougel/melhores_parametros_*.json \
    --saida-dir figuras_eli5/20261022/rougel

# Ver (sem gravar) o que mudaria no projeto
python3 aplicar_params.py --params logs_hpo_eli5/20261022/rougel/melhores_parametros_*.json
```

### Variáveis do `run_hpo_eli5.sh`

| Variável | Padrão | Função |
|---|---|---|
| `EMB` | 4 | Modelo de embedding (4 = multilingual-e5-large) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 500 / 80 | Chunking em tokens |
| `DISTRATORES` | 20000 | Páginas aleatórias no corpus |
| `POOL_HPO` / `SUBAMOSTRA` | 600 / 30 | Pool e questões por trial |
| `TRIALS_LIMIARES` / `TRIALS_TOPK` / `TRIALS_LLM` | 25 / 20 / 25 | Avaliações por estágio |
| `MARGEM` | 1.0 | Múltiplo do erro padrão para trocar de líder |
| `CONFIRMAR` / `VALIDAR` | 30 / 100 | Tamanho da confirmação e do holdout |
| `REVIEW` | 1 | Liga o review com RAGAS |
| `GRADING_VOTOS` / `GRADING_WORKERS` | 1 / 1 | Votos e paralelismo do grader |
| `LIMITES` | `threshold_similarity=0.65,0.85` | Estreita a faixa de busca |
| `METRICAS` | `rougel f1` | Uma rodada completa por métrica |
| `PULAR_*`, `RETOMAR`, `CONFIRMA`, `DATA` | — | Pular etapas, retomar, dispensar a pausa de 20 s, fixar a pasta |
