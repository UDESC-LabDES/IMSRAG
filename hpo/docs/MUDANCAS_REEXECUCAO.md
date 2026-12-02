# Reexecução do HPO: o que mudou em relação à rodada do Felipe

Branch `hpo-reexecucao`, criado a partir de `0471107` (repositório oficial do IMSRAG). O primeiro commit traz o código do HPO **sem alteração** (`HPO_ELI5@c0a291c`). Cada commit seguinte faz uma mudança, com o motivo na mensagem, para que o diff mostre exatamente o que difere da rodada de 22/10/2026.

Nada foi rodado com LLM, Ollama ou índice FAISS. Os testes usam componentes falsos (ver [Testes](#testes)).

## Mudanças, commit a commit

| Commit | O que mudou | Por quê |
|---|---|---|
| `3e719f5` Importação | `hpo/` com o código do Felipe, byte a byte. O HPO passa a usar `GraphState_full.py`, `prompts.py` e `extract_functions.py` da raiz | Uma fonte de verdade só: o HPO otimiza o pipeline que vai para produção |
| `a365adf` Prompts do repositório | `--prompts projeto` usa o `prompts.py` do repositório e a expansão de `PROMPTS_EXPANSAO`. A RS1 do HPO rotula os documentos como `Title:/Description:`, igual às RS2 e RS3 | Com o `GraphState_full.py` da raiz, `--prompts eli5` parava com erro e `--prompts projeto` usava, em silêncio, a expansão do HotpotQA. Os prompts do repositório são idênticos aos do `prompts_eli5.py` (conferido um a um). Na rodada do Felipe, os documentos vinham como `Title:/Content:` |
| `1dd86dd` Recusa | Sem documento aprovado e sem resposta gerada, a resposta é a mensagem fixa `MENSAGEM_RECUSA` (`prompts.py`), sem chamar o LLM, e `recusa=True` | Antes, o LLM respondia de memória (`PROMPT_ANSWER_FAULT`). Na validação final da rodada ROUGE-L, 34 de 200 respostas saíram por esse caminho e entraram nas métricas como se fossem do RAG |
| `fbc1c02` Reprovada | A resposta reprovada pela revisão em todos os degraus continua sendo entregue, mas com `reprovada=True` | Separar resposta aprovada de resposta entregue apesar da reprovação |
| `807a634` Nota 0,00 vale | A revisão (RAGAS) só pede a nota de novo quando há exceção ou NaN. As notas ficam no estado (`nota_cu`, `nota_ar`) | Antes, 0,00 era tratado como erro e a resposta ganhava novas chances. O RAGAS dá 0 a respostas evasivas. Efeito colateral corrigido: um NaN aprovava a resposta |
| `87ca9ba` Título na RS3 | A RS3 (MMR) grava o título da página na metadata. O HPO também lê o título da linha `Title:` do texto, se faltar, e conta os casos (`docs_sem_titulo`) | Sem título, toda resposta gerada com documentos da RS3 (aprovada na RS3 ou reprovada no fim) teria recall de páginas zero: 40% das respostas nos logs antigos (1.759 de 4.430). A geração não muda |
| `1cda6cc` Métricas | F1 de contexto, BERTScore, recusa vale 0 e métrica por estágio (detalhes abaixo) | O ROUGE-L guiou os três estágios, mas não enxerga a recuperação: os limiares do Felipe subiram o recall das páginas-ouro de 0,32 para 0,55, e o ROUGE-L não mudou |
| `7ba57b8` Espaço de busca | Limiar da RS1 em 0,65–0,78. `grading_aprovacao` em degraus de 0,1 (0,3 a 1,0). A produção fora da faixa não entra no GP | As notas do grader são quase discretas: 0,62 e 0,58 aprovam os mesmos documentos. Com o limiar 0,9 a RS1 não aprova nada; registrar esse resultado na borda 0,78 enganaria o GP |
| `305473e` Holdout | 200 perguntas fora do pool. Produção, limiares do Felipe e otimizado nas mesmas perguntas. `analise_holdout.py` faz IC por bootstrap, Wilcoxon e Holm e aplica a regra de decisão | 100 perguntas e um só Δ não separavam efeito de ruído na rodada antiga |
| `f5ba7fe` Latência e registro | Latência por pergunta e tempo por nó. A resposta completa, o caminho no grafo, as notas do grader e da revisão ficam no JSONL. No holdout, o cache do grader começa vazio a cada pergunta | Latência é o tempo da pergunta entrar até a resposta sair. Com o cache da rodada inteira, ela sairia menor que a real |
| `ed75c20` Dependências e documentação | `hpo/requirements.txt`, este documento e a estimativa do `--dry-run`, que passa a contar as três configurações do holdout | Ambiente reproduzível; a estimativa de custo tinha ficado com duas configurações no commit do holdout |
| este Piso no BERTScore | A métrica `bertscore` do HPO passa a ser max(0, BERTScore). O valor sem o piso fica em `bertscore_bruto`, e cada avaliação conta as respostas negativas (`n_bertscore_negativo`) | Com o *rescale*, uma resposta ruim pode ficar negativa e valeria menos que a recusa, que vale 0 |

### Métricas (commit `1cda6cc`)

- **F1 de contexto**, por pergunta, no nível de página: T = páginas entregues ao gerador, G = páginas-ouro. Precisão = |T∩G|/|T|, recall = |T∩G|/|G| (é o recall do ouro de antes), F1 = 2PR/(P+R). T vazio ou recusa: 0.
- **BERTScore**: F1 do `roberta-large` (inglês, com *rescale* pelo baseline), a nota máxima entre as respostas de referência. Calculado por lote no fim de cada avaliação, na CPU. Duas observações:
  - Com o *rescale*, 0 é mais ou menos a nota de um par de textos sem relação, e uma resposta ruim pode ficar negativa. Para nenhuma resposta valer menos que a recusa (0), a métrica `bertscore` usa max(0, ·). O valor sem o piso fica em `bertscore_bruto`, e `n_bertscore_negativo` conta quantas respostas ficaram abaixo de 0 em cada avaliação. A análise do holdout mostra os dois.
  - O `bert_score` corta em silêncio textos acima de 512 tokens. Cada pergunta registra se a resposta ou alguma referência foi cortada.
- **Recusa vale 0** em todas as métricas da resposta (ROUGE-L, F1, EM, KILT-RL, KILT-F1, BERTScore). Sem isso, a própria mensagem de recusa ganharia nota.
- **Métrica por estágio**: `limiares` e `topk` são julgados pelo F1 de contexto; `llm`, pelo BERTScore. A margem, a confirmação e o cache de avaliações usam a métrica do estágio. Todas as métricas continuam gravadas. `--metrica rougel` reproduz a rodada antiga.

### Regra de decisão do holdout

O otimizado substitui a produção se melhorar pelo menos uma métrica principal (F1 de contexto ou BERTScore) com p ajustado (Holm) < 0,05 e não piorar a outra de forma significativa. O relatório `analise_holdout.md` repete a regra e mostra o resultado.

## Problemas do grafo do repositório que ficaram para outro branch

Estes trechos não são usados pelo HPO, ou são contornados por ele. Não foram alterados aqui, de propósito:

1. **Resposta reprovada que sai sem marca.** Se a revisão reprova na RS1 ou na RS2 e a RS3 não aprova nenhum documento, `generate_choice` vai direto a `END`. Sai a resposta reprovada, com `documents=[]` e `search_method="mmr"`, sem passar por `gen_answer_fault` (4 de 200 perguntas no log antigo). O HPO marca `reprovada` pelo resultado observado da última revisão e usa como T os documentos da última chamada ao gerador. O grafo continua com essa saída.
2. O limiar da RS1 em `retrieve_docs_similarity_threshold_node` não filtra nada (`kwargs={"score_threshold": ...}`). O HPO usa a versão corrigida dele, `_retrieve_threshold_corrigido`.
3. Falha aberta do `grading_node`: resposta ilegível do avaliador vira nota 1,0 e aprova o documento. O HPO usa o `grading_paralelo.py`, que dá 0.
4. A RS2 grava a URL das fontes em `url`, e não em `source`.

## Antes do piloto, no servidor

1. **Código:** use `git clone` ou `git checkout hpo-reexecucao` no servidor. Não copie a pasta do Windows: o `run_hpo_eli5.sh` sai com CRLF e o bash não o executa.
2. **Ambiente:** `pip install -r hpo/requirements.txt` (no venv do HPO, só o `bert-score` e as 6 dependências do fim do arquivo são novos). Na primeira avaliação, o BERTScore baixa o `roberta-large` (~1,4 GB) do HuggingFace. Sem internet no servidor, baixe antes.
3. **Testes:** `cd hpo && pip install pytest && python -m pytest`, e depois `python -m pytest -m lento` (BERTScore de verdade).
4. **Faixa do limiar:** recalcule no índice da rodada e ajuste `LIMITES` (a faixa 0,65–0,78 veio da medição antiga):

   ```bash
   cd hpo
   python3 diag_recuperacao.py --dataset eli5 --eli5 data/eli5/eli5-dev-kilt.jsonl \
       --emb 4 --faiss-path bd/faiss_eli5_corpus_multilingual-e5-large_chunk500o80 --amostra 200
   ```

   A seção `[3] Relevância` mostra as faixas do ouro e do ruído. Abaixo do mínimo, o limiar não corta nada; acima do máximo, corta tudo.
5. **Ollama:** `gemma4:26b` e `qwen3.5:9b` disponíveis, como na rodada antiga.
6. **Dados:** `hpo/data/eli5/eli5-dev-kilt.jsonl` e o índice em `hpo/bd/` (ou aponte com `FAISS=`). As duas pastas estão no `.gitignore`.

## Piloto

Quatro perguntas, um trial, só o estágio `limiares` (duas avaliações: produção e uma sugestão do GP):

```bash
cd hpo
export PYTHONPATH="$(git rev-parse --show-toplevel)"
mkdir -p logs_hpo_eli5/piloto_reexecucao
python3 hpo_rag_full.py --dataset eli5 --eli5 data/eli5/eli5-dev-kilt.jsonl \
    --emb 4 --faiss-path bd/faiss_eli5_corpus_multilingual-e5-large_chunk500o80 \
    --prompts projeto --review --amostra 600 --subamostra 4 \
    --estagios limiares --trials limiares=1 \
    --grading-votos 1 --grading-workers 1 --timeout-geracao 900 \
    --limites threshold_similarity=0.65,0.78 \
    --saida-dir logs_hpo_eli5/piloto_reexecucao \
    2>&1 | tee logs_hpo_eli5/piloto_reexecucao/piloto.txt
```

O que conferir no log:

- `[prompts] repositório: prompts.py + 3 prompts de expansão`;
- `[i] Métrica por estágio: limiares=f1_contexto, topk=f1_contexto, llm=bertscore`;
- `[i] Produção fora da faixa de busca: avaliada só como referência`;
- nas linhas `THRESHOLD`, a faixa de relevância vista contra o limiar. Com a produção (0,9), a RS1 deve aprovar pouco ou nada;
- nas linhas `GRADING`, notas em degraus e, quando o GP propuser um corte quebrado, `grading_aprovacao X -> Y (degrau efetivo)`;
- nas linhas de cada pergunta, `f1ctx=` e as marcas `[RECUSA]` e `[REPROVADA]`;
- `BERTScore de 4 perguntas em Ns`, com o carregamento do modelo uma vez só e a contagem de respostas negativas (piso 0);
- no resumo da avaliação, `score[f1_contexto]`, `F1ctx`, `BERTScore`, `recusas`, `reprovadas` e a linha de latência.

No `avaliacoes_*.jsonl`, confira em uma pergunta os campos `resposta`, `caminho`, `tempos_nos`, `notas_avaliador`, `nota_cu`, `nota_ar`, `latencia_s`, `bertscore`, `bertscore_bruto` e `bertscore_truncado_resposta`. Divida `duracao_s` por 4 para obter os minutos por pergunta (`MIN_QUESTAO`).

## Rodada completa

```bash
cd hpo
LIMITES=threshold_similarity=<MIN>,<MAX> MIN_QUESTAO=<minutos por pergunta do piloto> \
    PULAR_DOWNLOAD=1 nohup ./run_hpo_eli5.sh > run_hpo_eli5_$(date +%Y%m%d).txt 2>&1 &
```

Padrões novos do script: `METRICAS=por_estagio`, `VALIDAR=200`, `BERTSCORE_DEVICE=cpu`, `LIMITES=threshold_similarity=0.65,0.78`. O script põe a raiz do repositório no `PYTHONPATH`, pula corpus e índice quando já existem e, no fim, gera `logs_hpo_eli5/<DATA>/por_estagio/analise_holdout.md` e `.csv`. `METRICAS="rougel f1"` reproduz a rodada antiga.

## Testes

`hpo/testes/`, com `pytest`, sem LLM e sem índice. Rodaram num venv com as versões do `requirements.txt` (torch para CPU):

- 74 testes rápidos: F1 de contexto; recusa zera as métricas (inclusive na função objetivo); piso 0 do BERTScore com o bruto gravado e os negativos contados; métrica por estágio e cache por métrica; degraus do grader e cache pelo valor efetivo; produção fora da faixa fora do GP; `gen_answer_fault` sem chamar o LLM; revisão com nota 0; títulos das três estratégias; `analise_holdout.py` com dados sintéticos; e o grafo real com vectorstore, LLM, grader e revisão falsos, nos quatro caminhos (aprovada, recusa, reprovada pelo `END` e pelo `gen_answer_fault`), com latência e cache limpo.
- 4 testes lentos (`-m lento`): BERTScore de verdade (recusa 0, máximo entre duas referências, piso 0 sobre o valor real, texto acima de 512 tokens marcado como truncado, hash de configuração).

Não testado aqui: chamadas reais ao Ollama e ao RAGAS, o índice FAISS do ELI5, a GPU, a execução do `run_hpo_eli5.sh` (só a sintaxe, com `bash -n`) e o `diag_recuperacao.py`.
