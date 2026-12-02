#!/bin/bash
# Pipeline do HPO com ELI5 (versão KILT): dados -> corpus -> índice -> HPO por
# métrica -> gráficos.
#
#   nohup ./run_hpo_eli5.sh > run_hpo_eli5.txt 2>&1 &
#
# Etapas puláveis: PULAR_DOWNLOAD=1 PULAR_CORPUS=1 PULAR_INDICE=1 PULAR_HPO=1
# Outras: RETOMAR=1, CONFIRMA=1, METRICAS="rougel"
#
# Métricas: por padrão, cada estágio tem a sua (METRICA_POR_ESTAGIO):
#   f1_contexto  F1 entre as páginas entregues ao gerador e as páginas-ouro
#   bertscore    F1 do BERTScore (roberta-large), máximo sobre as referências
# Protocolo do KILT para o ELI5 (kilt/eval_downstream.py), gravado sempre:
#   rougel  ROUGE-L, sem normalização, máximo sobre as respostas de referência
#   f1      F1 de tokens com normalização SQuAD, máximo sobre as referências
# R-precision, KILT-RL e KILT-F1 (só quando a recuperação acertou as páginas)
# também são gravados em toda avaliação. Recusa vale 0 em todas.

set -u

# O HPO importa GraphState_full.py, prompts.py e extract_functions.py da raiz do
# repositório, um nível acima desta pasta. Sem isso no PYTHONPATH, o import falha.
RAIZ_REPO="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$RAIZ_REPO${PYTHONPATH:+:$PYTHONPATH}"

# ------------------------------- parâmetros -----------------------------------
DIR_DADOS="${DIR_DADOS:-data/eli5}"
DEV="$DIR_DADOS/eli5-dev-kilt.jsonl"
CORPUS="$DIR_DADOS/eli5_corpus.jsonl"
# Knowledge source do KILT (34,76 GiB). Baixe uma vez com `wget -c`, que retoma:
#   wget -c http://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json -P data/eli5
KS="${KS:-$DIR_DADOS/kilt_knowledgesource.json}"
DISTRATORES="${DISTRATORES:-20000}"   # páginas aleatórias somadas às de provenance

EMB="${EMB:-4}"
CHUNK_SIZE="${CHUNK_SIZE:-500}"
CHUNK_OVERLAP="${CHUNK_OVERLAP:-80}"
DEVICE="${DEVICE:-cuda}"              # embedding do corpus: na CPU leva horas

POOL_HPO="${POOL_HPO:-600}"           # o dev do KILT tem 1.507 questões
SUBAMOSTRA="${SUBAMOSTRA:-30}"        # contínuo por questão: ruído menor que o EM
MODELO="${MODELO:-1}"
OTIMIZADOR="${OTIMIZADOR:-bayes}"
TRIALS_LIMIARES="${TRIALS_LIMIARES:-25}"   # 3 dimensões: limiar, lambda e corte do grader
TRIALS_TOPK="${TRIALS_TOPK:-20}"
TRIALS_LLM="${TRIALS_LLM:-25}"
MARGEM="${MARGEM:-1.0}"
CONFIRMAR="${CONFIRMAR:-30}"
# Holdout disjunto do pool (o test do KILT não tem respostas), sorteado com a
# semente SEED+1. A comparação final avalia nele produção, os limiares da rodada
# do Felipe e o otimizado, nas mesmas perguntas; analise_holdout.py faz a estatística.
VALIDAR="${VALIDAR:-200}"

GRADING_VOTOS="${GRADING_VOTOS:-1}"
GRADING_WORKERS="${GRADING_WORKERS:-1}"   # llama-server com -np 1
GRADING_NUM_CTX="${GRADING_NUM_CTX:-0}"   # 0 = igual ao gerador (evita recarregar o modelo)
TIMEOUT_GERACAO="${TIMEOUT_GERACAO:-900}" # resposta longa demora mais que um span
GRADING_TIMEOUT="${GRADING_TIMEOUT:-600}"
# Corte de aprovação do grader: hiperparâmetro do estágio 'limiares', otimizado
# junto com threshold_similarity e lambda_mult. O warm-start parte do valor do
# projeto (0.6); GRADING_APROVACAO muda só esse ponto de partida.
GRADING_APROVACAO="${GRADING_APROVACAO:-}"
RETENTATIVAS="${RETENTATIVAS:-1}"
SUB_QUERIES="${SUB_QUERIES:-tres}"
REASONING="${REASONING:-off}"
# Review com RAGAS (ResponseRelevancy no qwen3.5:9b): parte da arquitetura, então
# ligado por padrão — o HPO otimiza o sistema real. Custa caro: com -np 1 e o 26B
# ocupando a VRAM, o Ollama troca de modelo a cada questão. Meça no piloto.
REVIEW="${REVIEW:-1}"
# Estimativa de custo. NÃO MEDIDO para resposta longa: rode o piloto e ajuste.
MIN_QUESTAO="${MIN_QUESTAO:-1.5}"

# Faixa útil do limiar da RS1. Na rodada antiga, o diag_recuperacao.py mediu as
# relevâncias do e5 entre ~0.67 e ~0.84 (ouro 0.68–0.84, ruído 0.68–0.82): abaixo
# de 0.65 nada é cortado, e perto do topo quase tudo é. Fora da faixa útil o GP
# gasta trials onde nada muda.
# ANTES DA RODADA: recalcule a faixa com o diag_recuperacao.py no servidor, no
# índice que será usado, e ajuste aqui (LIMITES=threshold_similarity=MIN,MAX).
# O valor de produção (0.9) fica fora da faixa: é avaliado só como referência.
LIMITES="${LIMITES:-threshold_similarity=0.65,0.78}"

# Cada estágio é julgado pelo que controla: limiares e topk pelo F1 de contexto
# (páginas certas entregues ao gerador), llm pelo BERTScore. "por_estagio" faz uma
# rodada com METRICA_POR_ESTAGIO; METRICAS="rougel f1" reproduz a rodada antiga
# (uma rodada completa por métrica, com --metrica).
METRICAS="${METRICAS:-por_estagio}"
METRICA_POR_ESTAGIO="${METRICA_POR_ESTAGIO:-limiares=f1_contexto,topk=f1_contexto,llm=bertscore}"
BERTSCORE_DEVICE="${BERTSCORE_DEVICE:-cpu}"   # CPU: não disputa a GPU com o Ollama

DATA="${DATA:-$(date +%Y%m%d)}"   # para retomar outro dia: DATA=<data do início>
BASE_SAIDA="logs_hpo_eli5/$DATA"
mkdir -p "$BASE_SAIDA"

case "$EMB" in
    4) NOME_EMB="multilingual-e5-large" ;;
    *) NOME_EMB="all-mpnet-base-v2" ;;
esac
FAISS="${FAISS:-bd/faiss_eli5_corpus_${NOME_EMB}_chunk${CHUNK_SIZE}o${CHUNK_OVERLAP}}"

echo "=== HPO ELI5 $DATA | emb=$EMB ($NOME_EMB) | pool=$POOL_HPO | busca=$SUBAMOSTRA ==="
echo "    métricas:  $METRICAS (uma rodada completa por item; por_estagio = $METRICA_POR_ESTAGIO)"
echo "    busca:     $OTIMIZADOR — limiares ($TRIALS_LIMIARES) -> topk ($TRIALS_TOPK) -> llm ($TRIALS_LLM)"
echo "    review:    $([ "$REVIEW" = "1" ] && echo "ligado (RAGAS, qwen3.5:9b)" || echo desligado)"
echo "    grading:   corte de aprovação otimizado no estágio limiares (partida ${GRADING_APROVACAO:-0.6})"
echo "    limites:   $LIMITES"
echo "    índice:    $FAISS"

# ------------------------------- 1. dados -------------------------------------
if [ "${PULAR_DOWNLOAD:-0}" != "1" ]; then
    echo "[1/5] Repositório ELI5 e split dev do KILT..."
    python3 download_eli5.py --etapas repo kilt --dir "$DIR_DADOS" \
        || { echo "Falha no download. Veja a mensagem acima."; exit 1; }
fi
[ -f "$DEV" ] || { echo "Dev ausente: $DEV"; exit 1; }

# ------------------------------- 2. corpus ------------------------------------
if [ "${PULAR_CORPUS:-0}" != "1" ] && [ ! -f "$CORPUS" ]; then
    if [ ! -f "$KS" ]; then
        echo "[2/5] Knowledge source ausente em $KS. Baixe uma vez (34,76 GiB, retomável):"
        echo "      wget -c http://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json -P $DIR_DADOS"
        echo "      (ou KS=<url> para ler direto da rede, sem gravar — não retoma se cair)"
        exit 1
    fi
    echo "[2/5] Corpus: páginas de provenance + $DISTRATORES distratoras (uma passada no KS)..."
    python3 download_eli5.py --etapas corpus --dir "$DIR_DADOS" --ks "$KS" \
        --distratores "$DISTRATORES" > "$BASE_SAIDA/corpus.txt" 2>&1 \
        || { echo "Falha no corpus: $BASE_SAIDA/corpus.txt"; exit 1; }
    tail -3 "$BASE_SAIDA/corpus.txt"
fi
[ -f "$CORPUS" ] || { echo "Corpus ausente: $CORPUS"; exit 1; }

# ------------------------------- 3. índice ------------------------------------
if [ "${PULAR_INDICE:-0}" != "1" ] && [ ! -d "$FAISS" ]; then
    echo "[3/5] Índice FAISS ($DEVICE)..."
    python3 build_faiss_hotpot.py --corpus-jsonl "$CORPUS" --itens-jsonl "$DEV" \
        --emb "$EMB" --chunk-size "$CHUNK_SIZE" --chunk-overlap "$CHUNK_OVERLAP" \
        --device "$DEVICE" --saida "$FAISS" > "$BASE_SAIDA/indice.txt" 2>&1 \
        || { echo "Falha no índice: $BASE_SAIDA/indice.txt"; exit 1; }
fi
[ -d "$FAISS" ] || { echo "Índice ausente: $FAISS"; exit 1; }

# ------------------------------- 4. estimativa --------------------------------
N_METRICAS=$(echo "$METRICAS" | wc -w)
echo "[4/5] Custo estimado (POR MÉTRICA; multiplique por $N_METRICAS):"
python3 hpo_rag_full.py --dataset eli5 --eli5 "$DEV" --metrica rougel --dry-run \
    --amostra "$POOL_HPO" --subamostra "$SUBAMOSTRA" --otimizador "$OTIMIZADOR" \
    --trials "limiares=$TRIALS_LIMIARES" "topk=$TRIALS_TOPK" "llm=$TRIALS_LLM" \
    --confirmar "$CONFIRMAR" --validar "$VALIDAR" --min-por-questao "$MIN_QUESTAO" \
    --limites $LIMITES

if [ "${CONFIRMA:-0}" != "1" ] && [ "${PULAR_HPO:-0}" != "1" ]; then
    echo "Começando em 20s. Ctrl-C para ajustar. MIN_QUESTAO=$MIN_QUESTAO é palpite:"
    echo "meça antes com um piloto (--trials limiares=1 --estagios limiares --subamostra 4)."
    sleep 20
fi

# ------------------------------- 5. HPO por métrica ---------------------------
RESUMO_FINAL=""
for METRICA in $METRICAS; do
    SAIDA="$BASE_SAIDA/$METRICA"
    FIGURAS="figuras_eli5/$DATA/$METRICA"
    mkdir -p "$SAIDA" "$FIGURAS"
    echo
    echo "############ MÉTRICA: $METRICA ############"

    if [ "${PULAR_HPO:-0}" != "1" ]; then
        EXTRA=""
        [ "${RETOMAR:-0}" = "1" ] && EXTRA="--retomar"
        [ "$REVIEW" = "1" ] && EXTRA="$EXTRA --review"
        [ -n "$GRADING_APROVACAO" ] && EXTRA="$EXTRA --grading-aprovacao $GRADING_APROVACAO"
        if [ "$METRICA" = "por_estagio" ]; then
            ARG_METRICA="--metrica-por-estagio $METRICA_POR_ESTAGIO"
        else
            ARG_METRICA="--metrica $METRICA"
        fi
        python3 hpo_rag_full.py \
            --dataset eli5 --eli5 "$DEV" \
            --emb "$EMB" --faiss-path "$FAISS" --modelo "$MODELO" \
            --amostra "$POOL_HPO" --subamostra "$SUBAMOSTRA" \
            --otimizador "$OTIMIZADOR" \
            --trials "limiares=$TRIALS_LIMIARES" "topk=$TRIALS_TOPK" "llm=$TRIALS_LLM" \
            $ARG_METRICA --bertscore-device "$BERTSCORE_DEVICE" \
            --margem "$MARGEM" --confirmar "$CONFIRMAR" \
            --grading-votos "$GRADING_VOTOS" --grading-workers "$GRADING_WORKERS" \
            --grading-num-ctx "$GRADING_NUM_CTX" --grading-timeout "$GRADING_TIMEOUT" \
            --timeout-geracao "$TIMEOUT_GERACAO" --retentativas-questao "$RETENTATIVAS" \
            --sub-queries "$SUB_QUERIES" --reasoning "$REASONING" \
            --prompts projeto --validar "$VALIDAR" \
            --limites $LIMITES \
            --saida-dir "$SAIDA" $EXTRA \
            > "$SAIDA/hpo_full.txt" 2>&1 \
            || { echo "[!] HPO '$METRICA' falhou: $SAIDA/hpo_full.txt (RETOMAR=1 continua)."; continue; }
    fi

    MELHORES=$(ls -t "$SAIDA"/melhores_parametros_*.json 2>/dev/null | head -1)
    [ -z "$MELHORES" ] && { echo "[!] Sem melhores_parametros em $SAIDA."; continue; }
    echo "    parâmetros: $MELHORES"
    if python3 plot_hpo.py --log "$SAIDA"/avaliacoes_*.jsonl --melhores "$MELHORES" \
        --saida-dir "$FIGURAS" > "$SAIDA/plot_hpo.txt" 2>&1; then
        echo "    figuras: $FIGURAS"
    else
        echo "[!] Falha ao gerar figuras; consulte $SAIDA/plot_hpo.txt."
    fi
    python3 analise_documentos.py --log "$SAIDA"/avaliacoes_*.jsonl --rotulos validacao \
        --saida "$FIGURAS/documentos.png" > /dev/null 2>&1 || true
    if python3 analise_holdout.py --logs "$SAIDA"/avaliacoes_*.jsonl \
        --saida-md "$SAIDA/analise_holdout.md" --saida-csv "$SAIDA/analise_holdout.csv" \
        > "$SAIDA/analise_holdout.txt" 2>&1; then
        echo "    holdout: $SAIDA/analise_holdout.md"
    else
        echo "[!] Falha na análise do holdout; consulte $SAIDA/analise_holdout.txt."
    fi

    RESUMO_FINAL="$RESUMO_FINAL
  [$METRICA] $MELHORES
             log: $SAIDA/hpo_full.txt | figuras: $FIGURAS"
done

echo
echo "Pronto.$RESUMO_FINAL"