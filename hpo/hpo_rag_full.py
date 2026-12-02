#!/usr/bin/env python3
"""
HPO sequencial com warm-start para o RAG do projeto, avaliado no HotpotQA (treino).

Versão adaptada do script genérico para o projeto real:

  * dataset            -> HotpotQA split de treino, amostra balanceada
                          bridge/comparison com semente fixa (hotpotqa_dataset.py)
  * corpus             -> índice FAISS dos parágrafos do HotpotQA, criado uma vez
                          por build_faiss_hotpot.py (o índice EpagriTEC não serve
                          para essas perguntas)
  * geração            -> grafo LangGraph completo de GraphState_full.py
                          (sub-queries -> threshold -> grading -> geração -> review)
  * métrica            -> Exact Match e F1 de tokens oficiais do HotpotQA, com
                          LLM-as-a-judge (qwen3.5:9b) opcional
  * troca de modelos   -> reusa descarregar_modelo_ollama / verificar_se_modelo_esta_ativo
  * busca              -> algoritmo genético sequencial, um parâmetro por vez,
                          com warm-start nos valores hoje em produção

IMPORTANTE: este script NÃO importa `model_for_tests_full.py`, porque aquele
arquivo executa o teste (login no HF, initialize_model, search) já no nível de
módulo. A topologia do grafo é reconstruída aqui, com os hiperparâmetros
injetados a cada indivíduo.

Fluxo completo:
    1) python3 build_faiss_hotpot.py --emb 4 --pool 2000
    2) python3 hpo_rag_full.py --dry-run --amostra 20 --pop 8 --geracoes 4
    3) nohup python3 hpo_rag_full.py --emb 4 --faiss-path bd/faiss_hotpot_... \
           --amostra 20 --pop 8 --geracoes 4 --metrica f1 > logs_hpo/run.txt 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import time
import uuid
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import httpx
import requests

from hotpotqa_dataset import (
    amostra_disjunta,
    avaliar_hotpot,
    load_balanced_hotpotqa,
    subamostra_estratificada,
)
from prompts_hotpot import (
    PROMPTS_HOTPOT,
    PROMPT_EXP_ASSUNTO,
    PROMPT_EXP_SINONIMOS,
    PROMPT_EXP_TOPICOS,
    PROMPT_SUBQUERY_ENTIDADES,
    PROMPT_SUBQUERY_SEGUNDO_HOP,
)

# ------------------------------------------------------------------------------
# Import do projeto. GraphState_full.py puxa torch/ragas/langchain: é pesado.
# ------------------------------------------------------------------------------
try:
    import GraphState_full as gs
    from GraphState_full import (
        GraphState,
        create_model_node,
        descarregar_modelo_ollama,
        gen_answer_fault,
        gen_choice_state,
        generate_answer_without_history,
        generate_choice,
        gerar_sub_queries,
        grading_node,
        retrieve_docs_mmr_node,
        retrieve_docs_similarity_node,
        retrieve_docs_similarity_threshold_node,
        reset_answer,
        decidir_review,
        review_notas_node,
        verificar_se_modelo_esta_ativo,
        _internal_extrair_descricao,
    )
except NameError as erro:  # pragma: no cover
    raise SystemExit(
        f"Falha ao importar GraphState_full.py: {erro}\n"
        "Confira a anotação de 'formatar_historico' — está '-> string' e deveria "
        "ser '-> str' (a anotação é avaliada na definição da função)."
    )

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama.llms import OllamaLLM
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

# ------------------------------------------------------------------------------
# Configuração fixa
# ------------------------------------------------------------------------------
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

MODELO_GERADOR = {1: "gemma4:26b", 2: "myllama32-vision-11b"}
MODELO_AVALIADOR = "qwen3.5:9b"

# Modelos de embedding do _constroeGrafo original (o índice do HotpotQA precisa
# ter sido construído com o mesmo switch).
EMBEDDINGS = {
    1: "sentence-transformers/all-mpnet-base-v2",
    2: "sentence-transformers/all-mpnet-base-v2",
    3: "sentence-transformers/all-mpnet-base-v2",
    4: "intfloat/multilingual-e5-large",
}

# Espaço de busca e valores de produção ficam em espaco_busca.py, para que
# plot_hpo.py e avaliar_final.py os leiam sem importar torch/ragas/langchain.
from bayes_opt import Espaco, OtimizadorBayesianoGP  # noqa: E402
from espaco_busca import (  # noqa: E402
    DECIMAIS,
    ESTAGIOS,
    LIMITES,
    PARAMETROS_BASE,
    SEQUENCIA_PARAMETROS,
    dentro_dos_limites,
    eh_inteiro,
    estagio_de,
    params_efetivos,
)
from grading_paralelo import CacheNotas, ConfigGrading, GradingParalelo  # noqa: E402
from metrica_bertscore import AvaliadorBERTScore  # noqa: E402

_CACHE_VECTORSTORE: Dict[str, FAISS] = {}


# Prompts de expansão em uso (modo --sub-queries tres). O padrão é o do HotpotQA;
# aplicar_prompts() troca pelos do dataset escolhido.
_PROMPTS_EXPANSAO: Tuple[str, ...] = (PROMPT_EXP_ASSUNTO, PROMPT_EXP_SINONIMOS,
                                      PROMPT_EXP_TOPICOS)


def aplicar_prompts(qual: str) -> None:
    """Instala os prompts do dataset sobre os globais do GraphState_full."""
    global _PROMPTS_EXPANSAO
    # GraphState_full atualizado (atualizar_graphstate_prompts.py): o próprio
    # grafo troca o conjunto. É o caminho preferido — uma fonte de verdade só.
    if hasattr(gs, "configurar_prompts"):
        gs.configurar_prompts(qual)
        if getattr(gs, "PROMPTS_EXPANSAO", ()):
            _PROMPTS_EXPANSAO = tuple(gs.PROMPTS_EXPANSAO)
        return
    # GraphState_full do repositório oficial: prompts fixos em prompts.py e
    # expansão em 3 eixos em gs.PROMPTS_EXPANSAO. Uma fonte de verdade só.
    if qual == "projeto":
        expansao = tuple(getattr(gs, "PROMPTS_EXPANSAO", ()) or ())
        if not expansao:
            raise SystemExit("GraphState_full sem PROMPTS_EXPANSAO: o modo 'tres' "
                             "usaria os prompts de expansão do HotpotQA.")
        _PROMPTS_EXPANSAO = expansao
        print(f"[prompts] repositório: prompts.py + {len(expansao)} prompts de expansão")
        return
    # GraphState_full antigo: sobrescreve os globais por fora, como antes.
    if qual == "hotpot":
        aplicar_prompts_hotpot()
        return
    if qual == "eli5":
        from prompts_eli5 import PROMPTS_ELI5, PROMPTS_EXPANSAO_ELI5

        for nome, texto in PROMPTS_ELI5.items():
            if not hasattr(gs, nome):
                raise SystemExit(f"GraphState_full não tem o prompt '{nome}'.")
            setattr(gs, nome, texto)
        _PROMPTS_EXPANSAO = PROMPTS_EXPANSAO_ELI5
        print(f"Prompts substituídos pelos de resposta longa em inglês "
              f"({len(PROMPTS_ELI5)} templates + 3 de expansão).")
        return
    print("[i] Prompts originais do projeto (português, domínio agrícola).")


def aplicar_prompts_hotpot() -> None:
    """
    Substitui os prompts do domínio agrícola pelos de QA multi-hop.

    Os nós de GraphState_full leem PROMPT_* dos globais do módulo em tempo de
    chamada, então sobrescrever os atributos aqui basta — sem editar prompts.py.
    """
    for nome, texto in PROMPTS_HOTPOT.items():
        if not hasattr(gs, nome):
            raise SystemExit(f"GraphState_full não tem o prompt '{nome}'.")
        setattr(gs, nome, texto)
    print(f"Prompts substituídos pelos de HotpotQA ({len(PROMPTS_HOTPOT)} templates).")


# ------------------------------------------------------------------------------
# 1. EXECUÇÃO DO RAG (substitui a classe OllamaModelShifter)
# ------------------------------------------------------------------------------
def _retrieve_threshold_corrigido(
    state: GraphState,
    vectorstore: FAISS,
    threshold: float,
    k_docs: int,
    fetch_k: int,
) -> Dict[str, Any]:
    """
    Versão corrigida de retrieve_docs_similarity_threshold_node.

    No original o limiar é passado como `kwargs={"score_threshold": threshold}`,
    ou seja, vira um argumento chamado literalmente `kwargs` e o FAISS ignora —
    o threshold nunca filtra nada. Aqui o filtro é aplicado de fato, usando a
    função de relevância do vectorstore (distância -> similaridade em [0, 1]),
    mesma semântica do retriever `similarity_score_threshold`.
    """
    print("Retrieving Threshold (corrigido)...\n")
    search_query = state.question
    q_vectors = state.sub_queries_embedded
    all_queries = state.sub_queries_str

    try:
        relevancia = vectorstore._select_relevance_score_fn()
    except Exception:  # índices sem função de relevância definida
        relevancia = None

    num_docs_per_query = max(1, k_docs // max(1, len(q_vectors)))
    aprovados: Dict[str, Document] = {}
    melhor_rel = -float("inf")
    pior_rel = float("inf")
    total_brutos = 0

    for i, q_vector in enumerate(q_vectors):
        brutos = vectorstore.similarity_search_with_score_by_vector(
            embedding=q_vector, k=num_docs_per_query, fetch_k=fetch_k
        )
        total_brutos += len(brutos)
        rels = []
        for doc, score in brutos:
            score_rel = relevancia(score) if relevancia else score
            rels.append(score_rel)
            melhor_rel = max(melhor_rel, score_rel)
            pior_rel = min(pior_rel, score_rel)
            if score_rel >= threshold:
                aprovados.setdefault(doc.page_content, doc)
        faixa = (f"rel {min(rels):.3f}..{max(rels):.3f}" if rels else "sem resultados")
        print(f"  Query {i}: {len(brutos)} brutos ({faixa}) | "
              f"acumulado aprovado: {len(aprovados)} | {str(all_queries[i])[:60]}")

    print(f"  THRESHOLD: {total_brutos} brutos -> {len(aprovados)} aprovados "
          f"(limiar {threshold}; relevância vista {pior_rel:.3f}..{melhor_rel:.3f})")
    if not aprovados:
        print(
            f"  [!] O limiar {threshold} cortou TODOS os documentos — a melhor "
            f"relevância foi {melhor_rel:.3f}. Sem documentos, a resposta sai vazia e "
            f"o F1 fica 0. Rode com --fixar threshold_similarity="
            f"{max(0.0, melhor_rel - 0.05):.2f} (ou menos) para calibrar."
        )

    proc_docs = []
    for doc in aprovados.values():
        titulo = doc.metadata.get("titulo", "Sem título")
        descricao = _internal_extrair_descricao(doc.page_content)
        # Sem formatar_documento (GraphState_full do repositório), usa o mesmo
        # formato das RS2 e RS3 do repositório: rótulos em inglês, como os prompts.
        proc_docs.append(
            Document(
                page_content=(gs.formatar_documento(titulo, descricao)
                              if hasattr(gs, "formatar_documento")
                              else f"Title: {titulo}\n\nDescription: {descricao}"),
                metadata={"source": doc.metadata.get("arquivo_origem", ""), "title": titulo},
            )
        )

    new_history = state.chat_history
    if not new_history or new_history[-1].content != search_query:
        new_history.append(HumanMessage(search_query))

    return {
        "documents": proc_docs,
        "chat_history": new_history,
        "search_method": "similarity_threshold",
    }


def _criar_ollama(opcoes: Dict[str, Any], reasoning: Optional[bool]):
    """
    Cria o OllamaLLM, tentando desligar o modo de raciocínio.

    Modelos que emitem bloco de 'thinking' gastam o orçamento de num_predict
    antes de escrever a resposta — com num_predict pequeno, o texto visível volta
    VAZIO. O próprio GraphState_full passa `reasoning=False` ao ChatOllama do
    grading, o que indica que o gemma4:26b deste ambiente faz isso. Versões
    antigas de langchain-ollama não aceitam o campo, daí o fallback.
    """
    if reasoning is None:
        return OllamaLLM(**opcoes)
    try:
        return OllamaLLM(**opcoes, reasoning=reasoning)
    except Exception:
        print("[i] Esta versão do langchain-ollama não aceita 'reasoning'; "
              "seguindo sem o parâmetro.")
        return OllamaLLM(**opcoes)


_CACHE_EMBEDDER: Dict[str, Any] = {}


def _embedder(modelo: str):
    """
    Embedder cacheado por processo.

    `gerar_sub_queries` constrói um HuggingFaceEmbeddings a cada questão — é o
    'Loading weights: 391/391' que aparece repetido no log. Carregar uma vez
    economiza segundos por questão e vários GB de tráfego de RAM.
    """
    if modelo not in _CACHE_EMBEDDER:
        _CACHE_EMBEDDER[modelo] = HuggingFaceEmbeddings(
            model_name=modelo, model_kwargs={"device": "cpu"}
        )
    return _CACHE_EMBEDDER[modelo]


def _sub_queries_node(
    state: GraphState,
    modelo_embedding: str,
    modo: str,
    prefixo_e5: str = "",
) -> Dict[str, Any]:
    """
    Substitui `gerar_sub_queries` com três modos de recuperação.

    - 'tres'      : pergunta + assunto principal + termos alternativos/sinônimos +
                    tópicos que a resposta deve abordar (padrão).
    - 'projeto'   : pergunta + as 5 meta-descrições originais — é o DEFAULT e
                    reproduz `gerar_sub_queries`, com o embedder cacheado e log das
                    consultas geradas. Note que no HotpotQA isso gasta ~83% do
                    orçamento de k_docs (30 // 6 = 5 docs para a pergunta real) em
                    paráfrases que perderam os nomes próprios; medir isso com
                    --sub-queries pergunta é comparação, não conserto silencioso.
    - 'pergunta'  : só a pergunta crua, que recebe todo o orçamento de k_docs.
                    É a baseline correta para busca por entidade.
    - 'entidades' : pergunta + entidades extraídas + frase do segundo hop, que é
                    o que uma pergunta 'bridge' precisa e a pergunta crua não tem.
    """
    pergunta = state.question
    consultas: List[str] = [pergunta]

    if modo == "tres":
        # assunto principal / termos alternativos / tópicos da resposta
        for prompt in _PROMPTS_EXPANSAO:
            try:
                consultas.append(
                    gs.generate_new_query(
                        prompt=prompt, model_id=state.model_id, original_question=pergunta
                    )
                )
            except Exception as erro:
                print(f"  [!] Sub-query falhou ({erro}); seguindo sem ela.")
    elif modo == "projeto":
        for prompt in (
            gs.PROMPT_QUERY_ASSUNTO,
            gs.PROMPT_QUERY_OBJETIVO,
            gs.PROMPT_QUERY_PONTOS_PRINCIPAIS,
            gs.PROMPT_QUERY_CONTEUDO_RESPOSTA,
            gs.PROMPT_QUERY_INFORMACOES_RELEVANTES_SOBRE,
        ):
            consultas.append(
                gs.generate_new_query(
                    prompt=prompt, model_id=state.model_id, original_question=pergunta
                )
            )
    elif modo == "entidades":
        for prompt in (PROMPT_SUBQUERY_ENTIDADES, PROMPT_SUBQUERY_SEGUNDO_HOP):
            try:
                consultas.append(
                    gs.generate_new_query(
                        prompt=prompt, model_id=state.model_id, original_question=pergunta
                    )
                )
            except Exception as erro:
                print(f"  [!] Sub-query falhou ({erro}); seguindo sem ela.")
    elif modo != "pergunta":
        raise SystemExit(f"Modo de sub-queries desconhecido: {modo}")

    # uma linha por consulta: o gerador às vezes devolve lista ou parágrafo, e o
    # embedder trabalha melhor com o termo de busca isolado
    consultas = [" ".join(c.split())[:300] for c in consultas]

    consultas = [c.strip() for c in consultas if c and c.strip()]
    embedder = _embedder(modelo_embedding)
    vetores = [embedder.embed_query(prefixo_e5 + c) for c in consultas]

    print(f"  SUB-QUERIES ({modo}): {len(consultas)} vetores, "
          f"{max(1, PARAMETROS_BASE['k_docs'] // len(consultas))} docs por vetor")
    for i, c in enumerate(consultas):
        print(f"    [{i}] {c[:110]}")
    return {"sub_queries_embedded": vetores, "sub_queries_str": consultas}


_ESTRATEGIAS = {"similarity_threshold": "RS1", "Similarity": "RS2", "mmr": "RS3"}


def estrategia_final(saida: Dict[str, Any]) -> str:
    """De onde veio a resposta: RS1, RS2, RS3, recusa ou reprovada."""
    if saida.get("recusa"):
        return "recusa"
    if saida.get("reprovada"):
        return "reprovada"
    metodo = saida.get("search_method")
    return _ESTRATEGIAS.get(metodo, str(metodo or "desconhecida"))


def percentil(valores: List[float], q: float) -> Optional[float]:
    """Percentil q (0–1) com interpolação linear, como o padrão do numpy."""
    ordenados = sorted(valores)
    if not ordenados:
        return None
    posicao = (len(ordenados) - 1) * q
    i = int(posicao)
    if i + 1 >= len(ordenados):
        return ordenados[-1]
    return ordenados[i] + (ordenados[i + 1] - ordenados[i]) * (posicao - i)


def resumo_latencia(registros: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mediana e percentil 90 da latência, no total e por estratégia final."""
    def estatisticas(valores: List[float]) -> Dict[str, Any]:
        return {"n": len(valores), "mediana_s": percentil(valores, 0.5),
                "p90_s": percentil(valores, 0.9)}

    com_latencia = [r for r in registros if r.get("latencia_s") is not None]
    por_estrategia: Dict[str, List[float]] = {}
    for r in com_latencia:
        por_estrategia.setdefault(r.get("estrategia_final") or "desconhecida",
                                  []).append(r["latencia_s"])
    return {
        "total": estatisticas([r["latencia_s"] for r in com_latencia]),
        "por_estrategia": {nome: estatisticas(v) for nome, v in sorted(por_estrategia.items())},
    }


_LINHA_TITULO = re.compile(r"\s*(?:Title|Título):[ \t]*(.+)")


def titulo_do_documento(doc: Document) -> Tuple[str, bool]:
    """
    Título da página de um documento entregue ao gerador e se ele veio da
    metadata. Sem 'title' nem 'titulo' na metadata, usa a linha "Title: ..."
    que os nós de recuperação escrevem no início do page_content.
    """
    titulo = doc.metadata.get("title") or doc.metadata.get("titulo")
    if titulo:
        return str(titulo), True
    linha = _LINHA_TITULO.match(doc.page_content or "")
    return (linha.group(1).strip() if linha else ""), False


class ExecutorRAG:
    """Roda o grafo do projeto com um conjunto de hiperparâmetros e o avalia no HotpotQA."""

    def __init__(
        self,
        faiss_path: str,
        emb_switch: int,
        modelo: int = 1,
        metrica: str = "f1",
        dataset: str = "hotpot",
        peso_f1: float = 0.7,
        peso_juiz: float = 0.3,
        repeticoes_juiz: int = 1,
        corrigir_threshold: bool = True,
        repeat_last_n: Optional[int] = None,
        grading: Optional[ConfigGrading] = None,
        review: bool = False,
        timeout_geracao: float = 600.0,
        retentativas_questao: int = 1,
        reasoning: Optional[bool] = False,
        modo_sub_queries: str = "tres",
        prefixo_e5: str = "",
        metrica_por_estagio: Optional[Dict[str, str]] = None,
        bertscore: Optional[Any] = None,
    ):
        self.faiss_path = faiss_path
        self.emb_switch = emb_switch
        self.embedding_model = EMBEDDINGS[emb_switch]
        self.modelo_gerador = MODELO_GERADOR[modelo]
        self.modelo_avaliador = MODELO_AVALIADOR
        self.metrica = metrica
        # Métrica que guia cada estágio. Com --metrica (rodada antiga), todos os
        # estágios usam a mesma.
        self.metrica_por_estagio = metrica_por_estagio or {
            nome: metrica for nome, _ in ESTAGIOS}
        # AvaliadorBERTScore (só ELI5), carregado uma vez e reaproveitado
        self.bertscore = bertscore
        self.dataset = dataset
        self.peso_f1 = peso_f1
        self.peso_juiz = peso_juiz
        self.repeticoes_juiz = repeticoes_juiz
        self.corrigir_threshold = corrigir_threshold
        self.repeat_last_n = repeat_last_n
        self.grading_cfg = grading
        self.review = review
        self.timeout_geracao = timeout_geracao
        self.reasoning = reasoning
        self.retentativas_questao = retentativas_questao
        self.modo_sub_queries = modo_sub_queries
        self.prefixo_e5 = prefixo_e5
        # Um único nó (e um único cache) para toda a rodada: o cache de notas só
        # rende se sobreviver entre questões e entre indivíduos do HPO.
        self.grading_node = (
            GradingParalelo(
                grading,
                obter_prompt=lambda metodo: (
                    gs.PROMPT_GRADER_MMR if metodo == "mmr" else gs.PROMPT_GRADER
                ),
                cache=CacheNotas(grading.cache_path),
            )
            if grading is not None
            else None
        )
        self._registro: Dict[str, Any] = {}
        self._verificar_indice()

    def metrica_do_estagio(self, param_otimizado: Optional[str]) -> str:
        """
        Métrica que vale como `score` agora. `param_otimizado` é o estágio
        (otimizador bayesiano) ou o parâmetro (genético). Fora da busca
        (validação, pool), vale a do último estágio.
        """
        if param_otimizado in self.metrica_por_estagio:
            return self.metrica_por_estagio[param_otimizado]
        estagio = estagio_de(param_otimizado) if param_otimizado else None
        if estagio in self.metrica_por_estagio:
            return self.metrica_por_estagio[estagio]
        return self.metrica_por_estagio[ESTAGIOS[-1][0]]

    # ------------------------------------------------- registro por pergunta --
    def _iniciar_registro(self) -> None:
        self._registro = {"docs_ultima_geracao": None, "revisoes": [], "tempos": {},
                          "caminho": [], "grading": []}

    def _cronometrar(self, nome: str, no, ao_terminar=None):
        """
        Envolve um nó do grafo: soma o tempo e conta as chamadas por nome de nó,
        e anota o nó no caminho da pergunta. `ao_terminar(state, resultado)`
        registra o que o nó devolveu (usado no grading).
        """
        def cronometrado(state):
            inicio = time.perf_counter()
            try:
                resultado = no(state)
            finally:
                soma, chamadas = self._registro["tempos"].get(nome, (0.0, 0))
                self._registro["tempos"][nome] = (soma + time.perf_counter() - inicio,
                                                  chamadas + 1)
                self._registro["caminho"].append(nome)
            if ao_terminar is not None:
                ao_terminar(state, resultado)
            return resultado
        return cronometrado

    def _registrar_grading(self, state, resultado) -> None:
        """Títulos aprovados e nota de cada documento, por estratégia."""
        resultado = resultado or {}
        self._registro["grading"].append({
            "estrategia": state.search_method,
            "aprovados": [titulo_do_documento(d)[0] for d in resultado.get("documents") or []],
            "notas": [{"titulo": titulo_do_documento(d)[0], "nota": nota}
                      for d, nota in resultado.get("docs_avaliados") or []],
        })

    def _no_geracao(self, no):
        """Guarda os documentos que o gerador recebeu (o T da resposta reprovada)."""
        def gerar(state):
            self._registro["docs_ultima_geracao"] = list(state.documents or [])
            return no(state)
        return gerar

    def _aresta_review(self, aresta):
        """Guarda o resultado de cada revisão: 'sim' aprova, o resto reprova."""
        def decidir(state):
            rota = aresta(state)
            self._registro["revisoes"].append({
                "estrategia": state.search_method,
                "nota_cu": state.nota_cu,
                "nota_ar": state.nota_ar,
                "aprovada": rota == "sim",
            })
            return rota
        return decidir

    # ---------------------------------------------------------------- infra --
    def cobertura_do_indice(self, itens: List[Dict]) -> None:
        """
        Confere se as questões avaliadas têm seus parágrafos no índice.

        O índice cobre um POOL de questões. Se o pool do HPO foi sorteado com
        outra semente, outro tamanho ou outra estratificação, parte das questões
        fica de fora e os parágrafos-ouro dela simplesmente não existem no
        índice — o recall vira zero e o F1 despenca por um motivo que não é
        hiperparâmetro nenhum.
        """
        caminho = os.path.join(self.faiss_path, "manifesto.json")
        if not os.path.exists(caminho):
            print("[i] Índice sem manifesto.json; não dá para conferir a cobertura.")
            return
        with open(caminho, "r", encoding="utf-8") as f:
            info = json.load(f)
        ids_indice = set(info.get("ids_questoes") or [])
        if not ids_indice:
            return

        ids_itens = [i["id"] for i in itens]
        dentro = sum(1 for i in ids_itens if i in ids_indice)
        fracao = dentro / len(ids_itens) if ids_itens else 0.0
        print(f"[i] Cobertura do índice: {dentro}/{len(ids_itens)} questões "
              f"({fracao:.0%}) têm seus parágrafos indexados.")
        if fracao < 0.99:
            print(
                "[!] Parte das questões NÃO está coberta pelo índice: os parágrafos "
                "de apoio delas não existem no FAISS, então o recall do ouro e o F1 "
                "serão baixos por construção.\n"
                f"    Índice: pool={info.get('pool_questoes')}, seed={info.get('seed')}, "
                f"estratificar_nivel={info.get('estratificar_nivel')}.\n"
                "    Reconstrua o índice com os MESMOS --seed e --estratificar-nivel "
                "do HPO e com --pool >= o pool da busca."
            )

    def _verificar_indice(self) -> None:
        manifesto = os.path.join(self.faiss_path, "manifesto.json")
        if not os.path.exists(manifesto):
            return
        with open(manifesto, "r", encoding="utf-8") as f:
            info = json.load(f)
        if info.get("embedding_model") != self.embedding_model:
            raise SystemExit(
                f"O índice '{self.faiss_path}' foi construído com "
                f"{info.get('embedding_model')}, mas --emb {self.emb_switch} usa "
                f"{self.embedding_model}. Reconstrua com build_faiss_hotpot.py."
            )
        print(
            f"Índice HotpotQA: {info.get('n_documentos')} parágrafos, "
            f"pool de {info.get('pool_questoes')} questões, seed {info.get('seed')}."
        )

    def vectorstore(self) -> FAISS:
        """Carrega o índice FAISS uma única vez por processo."""
        if self.faiss_path not in _CACHE_VECTORSTORE:
            print(f"Carregando FAISS '{self.faiss_path}' com {self.embedding_model}...")
            embedder = HuggingFaceEmbeddings(
                model_name=self.embedding_model, model_kwargs={"device": "cpu"}
            )
            _CACHE_VECTORSTORE[self.faiss_path] = FAISS.load_local(
                self.faiss_path,
                embeddings=embedder,
                allow_dangerous_deserialization=True,
            )
        return _CACHE_VECTORSTORE[self.faiss_path]

    def instalar_llm(self, params: Dict[str, Any]) -> None:
        """
        Injeta um OllamaLLM parametrizado no cache de GraphState_full.

        get_model_from_cache_* só constrói o modelo se o id ainda não estiver em
        `_model_cache`; sobrescrevendo a entrada, todos os nós do grafo (geração,
        sub-queries, fallback) passam a usar os hiperparâmetros do indivíduo,
        sem precisar editar GraphState_full.py.

        `repeat_last_n` só é enviado quando explicitamente pedido: o -1 usado em
        get_model_from_cache_gemma é aceito pelo Ollama nativo, mas alguns
        servidores compatíveis recusam com
        "Field 'repeat_last_n': Value must be between 0 <= value <= ...".
        """
        opcoes: Dict[str, Any] = dict(
            model=self.modelo_gerador,
            temperature=float(params["temperature"]),
            top_k=int(params["top_k"]),
            top_p=float(params["top_p"]),
            num_ctx=int(params["num_ctx"]),
            repeat_penalty=float(params["repeat_penalty"]),
            num_predict=int(params["num_predict"]),
            keep_alive=-1,
            verbose=False,
            client_kwargs={"timeout": httpx.Timeout(self.timeout_geracao)},
        )
        if self.repeat_last_n is not None:
            opcoes["repeat_last_n"] = int(self.repeat_last_n)
        gs._model_cache[self.modelo_gerador] = _criar_ollama(opcoes, self.reasoning)

    def verificar_llm(self, timeout: float = 300.0, num_ctx: Optional[int] = None) -> None:
        """
        Chamada de fumaça antes de gastar avaliações.

        Usa instância própria com `num_predict` curto: o objetivo é saber se o
        servidor aceita os parâmetros, não gerar texto. O `num_ctx` é o mesmo do
        gerador de propósito — assim esta chamada já deixa o runner carregado com
        o contexto certo, e o custo do carregamento do modelo (minutos, para um
        26B) acontece aqui, medido e explicado, em vez de dentro da primeira
        questão.
        """
        import httpx as _httpx

        opcoes: Dict[str, Any] = dict(
            model=self.modelo_gerador,
            temperature=0.0,
            num_ctx=int(num_ctx or PARAMETROS_BASE["num_ctx"]),
            num_predict=128,   # espaço para um eventual bloco de raciocínio
            keep_alive=-1,
            verbose=False,
            client_kwargs={"timeout": _httpx.Timeout(timeout)},
        )
        if self.repeat_last_n is not None:
            opcoes["repeat_last_n"] = int(self.repeat_last_n)

        print(f"[i] Testando '{self.modelo_gerador}' (num_ctx={opcoes['num_ctx']}, "
              f"num_predict={opcoes['num_predict']}, reasoning={self.reasoning}, "
              f"timeout={timeout:.0f}s). "
              "Na primeira chamada isto inclui carregar o modelo na VRAM.")
        inicio = time.perf_counter()
        try:
            resposta = _criar_ollama(opcoes, self.reasoning).invoke(
                "Reply with the single word: ok"
            )
        except Exception as erro:
            decorrido = time.perf_counter() - inicio
            texto = str(erro) or erro.__class__.__name__
            if "timed out" in texto.lower() or "timeout" in texto.lower():
                raise SystemExit(
                    f"Tempo esgotado ({decorrido:.0f}s) só para carregar/responder com "
                    f"'{self.modelo_gerador}'.\n"
                    "Causas prováveis:\n"
                    "  * o modelo está sendo carregado do disco com outro num_ctx — o "
                    "Ollama troca de runner quando num_ctx muda, e um 26B leva minutos;\n"
                    "  * o servidor está ocupado com outra requisição (o llama-server "
                    "deste ambiente sobe com -np 1, ou seja, atende uma por vez);\n"
                    "  * VRAM insuficiente para o num_ctx pedido.\n"
                    "O que fazer:\n"
                    f"  1. aqueça o modelo antes: curl -s http://localhost:11434/api/generate "
                    f"-d '{{\"model\":\"{self.modelo_gerador}\",\"prompt\":\"ok\","
                    f"\"options\":{{\"num_ctx\":{opcoes['num_ctx']}}},\"keep_alive\":-1}}' "
                    ">/dev/null\n"
                    "  2. confira 'ollama ps' e se há outra execução do HPO rodando;\n"
                    "  3. suba --timeout-verificacao, ou pule com --sem-verificacao-llm."
                )
            raise SystemExit(
                f"O modelo '{self.modelo_gerador}' recusou a chamada de teste após "
                f"{decorrido:.0f}s:\n  {texto}\n\n"
                "Se a mensagem citar 'repeat_last_n', rode com --repeat-last-n 64 "
                "(ou 0) e corrija também o valor -1 em get_model_from_cache_gemma "
                "de GraphState_full.py, que afeta os nós de grading e review."
            )

        decorrido = time.perf_counter() - inicio
        if not (resposta or "").strip():
            # Segunda tentativa com orçamento folgado: se o modelo escreve um
            # bloco de raciocínio antes da resposta, 128 tokens podem não sobrar.
            print("[!] Resposta vazia; repetindo com num_predict=512 para descartar "
                  "consumo por bloco de raciocínio...")
            opcoes["num_predict"] = 512
            try:
                resposta = _criar_ollama(opcoes, self.reasoning).invoke(
                    "Reply with the single word: ok"
                )
            except Exception as erro:
                raise SystemExit(f"Falhou na segunda tentativa: {erro}")
            if not (resposta or "").strip():
                raise SystemExit(
                    f"O modelo '{self.modelo_gerador}' respondeu VAZIO mesmo com "
                    "num_predict=512, estando carregado.\n"
                    "Hipóteses, em ordem:\n"
                    "  * o modelo emite bloco de raciocínio e o cliente o descarta: "
                    "rode com --reasoning on (mantém o texto) ou --reasoning off;\n"
                    "  * template de chat incompatível com a API de completion "
                    "(/api/generate): o servidor subiu com --chat-template chatml, e "
                    "modelos assim às vezes só respondem via /api/chat;\n"
                    "  * o gateway à frente do Ollama está devolvendo corpo vazio.\n"
                    "Teste direto para decidir:\n"
                    f"  curl -s http://localhost:11434/api/generate -d "
                    f"'{{\"model\":\"{self.modelo_gerador}\",\"prompt\":\"Reply with "
                    f"the single word: ok\",\"stream\":false}}' | head -c 400"
                )
            print(f"[i] Com num_predict=512 respondeu: {resposta.strip()[:60]!r} — "
                  "o modelo gasta tokens antes da resposta. Considere --reasoning off "
                  "e num_predict folgado na geração.")
        print(f"[i] Modelo respondeu em {decorrido:.0f}s: {resposta.strip()[:60]!r}")
        if decorrido > 60:
            print(f"    ({decorrido:.0f}s para 16 tokens indica carregamento do modelo "
                  "ou servidor ocupado; as questões seguintes devem ser mais rápidas "
                  "porque keep_alive=-1 mantém o runner vivo.)")

    def construir_grafo(self, params: Dict[str, Any]):
        """Mesma topologia ativa de _constroeGrafo, com k/fetch_k/threshold/lambda variáveis."""
        # O corte de aprovação é hiperparâmetro: muda por avaliação. O nó (e o cache
        # de notas) continua o mesmo — o cache guarda NOTAS, não decisões, então
        # trocar o corte reaproveita todas as notas já calculadas.
        if self.grading_node is not None and "grading_aprovacao" in params:
            self.grading_node.cfg.aprovacao = float(params["grading_aprovacao"])
        store = self.vectorstore()
        emb = self.embedding_model

        no_sim = partial(
            retrieve_docs_similarity_node,
            vectorstore=store,
            k_docs=int(params["k_docs"]),
            fetch_k=int(params["fetch_k"]),
        )
        if self.corrigir_threshold:
            no_threshold = partial(
                _retrieve_threshold_corrigido,
                vectorstore=store,
                threshold=float(params["threshold_similarity"]),
                k_docs=int(params["k_docs"]),
                fetch_k=int(params["fetch_k"]),
            )
        else:
            no_threshold = partial(
                retrieve_docs_similarity_threshold_node,
                vectorstore=store,
                k_docs=int(params["k_docs"]),
                threshold=float(params["threshold_similarity"]),
                fetch_k=int(params["fetch_k"]),
            )
        no_mmr = partial(
            retrieve_docs_mmr_node,
            vectorstore=store,
            k_docs=int(params["k_docs"]),
            fetch_k=int(params["fetch_k"]),
            lambda_mult=float(params["lambda_mult"]),
        )
        no_grading = (
            self.grading_node.node
            if self.grading_node is not None
            else partial(grading_node, EMBEDDING_MODEL=emb)
        )
        if self.modo_sub_queries == "projeto_original":
            # a função do próprio projeto, sem reimplementação nenhuma
            no_subqueries = partial(gerar_sub_queries, EMBEDDING_MODEL=emb)
        else:
            no_subqueries = partial(
                _sub_queries_node,
                modelo_embedding=emb,
                modo=self.modo_sub_queries,
                prefixo_e5=self.prefixo_e5,
            )

        wf = StateGraph(GraphState)

        def adicionar(nome, no, ao_terminar=None, **opcoes):
            # todo nó passa pelo cronômetro: tempo e chamadas por nó, e o caminho
            wf.add_node(nome, self._cronometrar(nome, no, ao_terminar), **opcoes)

        adicionar("get_model", create_model_node)
        adicionar("retrieve_docs_sim", no_sim)
        adicionar("retrieve_docs_threshold", no_threshold)
        adicionar("retrieve_docs_mmr", no_mmr)
        adicionar("grading", no_grading, self._registrar_grading)
        adicionar("reset_answer_field", reset_answer)
        adicionar("gen_response_fault", gen_answer_fault)
        adicionar("gen_subqueries", no_subqueries)
        adicionar("gen_resp_without_hist", self._no_geracao(generate_answer_without_history),
                  defer=True)
        adicionar("choice_gen", gen_choice_state, defer=True)

        wf.add_edge(START, "get_model")
        wf.add_edge("get_model", "reset_answer_field")
        wf.add_edge("reset_answer_field", "gen_subqueries")
        wf.add_edge("gen_subqueries", "retrieve_docs_threshold")
        wf.add_edge("retrieve_docs_threshold", "grading")
        wf.add_edge("grading", "choice_gen")
        wf.add_conditional_edges(
            "choice_gen",
            generate_choice,
            {
                "gen_fault": "gen_response_fault",
                "gen_wout_hist": "gen_resp_without_hist",
                "mmr": "retrieve_docs_mmr",
                "similarity": "retrieve_docs_sim",
                "generate": "gen_resp_without_hist",
                "end": END,
            },
        )
        wf.add_edge("retrieve_docs_mmr", "grading")
        wf.add_edge("retrieve_docs_sim", "grading")
        if self.review:
            # O cálculo das notas fica no nó (grava nota_cu e nota_ar no estado);
            # a aresta só decide a partir delas, com a mesma regra de antes.
            adicionar("review", partial(review_notas_node, EMBEDDING_MODEL=emb))
            wf.add_edge("gen_resp_without_hist", "review")
            wf.add_conditional_edges(
                "review",
                self._aresta_review(decidir_review),
                {
                    "não": "gen_response_fault",
                    "MMR": "retrieve_docs_mmr",
                    "Similarity": "retrieve_docs_sim",
                    "sim": END,
                },
            )
        else:
            # Review desligado por default no HotpotQA: o review usa RAGAS
            # ResponseRelevancy com corte 0.9, e essa métrica gera perguntas a
            # partir da resposta — sobre um span de uma palavra ("yes", "1972")
            # ela dá perto de zero, então o review reprova respostas CORRETAS e
            # o grafo cai em gen_response_fault, zerando o F1.
            wf.add_edge("gen_resp_without_hist", END)
        wf.add_edge("gen_response_fault", END)

        return wf.compile(checkpointer=MemorySaver())

    # ----------------------------------------------------------- inferência --
    def responder(self, app, pergunta: str) -> Dict[str, Any]:
        """Equivalente à função `search` de model_for_tests_full, sem os prints de fonte."""
        # Latência: da pergunta entrar no pipeline até a resposta sair, sem as
        # métricas (calculadas depois, em avaliar).
        inicio = time.perf_counter()
        config = {
            "configurable": {"thread_id": str(uuid.uuid4())},
            "recursion_limit": 100,
        }
        self._iniciar_registro()
        estado = app.invoke(
            {"question": pergunta, "model_id": self.modelo_gerador}, config
        )
        latencia_s = time.perf_counter() - inicio
        resposta = estado.get("answer", "") or ""
        docs = estado.get("documents", []) or []

        recusa = bool(estado.get("recusa"))
        # Mantido por compatibilidade com os logs antigos. Antes era inferido
        # ("resposta sem documentos"); agora vem da marca de recusa do grafo.
        veio_de_falha = recusa
        # Reprovada pelo resultado observado da última revisão (reprovou e não
        # houve recusa). Cobre o ramo else de gen_answer_fault e a saída direta
        # para END que o grafo do repositório tem: a revisão reprova na RS1 ou
        # RS2, a RS3 não aprova nenhum documento e a resposta reprovada sai sem
        # passar por gen_answer_fault, com documents=[].
        revisoes = self._registro.get("revisoes") or []
        reprovada = bool(estado.get("reprovada")) or (
            bool(revisoes) and not revisoes[-1]["aprovada"] and not recusa)
        # T: documentos entregues ao gerador. Na resposta reprovada, os da
        # última chamada ao gerador, que são os que produziram a resposta.
        if recusa:
            docs_entregues = []
        elif reprovada:
            docs_entregues = self._registro.get("docs_ultima_geracao") or []
        else:
            docs_entregues = docs

        # Documento sem título na metadata (a RS3 do repositório não gravava)
        # zeraria o recall dele; o título sai do texto e a contagem fica no log.
        titulos: List[str] = []
        docs_sem_titulo = 0
        for d in docs_entregues:
            titulo, da_metadata = titulo_do_documento(d)
            titulos.append(titulo)
            docs_sem_titulo += 0 if da_metadata else 1
        saida = {
            "answer": resposta,
            "search_method": estado.get("search_method"),
            "n_docs": len(docs),
            "n_docs_entregues": len(docs_entregues),
            "veio_de_falha": veio_de_falha,
            "recusa": recusa,
            "reprovada": reprovada,
            "titulos": titulos,
            "docs_sem_titulo": docs_sem_titulo,
            "latencia_s": latencia_s,
            "tempos_nos": {nome: {"soma_s": soma, "chamadas": chamadas}
                           for nome, (soma, chamadas) in self._registro["tempos"].items()},
            "caminho": list(self._registro["caminho"]),
            "aprovados_por_estrategia": [
                {"estrategia": g["estrategia"], "titulos": g["aprovados"]}
                for g in self._registro["grading"]],
            "notas_avaliador": [
                {"estrategia": g["estrategia"], "documentos": g["notas"]}
                for g in self._registro["grading"]],
            "nota_cu": estado.get("nota_cu"),
            "nota_ar": estado.get("nota_ar"),
            "revisoes": revisoes,
        }
        saida["estrategia_final"] = estrategia_final(saida)
        return saida

    # ------------------------------------------------------------ avaliação --
    def nota_juiz(self, pergunta: str, resposta: str, ground_truth: str) -> float:
        """
        LLM-as-a-judge com o avaliador do projeto (qwen3.5:9b).

        Complementa EM/F1: aceita paráfrase e resposta verbosa que o F1 de tokens
        penalizaria. Mantém a disciplina de VRAM de GraphState_full — descarrega
        o gerador antes de subir o avaliador e devolve a VRAM ao final.
        """
        if not resposta.strip():
            return 0.0
        if verificar_se_modelo_esta_ativo(self.modelo_gerador):
            descarregar_modelo_ollama(self.modelo_gerador)

        prompt = (
            "Act as a rigorous academic evaluator of QA systems.\n"
            "Judge semantic and factual equivalence. Do not penalize paraphrase, "
            "but require the correct facts.\n"
            f"Question: {pergunta}\nGround Truth: {ground_truth}\n"
            f"Generated Answer: {resposta}\n\n"
            "Return ONLY a float number from 0.0 to 1.0."
        )
        payload = {
            "model": self.modelo_avaliador,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 1,
                "num_ctx": 8192,
                "num_predict": 16,
            },
            "keep_alive": -1,
        }

        notas: List[float] = []
        for _ in range(max(1, self.repeticoes_juiz)):
            try:
                bruto = (
                    requests.post(
                        f"{OLLAMA_HOST}/api/generate", json=payload, timeout=900
                    )
                    .json()
                    .get("response", "")
                )
            except requests.exceptions.RequestException as erro:
                print(f"[-] Falha ao chamar o avaliador: {erro}")
                continue
            texto = gs._internal_extract_resposta_gemma_2(bruto)
            try:
                nota = float(texto)
            except (TypeError, ValueError):
                continue
            if nota > 1.0:  # modelo respondeu em escala 0-10
                nota /= 10.0
            notas.append(max(0.0, min(nota, 1.0)))

        descarregar_modelo_ollama(self.modelo_avaliador)
        return statistics.fmean(notas) if notas else 0.0

    def avaliar(
        self, pergunta: str, resposta: str, ground_truth: str,
        item: Optional[Dict[str, Any]] = None, recuperados: Optional[List[str]] = None,
        recusa: bool = False,
    ) -> Tuple[float, Dict[str, Any]]:
        if self.dataset == "eli5":
            # Protocolo do KILT: ROUGE-L e F1, máximo sobre as referências;
            # R-precision e KILT-RL sobre as páginas recuperadas. Mais precisão,
            # recall e F1 do contexto entregue ao gerador. O BERTScore vem
            # depois, por lote, em criar_funcao_objetivo; o score também.
            from metricas_contexto import metricas_contexto
            from metricas_eli5 import avaliar_eli5

            referencias = (item or {}).get("answers") or [ground_truth]
            detalhe = avaliar_eli5(
                resposta, referencias, self.metrica or "rougel",
                recuperados=recuperados or [],
                conjuntos_ouro=(item or {}).get("gold_sets") or [],
                recusa=recusa,
            )
            detalhe.update(metricas_contexto(
                recuperados or [], (item or {}).get("supporting_titles") or [], recusa))
            return float(detalhe["score"]), detalhe

        detalhe: Dict[str, Any] = avaliar_hotpot(resposta, ground_truth)
        if self.metrica in ("juiz", "hibrido"):
            detalhe["juiz"] = self.nota_juiz(pergunta, resposta, ground_truth)

        if self.metrica == "f1":
            score = detalhe["f1"]
        elif self.metrica == "em":
            score = detalhe["em"]
        elif self.metrica == "juiz":
            score = detalhe["juiz"]
        else:  # híbrido: F1 do HotpotQA + juiz semântico
            total = self.peso_f1 + self.peso_juiz
            score = (self.peso_f1 * detalhe["f1"] + self.peso_juiz * detalhe["juiz"]) / total
        detalhe["score"] = score
        return score, detalhe


# ------------------------------------------------------------------------------
# 2. FUNÇÃO OBJETIVO
# ------------------------------------------------------------------------------
def _n_bertscore_negativo(registros: List[Dict[str, Any]]) -> int:
    """Quantas respostas tiveram BERTScore bruto abaixo de 0."""
    return sum(1 for r in registros if (r.get("bertscore_bruto") or 0.0) < 0.0)


def _media_e_erro(valores: List[float]) -> Tuple[float, float]:
    """Média e erro padrão da média (desvio populacional / raiz de n)."""
    if not valores:
        return 0.0, 0.0
    media = statistics.fmean(valores)
    desvio = statistics.pstdev(valores) if len(valores) > 1 else 0.0
    return media, desvio / (len(valores) ** 0.5)


def criar_funcao_objetivo(
    executor: ExecutorRAG,
    amostra: List[Dict],
    caminho_jsonl: Optional[str] = None,
    rotulo: str = "hpo",
    contexto: Optional[Dict[str, Any]] = None,
    abortar_se_tudo_falhar: bool = True,
    cache_limpo_por_pergunta: bool = False,
):
    """
    Devolve uma função objetivo(params) -> (score, resumo), com log por pergunta.

    `cache_limpo_por_pergunta` (validação): o cache de notas do grader começa
    vazio a cada pergunta e não lê nem grava o disco. Dentro da pergunta ele
    continua valendo, porque isso faz parte do pipeline. Sem isso, a latência
    medida sairia menor que a real.

    `contexto` é um dicionário mutável que o otimizador atualiza com o parâmetro
    e a geração correntes; esses campos entram no JSONL e são o que permite ao
    plot_hpo.py reconstruir a varredura de cada hiperparâmetro sem adivinhação.

    No ELI5, o `score` de cada pergunta é a métrica do estágio corrente
    (executor.metrica_do_estagio). Todas as métricas continuam calculadas e
    gravadas por pergunta e em média; resumo["metricas"] traz média e erro
    padrão de cada uma, o que deixa o otimizador reaproveitar uma avaliação
    num estágio que é julgado por outra métrica.
    """
    from metricas_eli5 import METRICA_PARA_CHAVE, limpar_resposta

    def objetivo(params_propostos: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        inicio = time.perf_counter()
        # grading_aprovacao vale no degrau mais próximo; os dois valores vão ao log
        params = params_efetivos(params_propostos)
        executor.instalar_llm(params)
        app = executor.construir_grafo(params)
        eli5 = getattr(executor, "dataset", "hotpot") == "eli5"
        metrica = (executor.metrica_do_estagio((contexto or {}).get("param_otimizado"))
                   if eli5 else executor.metrica)

        erros: List[str] = []
        registros: List[Dict[str, Any]] = []
        # para o BERTScore, calculado por lote no fim
        respostas: List[str] = []
        referencias: List[List[str]] = []
        zerar: List[bool] = []
        grading = getattr(executor, "grading_node", None)
        cache_da_busca = grading.cache if grading is not None else None

        for item in amostra:
            tentativas = max(1, 1 + getattr(executor, "retentativas_questao", 0))
            score, detalhe, saida = 0.0, {}, {}
            for tentativa in range(1, tentativas + 1):
                inicio_questao = time.perf_counter()
                if cache_limpo_por_pergunta and grading is not None:
                    grading.cache = CacheNotas(None)   # vazio e só em memória
                try:
                    saida = executor.responder(app, item["question"])
                    score, detalhe = executor.avaliar(
                        item["question"], saida.get("answer", ""), item["answer"],
                        item=item, recuperados=saida.get("titulos") or [],
                        recusa=bool(saida.get("recusa")),
                    )
                    break
                except Exception as erro:
                    decorrido = time.perf_counter() - inicio_questao
                    texto = str(erro) or erro.__class__.__name__
                    print(f"[-] Erro na questão {item['id']} após {decorrido:.0f}s "
                          f"(tentativa {tentativa}/{tentativas}): {texto}")
                    if "timed out" in texto.lower() or "timeout" in texto.lower():
                        print("    Timeout numa chamada ao Ollama. Causas comuns: "
                              "--grading-workers > 1 com OLLAMA_NUM_PARALLEL=1 no "
                              "servidor (as requisições enfileiram e a espera conta no "
                              "timeout), contexto grande demais (k_docs x chunk), ou "
                              "recarregamento do modelo. Ajuste --timeout-geracao / "
                              "--grading-timeout ou reduza --grading-workers.")
                    if tentativa == tentativas:
                        score, detalhe, saida = 0.0, {"erro": texto, "em": 0.0, "f1": 0.0}, {}
                        erros.append(texto)

            # Recall do ouro: o HotpotQA diz quais parágrafos contêm a resposta
            # (supporting_facts). Sem esta medida não se sabe se o F1 baixo é
            # recuperação que não trouxe o documento certo ou geração que tinha
            # o documento e errou a resposta.
            ouro = set(item.get("supporting_titles") or [])
            recuperados = set(saida.get("titulos") or [])
            if ouro:
                encontrados = len(ouro & recuperados)
                detalhe["recall_ouro"] = encontrados / len(ouro)
                detalhe["ouro_encontrado"] = f"{encontrados}/{len(ouro)}"

            recusa = bool(saida.get("recusa"))
            registro = {
                "id": item["id"],
                "type": item["type"],
                "level": item["level"],
                "gold": item["answer"],
                "veio_de_falha": saida.get("veio_de_falha"),
                "recusa": recusa,
                "reprovada": bool(saida.get("reprovada")),
                "search_method": saida.get("search_method"),
                "n_docs": saida.get("n_docs"),
                "n_docs_entregues": saida.get("n_docs_entregues"),
                "docs_sem_titulo": saida.get("docs_sem_titulo"),
                "estrategia_final": saida.get("estrategia_final"),
                "latencia_s": saida.get("latencia_s"),
                "tempos_nos": saida.get("tempos_nos"),
                "caminho": saida.get("caminho"),
                "resposta": saida.get("answer"),
                "aprovados_por_estrategia": saida.get("aprovados_por_estrategia"),
                "notas_avaliador": saida.get("notas_avaliador"),
                "nota_cu": saida.get("nota_cu"),
                "nota_ar": saida.get("nota_ar"),
                "revisoes": saida.get("revisoes"),
                **detalhe,
            }
            if not eli5:
                registro["score"] = score
            registros.append(registro)
            respostas.append(limpar_resposta(saida.get("answer", "")))
            referencias.append(list(item.get("answers") or [item["answer"]]))
            zerar.append(recusa or "erro" in detalhe)

            marcas = (f"{' [RECUSA]' if recusa else ''}"
                      f"{' [REPROVADA]' if saida.get('reprovada') else ''}")
            print(
                (f"    {item['id']} [{item['type']}] "
                 f"pred='{detalhe.get('resposta_curta', '')[:90]}' "
                 f"rougeL={detalhe.get('rouge_l', 0):.3f} f1={detalhe.get('f1', 0):.3f} "
                 f"f1ctx={detalhe.get('f1_contexto', 0):.3f} "
                 f"palavras={detalhe.get('n_palavras', 0)} "
                 f"rprec={detalhe.get('r_precision') if detalhe.get('r_precision') is not None else '-'} "
                 if eli5 else
                 f"    {item['id']} [{item['type']}] gold='{item['answer']}' "
                 f"pred='{detalhe.get('resposta_curta', '')}' "
                 f"em={detalhe.get('em', 0):.0f} f1={detalhe.get('f1', 0):.3f} "
                 f"f1_completo={detalhe.get('f1_completo', 0):.3f} ")
                +
                f"ouro={detalhe.get('ouro_encontrado', '?')} "
                f"docs={saida.get('n_docs')} via={saida.get('search_method')}{marcas}"
                f"{' [FALLBACK]' if saida.get('veio_de_falha') else ''}"
                + ("" if eli5 else f" score={score:.4f}")
            )
            # F1 zero sem a resposta crua é indepurável: mostra o que o modelo
            # devolveu, para separar "sem documentos" de "formato errado".
            if detalhe.get("f1", 0) == 0.0 and not detalhe.get("erro"):
                bruta = (saida.get("answer") or "").replace("\n", " | ")
                print(f"      resposta crua: {bruta[:240]!r}"
                      if bruta.strip() else "      resposta crua: VAZIA")

        if grading is not None:
            grading.cache = cache_da_busca   # devolve o cache da rodada

        # Falha total quase sempre é configuração (modelo recusando um parâmetro,
        # Ollama fora do ar, índice incompatível) — não faz sentido queimar as
        # demais avaliações produzindo zeros.
        if erros and len(erros) == len(amostra):
            print(f"\n[-] TODAS as {len(amostra)} questões falharam. Primeiro erro:\n    {erros[0]}")
            if abortar_se_tudo_falhar:
                raise SystemExit(
                    "Abortando: nada foi gerado, então o score 0.0 não mede "
                    "hiperparâmetro nenhum. Corrija o erro acima e rode de novo "
                    "(use --continuar-com-erros para ignorar esta checagem)."
                )

        bertscore = getattr(executor, "bertscore", None) if eli5 else None
        if bertscore is not None:
            inicio_bs = time.perf_counter()
            for registro, nota in zip(registros, bertscore.pontuar(respostas, referencias, zerar)):
                registro.update(nota)
            print(f"    BERTScore de {len(registros)} perguntas em "
                  f"{time.perf_counter() - inicio_bs:.0f}s | truncadas: "
                  f"{sum(r['bertscore_truncado_resposta'] for r in registros)} respostas, "
                  f"{sum(r['bertscore_truncado_referencia'] for r in registros)} perguntas "
                  "com referência acima do limite | negativas (piso 0 na métrica): "
                  f"{_n_bertscore_negativo(registros)}")

        # Score de cada pergunta: a métrica do estágio corrente.
        if eli5:
            chave = METRICA_PARA_CHAVE[metrica]
            for registro in registros:
                valor = registro.get(chave)
                registro["score"] = float(valor) if valor is not None else 0.0
        scores = [registro["score"] for registro in registros]

        media, erro_padrao = _media_e_erro(scores)
        desvio = statistics.pstdev(scores) if len(scores) > 1 else 0.0
        # erro padrão da média: é a régua para saber se uma diferença entre
        # indivíduos significa alguma coisa ou é ruído de amostragem

        # média e erro padrão de cada métrica selecionável, com o mesmo critério
        # do score (pergunta sem valor conta 0)
        metricas: Dict[str, Dict[str, float]] = {}
        nomes = METRICA_PARA_CHAVE if eli5 else {metrica: "score"}
        for nome, chave in nomes.items():
            valores = [float(r[chave]) if r.get(chave) is not None else 0.0 for r in registros]
            m, ep = _media_e_erro(valores)
            metricas[nome] = {"media": m, "erro_padrao": ep}

        extras: Dict[str, List[float]] = {}
        for registro in registros:
            for chave in ("rouge_l", "r_precision", "kilt_rl", "kilt_f1", "n_palavras",
                          "bertscore", "bertscore_bruto", "precisao_contexto",
                          "recall_contexto", "f1_contexto"):
                if registro.get(chave) is not None:
                    extras.setdefault(chave, []).append(float(registro[chave]))

        resumo = {
            "rotulo": rotulo,
            "param_otimizado": (contexto or {}).get("param_otimizado"),
            "geracao": (contexto or {}).get("geracao"),
            "configuracao": (contexto or {}).get("configuracao"),
            "grading_aprovacao_proposto": params_propostos.get("grading_aprovacao"),
            "grading_aprovacao_efetivo": params.get("grading_aprovacao"),
            "metrica_score": metrica,
            "score_medio": media,
            "desvio": desvio,
            "erro_padrao": erro_padrao,
            "em_medio": statistics.fmean([r.get("em", 0.0) for r in registros]) if registros else 0.0,
            "f1_medio": statistics.fmean([r.get("f1", 0.0) for r in registros]) if registros else 0.0,
            "n_erros": len(erros),
            "n_recusas": sum(1 for r in registros if r["recusa"]),
            "n_reprovadas": sum(1 for r in registros if r["reprovada"]),
            # respostas com BERTScore negativo, que o piso 0 levou a 0 na métrica
            "n_bertscore_negativo": _n_bertscore_negativo(registros) if bertscore is not None else None,
            "recall_ouro_medio": (statistics.fmean([r.get("recall_ouro", 0.0) for r in registros])
                                  if registros else 0.0),
            **{f"{k}_medio": statistics.fmean(v) for k, v in extras.items() if v},
            "metricas": metricas,
            "latencia": resumo_latencia(registros),
            "cache_limpo_por_pergunta": cache_limpo_por_pergunta,
            "bertscore_config": bertscore.info() if bertscore is not None else None,
            "duracao_s": time.perf_counter() - inicio,
            "perguntas": registros,
        }

        if caminho_jsonl:
            with open(caminho_jsonl, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"timestamp": time.time(), "params": params, **resumo},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        print(
            (f"    -> score[{metrica}]={media:.4f} "
             f"| F1ctx={resumo.get('f1_contexto_medio', 0):.4f} "
             f"| BERTScore={resumo.get('bertscore_medio', 0):.4f} "
             f"| ROUGE-L={resumo.get('rouge_l_medio', 0):.4f} "
             f"| F1={resumo['f1_medio']:.4f} "
             f"| R-prec={resumo.get('r_precision_medio', 0):.3f} "
             f"| KILT-RL={resumo.get('kilt_rl_medio', 0):.4f} "
             f"| palavras={resumo.get('n_palavras_medio', 0):.0f} "
             f"| recusas={resumo['n_recusas']} reprovadas={resumo['n_reprovadas']} "
             if eli5 else
             f"    -> score={media:.4f} | EM={resumo['em_medio']:.4f} "
             f"| F1={resumo['f1_medio']:.4f} ")
            +
            f"| recall do ouro={resumo['recall_ouro_medio']:.4f} "
            f"| erro padrão={erro_padrao:.4f} em {resumo['duracao_s']/60:.1f} min"
        )
        latencia = resumo["latencia"]["total"]
        if latencia["n"]:
            print(f"    -> latência por pergunta: mediana {latencia['mediana_s']:.0f}s, "
                  f"p90 {latencia['p90_s']:.0f}s | "
                  + ", ".join(f"{nome} {e['n']}x med {e['mediana_s']:.0f}s"
                              for nome, e in resumo["latencia"]["por_estrategia"].items())
                  + (" | cache do grader limpo a cada pergunta"
                     if cache_limpo_por_pergunta else ""))
        # O diagnóstico que importa quando o F1 está baixo:
        if resumo["recall_ouro_medio"] < 0.3 and resumo["f1_medio"] < 0.3:
            print(
                "    [!] Recall do ouro baixo: o problema é RECUPERAÇÃO, não geração. "
                "Verifique o limiar (linha THRESHOLD), o corte do grading e "
                "--sub-queries (o modo 'projeto' gasta k_docs em paráfrases sem "
                "os nomes próprios)."
            )
        elif resumo["recall_ouro_medio"] > 0.6 and resumo["f1_medio"] < 0.3:
            print(
                "    [!] O documento certo foi recuperado e o F1 continua baixo: o "
                "problema é GERAÇÃO ou formato da resposta. Olhe 'resposta crua' e "
                "compare f1 com f1_completo."
            )
        return media, resumo

    return objetivo


# ------------------------------------------------------------------------------
# 3. ALGORITMO GENÉTICO SEQUENCIAL COM WARM-START
# ------------------------------------------------------------------------------
class OtimizadorSequencialWarmStart:
    """
    Otimiza um hiperparâmetro por vez, partindo dos valores em produção.

    Diferenças em relação ao script original:
      * memoização: avaliar um indivíduo custa (amostra x grafo completo) minutos,
        então valores repetidos pela mutação/torneio são reaproveitados;
      * checkpoint em JSON a cada avaliação, para sobreviver a quedas em rodadas
        longas via nohup (retomada com --retomar);
      * o warm-start é sempre o melhor valor conhecido no início, então o
        parâmetro só muda se for de fato superado (o valor de produção nunca
        é perdido por deriva do torneio sem elitismo).
    """

    def __init__(
        self,
        objetivo,
        pop_size: int = 8,
        geracoes: int = 4,
        taxa_mutacao: float = 0.3,
        seed: int = 42,
        checkpoint: Optional[str] = None,
        parametros: Optional[List[str]] = None,
        contexto: Optional[Dict[str, Any]] = None,
        margem: float = 1.0,
        objetivo_confirmacao=None,
    ):
        self.objetivo = objetivo
        self.contexto = contexto if contexto is not None else {}
        self.pop_size = pop_size
        self.geracoes = geracoes
        self.taxa_mutacao = taxa_mutacao
        self.rng = random.Random(seed)
        self.checkpoint = checkpoint

        self.frozen_params = dict(PARAMETROS_BASE)
        self.sequencia = [
            (nome, limites)
            for nome, limites in SEQUENCIA_PARAMETROS
            if parametros is None or nome in parametros
        ]
        self.margem = margem
        self.objetivo_confirmacao = objetivo_confirmacao
        self.decisoes: List[Dict[str, Any]] = []
        self.concluidos: List[str] = []
        self.historico: List[Dict[str, Any]] = []
        self._cache: Dict[str, float] = {}

    # ----------------------------------------------------------- utilitários --
    def _amostrar(self, nome: str, limites: Tuple[float, float]):
        inferior, superior = limites
        if isinstance(PARAMETROS_BASE[nome], int):
            return self.rng.randint(int(inferior), int(superior))
        return round(self.rng.uniform(inferior, superior), DECIMAIS.get(nome, 3))

    def _chave(self, params: Dict[str, Any]) -> str:
        # valor efetivo: grading_aprovacao no degrau, como no otimizador bayesiano
        return json.dumps(
            {
                k: (round(v, DECIMAIS.get(k, 3)) if isinstance(v, float) else v)
                for k, v in sorted(params_efetivos(params).items())
            },
            sort_keys=True,
        )

    def _avaliar(self, params: Dict[str, Any]) -> Tuple[float, float]:
        """Devolve (score, erro_padrao). O erro padrão é a régua da margem."""
        chave = self._chave(params)
        if chave in self._cache:
            registro = self._cache[chave]
            if isinstance(registro, dict):  # formato novo
                print(f"    (cache) score={registro['score']:.4f}")
                return registro["score"], registro.get("erro_padrao", 0.0)
            print(f"    (cache) score={registro:.4f}")  # checkpoint antigo
            return float(registro), 0.0
        score, resumo = self.objetivo(params)
        erro_padrao = resumo.get("erro_padrao", 0.0)
        self._cache[chave] = {"score": score, "erro_padrao": erro_padrao}
        self.historico.append({"params": dict(params), **resumo})
        self._salvar()
        return score, erro_padrao

    def _salvar(self) -> None:
        if not self.checkpoint:
            return
        with open(self.checkpoint, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "frozen_params": self.frozen_params,
                    "concluidos": self.concluidos,
                    "cache": self._cache,
                    "decisoes": self.decisoes,
                    "historico": self.historico,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    def retomar(self) -> bool:
        if not (self.checkpoint and os.path.exists(self.checkpoint)):
            return False
        with open(self.checkpoint, "r", encoding="utf-8") as f:
            estado = json.load(f)
        self.frozen_params.update(estado.get("frozen_params", {}))
        self.concluidos = estado.get("concluidos", [])
        self._cache = estado.get("cache", {})
        self.decisoes = estado.get("decisoes", [])
        self.historico = estado.get("historico", [])
        print(
            f"Checkpoint retomado: {len(self.concluidos)} parâmetro(s) já fechados "
            f"({', '.join(self.concluidos) or '-'})."
        )
        return True

    # -------------------------------------------------------------- núcleo ---
    def otimizar_parametro(self, nome: str, limites: Tuple[float, float]) -> None:
        print(f"\n{'='*70}\nOtimizando '{nome}' em {limites} "
              f"(warm-start: {self.frozen_params[nome]})\n{'='*70}")

        valor_producao = self.frozen_params[nome]
        populacao = [{nome: valor_producao}]  # warm-start
        populacao += [
            {nome: self._amostrar(nome, limites)} for _ in range(self.pop_size - 1)
        ]

        melhor_valor = valor_producao
        self.contexto.update({"param_otimizado": nome, "geracao": 0})  # warm-start
        melhor_score, melhor_ep = self._avaliar({**self.frozen_params, **populacao[0]})
        score_producao, ep_producao = melhor_score, melhor_ep

        for geracao in range(self.geracoes):
            print(f"\n--- Geração {geracao+1}/{self.geracoes} | {nome} ---")
            self.contexto.update({"param_otimizado": nome, "geracao": geracao + 1})
            scores: List[float] = []
            for i, individuo in enumerate(populacao):
                print(f"Indivíduo {i+1}/{len(populacao)}: {nome} = {individuo[nome]}")
                score, erro_padrao = self._avaliar({**self.frozen_params, **individuo})
                scores.append(score)
                # Margem: o candidato só toma a liderança se superar o líder por
                # mais que a margem x erro padrão. Sem isso, escolher o máximo de
                # dezenas de estimativas ruidosas leva a um vencedor sorteado
                # (maldição do vencedor) e a um ótimo enviesado para cima.
                limiar = self.margem * max(erro_padrao, melhor_ep)
                if score > melhor_score + limiar:
                    melhor_score, melhor_ep, melhor_valor = score, erro_padrao, individuo[nome]
                elif score > melhor_score:
                    print(f"    (+{score - melhor_score:.4f} não supera a margem "
                          f"{limiar:.4f}; líder segue {melhor_valor})")

            # torneio binário + mutação (sem elitismo na população; o melhor
            # valor global é preservado fora dela)
            nova_populacao = []
            for _ in range(self.pop_size):
                a = self.rng.choice(list(zip(populacao, scores)))
                b = self.rng.choice(list(zip(populacao, scores)))
                vencedor = a[0] if a[1] >= b[1] else b[0]
                valor = vencedor[nome]
                if self.rng.random() < self.taxa_mutacao:
                    valor = self._amostrar(nome, limites)
                nova_populacao.append({nome: valor})
            populacao = nova_populacao

        decisao = {
            "parametro": nome,
            "valor_producao": valor_producao,
            "melhor_na_busca": melhor_valor,
            "score_busca": melhor_score,
            "score_producao_busca": score_producao,
            "erro_padrao": melhor_ep,
            "margem": self.margem,
        }

        # Confirmação: repete os dois finalistas numa amostra DISJUNTA. É o que
        # separa "ganhou de fato" de "ganhou nas 30 perguntas em que foi medido".
        if self.objetivo_confirmacao is not None and melhor_valor != valor_producao:
            print(f"\n--- Confirmação de '{nome}' em amostra disjunta ---")
            self.contexto.update({"param_otimizado": nome, "geracao": -1})
            print(f"[candidato] {nome} = {melhor_valor}")
            score_cand = self.objetivo_confirmacao(
                {**self.frozen_params, nome: melhor_valor}
            )[0]
            print(f"[produção]  {nome} = {valor_producao}")
            score_prod = self.objetivo_confirmacao(
                {**self.frozen_params, nome: valor_producao}
            )[0]
            decisao.update({
                "confirmacao_candidato": score_cand,
                "confirmacao_producao": score_prod,
            })
            if score_cand > score_prod:
                print(f"-> Confirmado: {melhor_valor} ({score_cand:.4f}) "
                      f"supera {valor_producao} ({score_prod:.4f}).")
                decisao["decisao"] = "confirmado"
            else:
                print(f"-> NÃO confirmado: {melhor_valor} deu {score_cand:.4f} contra "
                      f"{score_prod:.4f} da produção. Mantendo {valor_producao}.")
                melhor_valor = valor_producao
                decisao["decisao"] = "revertido"
        elif melhor_valor == valor_producao:
            decisao["decisao"] = "producao_mantida"
        else:
            decisao["decisao"] = "aceito_sem_confirmacao"

        self.frozen_params[nome] = melhor_valor
        self.decisoes.append(decisao)
        self.concluidos.append(nome)
        self._salvar()
        print(f"\n-> '{nome}' fechado em {melhor_valor} "
              f"(score de busca {melhor_score:.4f} ± {melhor_ep:.4f}, "
              f"decisão: {decisao['decisao']})")

    def executar(self) -> Dict[str, Any]:
        for nome, limites in self.sequencia:
            if nome in self.concluidos:
                print(f"'{nome}' já concluído no checkpoint ({self.frozen_params[nome]}). Pulando.")
                continue
            self.otimizar_parametro(nome, limites)
        return self.frozen_params


class OtimizadorEmEstagios:
    """
    Otimização bayesiana em dois estágios: arquitetura e depois LLM.

    Duas diferenças em relação ao torneio anterior:

    * Ordem. Os parâmetros de recuperação (k_docs, fetch_k, threshold, lambda)
      definem QUE evidência chega ao gerador. Ajustar decodificação antes disso
      é otimizar a resposta sobre um contexto que ainda vai mudar. Congelada a
      recuperação, a segunda fase mede geração de fato.
    * Método. Em vez de varrer um eixo por vez com mutação uniforme, cada
      estágio roda uma otimização bayesiana CONJUNTA sobre os seus parâmetros:
      um GP modela a superfície de resposta e o Expected Improvement escolhe o
      próximo ponto. Isso captura interação entre parâmetros (k_docs com
      threshold, por exemplo) e gasta muito menos avaliações — que aqui custam
      minutos cada.

    Mantém o que já protegia o resultado: warm-start nos valores de produção,
    margem de erro padrão e confirmação em amostra disjunta antes de congelar.
    """

    def __init__(
        self,
        objetivo,
        trials: Dict[str, int],
        seed: int = 42,
        checkpoint: Optional[str] = None,
        estagios: Optional[List[str]] = None,
        contexto: Optional[Dict[str, Any]] = None,
        margem: float = 1.0,
        objetivo_confirmacao=None,
        metrica_por_estagio: Optional[Dict[str, str]] = None,
    ):
        self.objetivo = objetivo
        self.trials = trials
        self.seed = seed
        self.checkpoint = checkpoint
        self.contexto = contexto if contexto is not None else {}
        self.margem = margem
        self.objetivo_confirmacao = objetivo_confirmacao
        # Métrica que julga cada estágio; None = a mesma em todos (rodada antiga).
        self.metrica_por_estagio = metrica_por_estagio or {}
        self._metrica: Optional[str] = None

        self.estagios = [
            (nome, params) for nome, params in ESTAGIOS
            if estagios is None or nome in estagios
        ]
        self.frozen_params = dict(PARAMETROS_BASE)
        self.concluidos: List[str] = []
        self.decisoes: List[Dict[str, Any]] = []
        self.historico: List[Dict[str, Any]] = []
        self._cache: Dict[str, Dict[str, Any]] = {}

    # ----------------------------------------------------------- utilitários --
    def _chave(self, params: Dict[str, Any]) -> str:
        return json.dumps(
            {k: (round(v, DECIMAIS.get(k, 3)) if isinstance(v, float) else v)
             for k, v in sorted(params.items())},
            sort_keys=True,
        )

    def _uma_metrica_so(self) -> bool:
        return len(set(self.metrica_por_estagio.values())) <= 1

    def _score_na_metrica(self, registro: Dict[str, Any]) -> Optional[Tuple[float, float]]:
        """
        (score, erro padrão) de uma avaliação já feita, na métrica do estágio
        corrente; None se ela não foi medida nessa métrica. Serve para o cache
        (chaves score/metrica) e para o histórico (score_medio/metrica_score).
        Sem isso, o warm-start do estágio llm, que repete os parâmetros do
        vencedor do topk, voltaria do cache com o F1 de contexto.
        """
        medida = (registro.get("metricas") or {}).get(self._metrica)
        if medida is not None:
            return float(medida["media"]), float(medida.get("erro_padrao", 0.0))
        metrica = registro.get("metrica_score", registro.get("metrica"))
        score = registro.get("score_medio", registro.get("score"))
        if score is None:
            return None
        if metrica == self._metrica or (metrica is None and self._uma_metrica_so()):
            return float(score), float(registro.get("erro_padrao", 0.0))
        return None

    def _avaliar(self, params: Dict[str, Any]) -> Tuple[float, float]:
        # A chave usa o valor efetivo (grading_aprovacao no degrau): propostas
        # equivalentes reaproveitam a mesma avaliação. O objetivo recebe o
        # proposto, arredonda e grava os dois.
        efetivos = params_efetivos(params)
        chave = self._chave(efetivos)
        if chave in self._cache:
            em_cache = self._score_na_metrica(self._cache[chave])
            if em_cache is not None:
                print(f"    (cache) score[{self._metrica}]={em_cache[0]:.4f}")
                return em_cache
            print(f"    (cache sem a métrica {self._metrica}: avaliando de novo)")
        score, resumo = self.objetivo(params)
        erro_padrao = resumo.get("erro_padrao", 0.0)
        self._cache[chave] = {"score": score, "erro_padrao": erro_padrao,
                              "metrica": resumo.get("metrica_score"),
                              "metricas": resumo.get("metricas") or {}}
        self.historico.append({"params": efetivos, **resumo})
        self._salvar()
        return score, erro_padrao

    def _salvar(self) -> None:
        if not self.checkpoint:
            return
        temporario = f"{self.checkpoint}.tmp"
        with open(temporario, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "frozen_params": self.frozen_params,
                    "concluidos": self.concluidos,
                    "cache": self._cache,
                    "decisoes": self.decisoes,
                    "historico": self.historico,
                },
                f, ensure_ascii=False, indent=2,
            )
        os.replace(temporario, self.checkpoint)

    def retomar(self) -> bool:
        if not (self.checkpoint and os.path.exists(self.checkpoint)):
            return False
        with open(self.checkpoint, "r", encoding="utf-8") as f:
            estado = json.load(f)
        self.frozen_params.update(estado.get("frozen_params", {}))
        self.concluidos = estado.get("concluidos", [])
        self._cache = {k: (v if isinstance(v, dict) else {"score": v, "erro_padrao": 0.0})
                       for k, v in (estado.get("cache") or {}).items()}
        self.decisoes = estado.get("decisoes", [])
        self.historico = estado.get("historico", [])
        print(f"Checkpoint retomado: estágios fechados = "
              f"{', '.join(self.concluidos) or '-'}; {len(self._cache)} avaliações em cache.")
        return True

    # -------------------------------------------------------------- núcleo ---
    def otimizar_estagio(self, nome: str, nomes_params: List[str]) -> None:
        n_trials = int(self.trials.get(nome, 24))
        self._metrica = self.metrica_por_estagio.get(nome)
        print(f"\n{'='*70}\nEstágio '{nome}': {', '.join(nomes_params)}\n"
              f"Otimização bayesiana conjunta, {n_trials} avaliações"
              f"{f', julgada por {self._metrica}' if self._metrica else ''}\n{'='*70}")

        espaco = Espaco(
            nomes_params,
            {n: LIMITES[n] for n in nomes_params},
            inteiros=[n for n in nomes_params if eh_inteiro(n)],
            decimais=DECIMAIS,
        )
        bo = OtimizadorBayesianoGP(espaco, seed=self.seed + len(self.concluidos))

        # reaproveita observações do checkpoint que pertencem a este estágio
        congelados_fora = {k: v for k, v in self.frozen_params.items()
                           if k not in nomes_params}
        for registro in self.historico:
            params = registro.get("params") or {}
            medida = self._score_na_metrica(registro)
            if medida is not None and \
                    all(params.get(k) == v for k, v in congelados_fora.items()) and \
                    all(k in params for k in nomes_params) and \
                    dentro_dos_limites(params, nomes_params):
                bo.registrar({k: params[k] for k in nomes_params}, *medida)
        if bo.X:
            print(f"[i] {len(bo.X)} observação(ões) deste estágio vieram do checkpoint.")

        # warm-start: os valores de produção
        valores_producao = {k: self.frozen_params[k] for k in nomes_params}
        print(f"\n[warm-start] {valores_producao}")
        self.contexto.update({"param_otimizado": nome, "geracao": 0})
        score_producao, ep_producao = self._avaliar({**self.frozen_params, **valores_producao})
        # Produção fora da faixa de busca (ex.: limiar 0.9 com faixa 0.65–0.78):
        # o GP a registraria grampeada na borda, como se 0.78 tivesse dado o score
        # de 0.9 — e com 0.9 a RS1 não aprova nada, comportamento diferente do de
        # 0.78. Ela segue como referência (líder inicial e confirmação), fora do GP.
        producao_no_gp = dentro_dos_limites(valores_producao, nomes_params)
        if producao_no_gp:
            bo.registrar(valores_producao, score_producao, ep_producao)
        else:
            print("[i] Produção fora da faixa de busca: avaliada só como referência "
                  "(líder inicial e confirmação); não entra no GP.")

        melhor_valores, melhor_score, melhor_ep = valores_producao, score_producao, ep_producao

        for trial in range(1, n_trials + 1):
            sugestao = bo.sugerir()
            self.contexto.update({"param_otimizado": nome, "geracao": trial})
            print(f"\n[{nome} {trial}/{n_trials}] {sugestao}")
            # o GP registra o ponto que propôs; o líder guarda o valor efetivo
            efetiva = params_efetivos(sugestao)
            if efetiva != sugestao:
                print(f"    grading_aprovacao {sugestao['grading_aprovacao']} -> "
                      f"{efetiva['grading_aprovacao']} (degrau efetivo)")
            score, erro_padrao = self._avaliar({**self.frozen_params, **sugestao})
            bo.registrar(sugestao, score, erro_padrao)

            limiar = self.margem * max(erro_padrao, melhor_ep)
            if score > melhor_score + limiar:
                melhor_score, melhor_ep, melhor_valores = score, erro_padrao, efetiva
                print(f"    novo líder (score {score:.4f})")
            elif score > melhor_score:
                print(f"    (+{score - melhor_score:.4f} não supera a margem "
                      f"{limiar:.4f}; líder segue {melhor_valores})")

        decisao = {
            "estagio": nome,
            "metrica": self._metrica,
            "valores_producao": valores_producao,
            "producao_no_gp": producao_no_gp,
            "melhor_na_busca": melhor_valores,
            "score_busca": melhor_score,
            "score_producao_busca": score_producao,
            "erro_padrao": melhor_ep,
            "margem": self.margem,
            "trials": n_trials,
            "gp": bo.resumo(),
        }

        if self.objetivo_confirmacao is not None and melhor_valores != valores_producao:
            print(f"\n--- Confirmação do estágio '{nome}' em amostra disjunta ---")
            self.contexto.update({"param_otimizado": nome, "geracao": -1})
            print(f"[candidato] {melhor_valores}")
            score_cand = self.objetivo_confirmacao({**self.frozen_params, **melhor_valores})[0]
            print(f"[produção]  {valores_producao}")
            score_prod = self.objetivo_confirmacao({**self.frozen_params, **valores_producao})[0]
            decisao.update({"confirmacao_candidato": score_cand,
                            "confirmacao_producao": score_prod})
            if score_cand > score_prod:
                decisao["decisao"] = "confirmado"
                print(f"-> Confirmado ({score_cand:.4f} contra {score_prod:.4f}).")
            else:
                decisao["decisao"] = "revertido"
                melhor_valores = valores_producao
                print(f"-> NÃO confirmado ({score_cand:.4f} contra {score_prod:.4f}). "
                      "Mantendo os valores de produção.")
        elif melhor_valores == valores_producao:
            decisao["decisao"] = "producao_mantida"
        else:
            decisao["decisao"] = "aceito_sem_confirmacao"

        self.frozen_params.update(melhor_valores)
        self.decisoes.append(decisao)
        self.concluidos.append(nome)
        self._salvar()
        print(f"\n-> Estágio '{nome}' fechado: {melhor_valores} "
              f"(score {melhor_score:.4f} ± {melhor_ep:.4f}, {decisao['decisao']})")

    def executar(self) -> Dict[str, Any]:
        for nome, params in self.estagios:
            if nome in self.concluidos:
                print(f"Estágio '{nome}' já concluído no checkpoint "
                      f"({ {k: self.frozen_params[k] for k in params} }). Pulando.")
                continue
            self.otimizar_estagio(nome, params)
        return self.frozen_params


# ------------------------------------------------------------------------------
# 4. LAÇO PRINCIPAL
# ------------------------------------------------------------------------------
METRICAS_HOTPOT = ("f1", "em", "juiz", "hibrido")
METRICAS_ELI5 = ("rougel", "kilt_rl", "kilt_f1", "bertscore", "f1_contexto",
                 "precisao_contexto", "recall_contexto")   # mais "f1"
# Cada estágio julgado pelo que controla: os limiares e o top-k decidem quais
# páginas chegam ao gerador (F1 de contexto); o LLM decide o texto (BERTScore).
METRICA_POR_ESTAGIO_ELI5 = "limiares=f1_contexto,topk=f1_contexto,llm=bertscore"
# Segunda referência no holdout: os limiares que a rodada do Felipe (20261022,
# ROUGE-L) escolheu; o resto fica igual à produção. 0.26 vale 0.3 no degrau.
LIMIARES_FELIPE = {"threshold_similarity": 0.65, "lambda_mult": 0.9,
                   "grading_aprovacao": 0.26}


def resolver_metricas(args) -> Dict[str, str]:
    """
    {estágio: métrica} a partir de --metrica / --metrica-por-estagio.
    --metrica sozinha vale para todos os estágios, como na rodada antiga.
    """
    estagios = [nome for nome, _ in ESTAGIOS]
    validas = {"hotpot": METRICAS_HOTPOT, "eli5": ("f1",) + METRICAS_ELI5}[args.dataset]
    if args.metrica and args.metrica_por_estagio:
        raise SystemExit("Use --metrica ou --metrica-por-estagio, não os dois.")
    if args.metrica:
        mapa = {nome: args.metrica for nome in estagios}
    elif args.metrica_por_estagio or args.dataset == "eli5":
        texto = args.metrica_por_estagio or METRICA_POR_ESTAGIO_ELI5
        mapa = {}
        for par in texto.split(","):
            if "=" not in par:
                raise SystemExit(f"--metrica-por-estagio espera ESTAGIO=METRICA, recebi '{par}'.")
            nome, metrica = (x.strip() for x in par.split("=", 1))
            if nome not in estagios:
                raise SystemExit(f"Estágio '{nome}' não existe. Disponíveis: {', '.join(estagios)}.")
            mapa[nome] = metrica
        faltando = [nome for nome in estagios if nome not in mapa]
        if faltando:
            raise SystemExit(f"--metrica-por-estagio sem métrica para: {', '.join(faltando)}.")
    else:
        mapa = {nome: "f1" for nome in estagios}
    invalidas = sorted({m for m in mapa.values() if m not in validas})
    if invalidas:
        raise SystemExit(f"Métrica(s) {', '.join(invalidas)} não se aplicam a {args.dataset}. "
                         f"Válidas: {', '.join(validas)}.")
    if args.dataset == "hotpot" and len(set(mapa.values())) > 1:
        raise SystemExit("No HotpotQA, use uma métrica só (--metrica).")
    return mapa


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="HPO do RAG do projeto avaliado no HotpotQA (split de treino)"
    )
    p.add_argument("--dataset", choices=("hotpot", "eli5"), default="hotpot",
                   help="hotpot: QA multi-hop de span (EM/F1). eli5: resposta longa, "
                        "protocolo do KILT (ROUGE-L e F1)")
    p.add_argument("--eli5", default="data/eli5/eli5-dev-kilt.jsonl",
                   help="Split do ELI5 no formato KILT (gerado pelo download_eli5.py)")
    p.add_argument("--incluir-sem-provenance", action="store_true",
                   help="ELI5: aceita questões sem páginas de apoio anotadas (perde "
                        "recall do ouro e R-precision nelas)")
    p.add_argument("--hotpot", default="hotpot_train_v1.1.json",
                   help="JSON do split de treino do HotpotQA")
    p.add_argument("--faiss-path", default=None,
                   help="Índice do HotpotQA gerado por build_faiss_hotpot.py")
    p.add_argument("--emb", type=int, default=4, choices=sorted(EMBEDDINGS),
                   help="Switch de embedding (tem de casar com o do índice)")
    p.add_argument("--modelo", type=int, default=1, choices=sorted(MODELO_GERADOR),
                   help="1=gemma4:26b, 2=myllama32-vision-11b")
    p.add_argument("--amostra", type=int, default=1000,
                   help="Tamanho do pool balanceado de HPO (metade bridge, metade comparison)")
    p.add_argument("--subamostra", type=int, default=30,
                   help="Questões do pool usadas em cada avaliação de indivíduo "
                        "(0 = usar o pool inteiro; 1000 por indivíduo é inviável)")
    p.add_argument("--estratificar-nivel", action="store_true",
                   help="Balanceia por tipo x nível (easy/medium/hard), não só por tipo")
    p.add_argument("--avaliar-pool", action="store_true",
                   help="No fim, roda base e otimizado no pool inteiro (custa 2x|pool|)")
    p.add_argument("--pop", type=int, default=8, help="Tamanho da população")
    p.add_argument("--geracoes", type=int, default=4, help="Gerações por parâmetro")
    p.add_argument("--metrica", choices=METRICAS_HOTPOT + METRICAS_ELI5, default=None,
                   help="Uma métrica para a busca inteira (reproduz a rodada antiga). "
                        "f1/em = métricas oficiais do HotpotQA; juiz = qwen3.5:9b. "
                        "Padrão: f1 no HotpotQA; no ELI5, vale --metrica-por-estagio")
    p.add_argument("--metrica-por-estagio", default=None, metavar="ESTAGIO=METRICA,...",
                   help="Métrica que julga cada estágio, ex.: "
                        f"{METRICA_POR_ESTAGIO_ELI5} (padrão com --dataset eli5). "
                        "O score de cada pergunta, a margem e a confirmação usam a "
                        "métrica do estágio corrente; todas as métricas continuam "
                        "gravadas")
    p.add_argument("--bertscore-device", default="cpu",
                   help="Dispositivo do BERTScore (ELI5). CPU por padrão, para não "
                        "disputar a GPU com o Ollama")
    p.add_argument("--peso-f1", type=float, default=0.7)
    p.add_argument("--peso-juiz", type=float, default=0.3)
    p.add_argument("--repeticoes-juiz", type=int, default=1)
    p.add_argument("--repeat-last-n", type=int, default=None,
                   help="Só envie se o seu servidor exigir; -1 é recusado por alguns "
                        "(padrão: não enviar o campo)")
    p.add_argument("--sub-queries",
                   choices=("tres", "projeto", "projeto_original", "pergunta", "entidades"),
                   default="tres",
                   help="'tres' (padrão) = pergunta + assunto principal + termos "
                        "alternativos/sinônimos + tópicos da resposta; "
                        "'projeto' = pergunta + as 5 meta-descrições do GraphState_full; "
                        "'projeto_original' chama a gerar_sub_queries do seu arquivo; "
                        "'pergunta' dá todo o k_docs à pergunta crua; "
                        "'entidades' acrescenta entidades e segundo hop")
    p.add_argument("--prefixo-e5", default="",
                   help="Prefixo nas consultas para modelos e5 (ex.: 'query: '). Só "
                        "use se o índice foi construído com 'passage: ' nos documentos")
    p.add_argument("--review", action="store_true",
                   help="Liga o nó de review (RAGAS). Desligado por default: com "
                        "respostas de uma palavra o ResponseRelevancy fica perto de "
                        "zero, o corte 0.9 reprova a resposta correta e o grafo cai "
                        "em gen_response_fault")
    p.add_argument("--grading-original", action="store_true",
                   help="Usa o grading_node de GraphState_full (serial, com swap de "
                        "modelo por voto e sem cache entre questões)")
    p.add_argument("--grading-modelo", default="gemma4:26b")
    p.add_argument("--grading-votos", type=int, default=3,
                   help="Votos por documento (o original usa 3; com temperature 0 "
                        "geralmente 1 basta)")
    p.add_argument("--grading-workers", type=int, default=4,
                   help="Documentos avaliados em paralelo; exige OLLAMA_NUM_PARALLEL>1 "
                        "no servidor para virar ganho real")
    p.add_argument("--grading-num-ctx", type=int, default=0,
                   help="num_ctx do grader. 0 (padrão) = usar o MESMO do gerador. "
                        "Valor diferente faz o Ollama recarregar o modelo a cada "
                        "alternância entre grading e geração, porque o runner é "
                        "indexado por modelo + opções de carregamento")
    p.add_argument("--grading-timeout", type=float, default=600.0,
                   help="Timeout (s) por chamada do grader. Com workers > 1 e o "
                        "servidor serializando, a espera na fila conta aqui")
    p.add_argument("--grading-temperature", type=float, default=0.0)
    p.add_argument("--grading-aprovacao", type=float, default=None,
                   help="Valor de PARTIDA do corte de aprovação do grader (padrão: o "
                        "do projeto, 0.6). É hiperparâmetro do estágio 'limiares'; "
                        "para mantê-lo fixo, use --fixar grading_aprovacao=X e tire-o "
                        "da busca com --estagios ou --limites")
    p.add_argument("--grading-nota-falha", type=float, default=0.0,
                   help="Nota quando a resposta do grader não é numérica "
                        "(o original usava 1.0, aprovando o documento)")
    p.add_argument("--cache-grading", default=None,
                   help="JSON com as notas (padrão: <saida-dir>/cache_grading.json)")
    p.add_argument("--sem-cache-grading", action="store_true",
                   help="Mantém o cache só em memória, sem persistir")
    p.add_argument("--cache-limpo-na-validacao", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="No holdout, o cache de notas do grader começa vazio a cada "
                        "pergunta e não lê do disco (dentro da pergunta ele vale), "
                        "para a latência medida ser a real. Ligado por padrão")
    p.add_argument("--timeout-geracao", type=float, default=600.0,
                   help="Timeout (s) por chamada do gerador (sub-queries e resposta)")
    p.add_argument("--retentativas-questao", type=int, default=1,
                   help="Quantas vezes repetir uma questão que falhou antes de "
                        "registrá-la como zero (timeout costuma ser transitório)")
    p.add_argument("--reasoning", choices=("off", "on", "padrao"), default="off",
                   help="Modo de raciocínio do gerador. 'off' (padrão) evita que o "
                        "bloco de thinking consuma num_predict; 'padrao' não envia o "
                        "campo (comportamento do seu GraphState_full)")
    p.add_argument("--timeout-verificacao", type=float, default=300.0,
                   help="Timeout (s) da chamada de fumaça. Inclui o carregamento do "
                        "modelo, que num 26B leva minutos")
    p.add_argument("--sem-verificacao-llm", action="store_true",
                   help="Não faz a chamada de fumaça no modelo antes de começar")
    p.add_argument("--continuar-com-erros", action="store_true",
                   help="Segue a busca mesmo se todas as questões de uma avaliação falharem")
    p.add_argument("--prompts", choices=("auto", "hotpot", "eli5", "projeto"), default="auto",
                   help="'hotpot' troca os prompts agrícolas pelos de QA multi-hop")
    p.add_argument("--limites", nargs="*", default=None, metavar="NOME=MIN,MAX",
                   help="Estreita o intervalo de busca de um parâmetro (ex.: "
                        "--limites threshold_similarity=0.65,0.85). Use a faixa de "
                        "relevância que o diag_recuperacao.py mede: fora dela o limiar "
                        "corta tudo ou nada, e o GP gasta trials onde nada muda")
    p.add_argument("--fixar", nargs="*", default=None, metavar="NOME=VALOR",
                   help="Sobrescreve valores de partida, inclusive de parâmetros fora "
                        "do espaço de busca (ex.: --fixar k_docs=10 num_predict=256). "
                        "Útil no piloto: k_docs baixo corta o custo do grading, que é "
                        "3 chamadas ao LLM por documento aprovado.")
    p.add_argument("--parametros", nargs="*", default=None,
                   help="Subconjunto de parâmetros a otimizar (padrão: todos)")
    p.add_argument("--otimizador", choices=("bayes", "genetico"), default="bayes",
                   help="'bayes' (padrão): otimização bayesiana em dois estágios — "
                        "arquitetura (recuperação) primeiro, LLM depois, cada estágio "
                        "com os parâmetros ajustados EM CONJUNTO. 'genetico': o torneio "
                        "sequencial antigo, um parâmetro por vez")
    p.add_argument("--estagios", nargs="*", default=None,
                   choices=[e for e, _ in ESTAGIOS],
                   help="Quais estágios rodar (padrão: todos, na ordem de "
                        "espaco_busca.ESTAGIOS: arquitetura e depois llm)")
    p.add_argument("--trials", nargs="*", default=None, metavar="ESTAGIO=N",
                   help="Avaliações por estágio, ex.: --trials limiares=20 topk=20 "
                        f"llm=25. Estágios: {', '.join(e for e, _ in ESTAGIOS)}")
    p.add_argument("--trials-padrao", type=int, default=20,
                   help="Avaliações para estágios não citados em --trials")
    p.add_argument("--margem", type=float, default=1.0,
                   help="Um candidato só toma a liderança se superar o líder por mais "
                        "que MARGEM x erro padrão. 0 volta ao 'maior score vence', que "
                        "com dezenas de estimativas ruidosas escolhe quase por sorteio")
    p.add_argument("--confirmar", type=int, default=0,
                   help="Nº de questões DISJUNTAS para reconfirmar o vencedor de cada "
                        "parâmetro contra o valor de produção (0 desliga). Custa 2 "
                        "avaliações por parâmetro e é o que evita fixar um ótimo que "
                        "só existia na amostra de busca")
    p.add_argument("--validar", type=int, default=0,
                   help="Nº de questões disjuntas para comparar base vs. otimizado no fim")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--saida-dir", default="logs_hpo")
    p.add_argument("--retomar", action="store_true",
                   help="Retoma do checkpoint existente na pasta de saída")
    p.add_argument("--sem-correcao-threshold", action="store_true",
                   help="Usa o nó de threshold original (limiar sem efeito)")
    p.add_argument("--min-por-questao", type=float, default=0.75,
                   help="Minutos por questão usados na estimativa do --dry-run. "
                        "Meça no piloto (linha 'em X.X min' dividida pela subamostra) "
                        "e passe o valor real")
    p.add_argument("--dry-run", action="store_true",
                   help="Só imprime o plano e o custo estimado")
    return p.parse_args()


def aplicar_limites(limites: Optional[List[str]]) -> None:
    """Sobrescreve LIMITES (busca bayesiana) e SEQUENCIA_PARAMETROS (genético)."""
    for par in limites or []:
        try:
            nome, faixa = par.split("=", 1)
            lo, hi = (float(x) for x in faixa.split(","))
        except ValueError:
            raise SystemExit(f"--limites espera NOME=MIN,MAX, recebi '{par}'.")
        if nome not in LIMITES:
            raise SystemExit(f"'{nome}' não está no espaço de busca: "
                             f"{', '.join(LIMITES)}.")
        if not lo < hi:
            raise SystemExit(f"--limites {nome}: MIN ({lo}) precisa ser menor que MAX ({hi}).")
        antigo = LIMITES[nome]
        LIMITES[nome] = (lo, hi)
        for i, (n, _) in enumerate(SEQUENCIA_PARAMETROS):
            if n == nome:
                SEQUENCIA_PARAMETROS[i] = (n, (lo, hi))
        producao = PARAMETROS_BASE.get(nome)
        fora = producao is not None and not (lo <= producao <= hi)
        print(f"[i] Limites de {nome}: {antigo} -> ({lo}, {hi})"
              + (f". O valor de produção ({producao}) fica FORA da faixa: o warm-start "
                 "ainda o avalia, como referência (líder inicial e confirmação), mas ele "
                 "não entra no GP do otimizador bayesiano." if fora else ""))


def aplicar_fixados(fixados: Optional[List[str]]) -> None:
    """Sobrescreve PARAMETROS_BASE com os pares NOME=VALOR da linha de comando."""
    for par in fixados or []:
        if "=" not in par:
            raise SystemExit(f"--fixar espera NOME=VALOR, recebi '{par}'.")
        nome, valor = par.split("=", 1)
        nome = nome.strip()
        if nome not in PARAMETROS_BASE:
            raise SystemExit(
                f"'{nome}' não é um parâmetro conhecido. Disponíveis: "
                f"{', '.join(sorted(PARAMETROS_BASE))}."
            )
        try:
            convertido = int(valor) if isinstance(PARAMETROS_BASE[nome], int) else float(valor)
        except ValueError:
            raise SystemExit(f"Valor inválido para '{nome}': '{valor}'.")
        print(f"[i] Fixando {nome}: {PARAMETROS_BASE[nome]} -> {convertido}")
        PARAMETROS_BASE[nome] = convertido


def trials_por_estagio(args) -> Dict[str, int]:
    """Monta {estágio: nº de avaliações} a partir de --trials/--trials-padrao."""
    trials = {nome: args.trials_padrao for nome, _ in ESTAGIOS}
    for par in args.trials or []:
        if "=" not in par:
            raise SystemExit(f"--trials espera ESTAGIO=N, recebi '{par}'.")
        nome, valor = par.split("=", 1)
        if nome not in trials:
            raise SystemExit(f"Estágio '{nome}' não existe. Disponíveis: "
                             f"{', '.join(trials)}.")
        try:
            trials[nome] = int(valor)
        except ValueError:
            raise SystemExit(f"Valor inválido para '{nome}': '{valor}'.")
    return trials


def main() -> None:
    args = parse_args()
    os.makedirs(args.saida_dir, exist_ok=True)
    aplicar_limites(args.limites)
    if args.grading_aprovacao is not None:
        # valor de partida do warm-start; a busca bayesiana otimiza a partir dele
        PARAMETROS_BASE["grading_aprovacao"] = float(args.grading_aprovacao)
    aplicar_fixados(args.fixar)

    if os.environ.get("HF_TOKEN"):
        from huggingface_hub import login

        login(os.environ["HF_TOKEN"])

    if args.prompts == "auto":
        args.prompts = "eli5" if args.dataset == "eli5" else "hotpot"
    metrica_por_estagio = resolver_metricas(args)
    if len(set(metrica_por_estagio.values())) == 1:
        args.metrica = next(iter(metrica_por_estagio.values()))
    elif args.otimizador == "genetico":
        raise SystemExit("--otimizador genetico só aceita uma métrica para a busca "
                         "inteira; use --metrica.")
    print(f"[i] Métrica por estágio: "
          + ", ".join(f"{e}={m}" for e, m in metrica_por_estagio.items()))

    if args.dataset == "eli5":
        import dataset_longform as dl

        if not os.path.exists(args.eli5):
            raise SystemExit(f"'{args.eli5}' não encontrado. Rode antes:\n"
                             "  python3 download_eli5.py --etapas repo kilt")
        itens_eli5 = dl.carregar(args.eli5, "eli5")
        if not args.incluir_sem_provenance:
            antes = len(itens_eli5)
            itens_eli5 = [x for x in itens_eli5 if x.get("gold_sets")]
            print(f"[i] ELI5: {len(itens_eli5)}/{antes} questões com provenance "
                  "(--incluir-sem-provenance aceita as demais).")
        pool = [dl.como_item_hpo(x) for x in
                dl.amostra_balanceada(itens_eli5, args.amostra, seed=args.seed)]
        args.estratificar_nivel = False  # o ELI5 não tem nível de dificuldade
    else:
        pool = load_balanced_hotpotqa(
            args.hotpot,
            total_samples=args.amostra,
            seed=args.seed,
            estratificar_nivel=args.estratificar_nivel,
        )
    amostra = subamostra_estratificada(
        pool,
        args.subamostra,
        seed=args.seed,
        estratificar_nivel=args.estratificar_nivel,
    )

    n_params = len(
        [n for n, _ in SEQUENCIA_PARAMETROS if args.parametros is None or n in args.parametros]
    )
    n_busca = len(amostra)
    if args.otimizador == "bayes":
        trials = trials_por_estagio(args)
        ativos = [e for e, _ in ESTAGIOS if args.estagios is None or e in args.estagios]
        # +1 por estágio: o warm-start nos valores de produção também é avaliado
        trials_total = sum(trials[e] + 1 for e in ativos)
        execucoes = trials_total * n_busca
        detalhe = " + ".join(f"{e} {trials[e]}+1" for e in ativos)
        plano = (f"{len(ativos)} estágio(s): {detalhe} avaliações x "
                 f"{n_busca} questões")
        n_etapas = len(ativos)
    else:
        execucoes = n_params * (1 + args.geracoes * args.pop) * n_busca
        plano = (f"{n_params} parâmetro(s) x ({args.geracoes} gerações x {args.pop} "
                 f"indivíduos + warm-start) x {n_busca} questões")
        n_etapas = n_params
    extra = (
        (2 * len(pool) if args.avaliar_pool else 0)
        # holdout: produção, limiares do Felipe (só ELI5) e otimizado
        + (3 if args.dataset == "eli5" else 2) * args.validar
        + 2 * n_etapas * args.confirmar   # confirmação: candidato x produção por etapa
    )
    print(
        f"\nPlano: pool balanceado de {len(pool)} questões; busca em {n_busca} por trial\n"
        f"       {plano}\n"
        f"       ~{execucoes} execuções do grafo na busca"
        + (f" + {extra} na avaliação final" if extra else "")
        + f" (antes da memoização).\n"
        f"       A {args.min_por_questao:g} min por questão, isso é "
        f"~{(execucoes+extra)*args.min_por_questao/60:.0f} h "
        f"({(execucoes+extra)*args.min_por_questao/1440:.1f} dias).\n"
        + ("       Reduza --trials/--trials-padrao e --subamostra, ou rode um estágio "
           "por vez com --estagios.\n"
           if args.otimizador == "bayes" else
           "       Reduza --pop/--geracoes/--subamostra ou use --parametros.\n")
    )
    if args.dry_run:
        return

    aplicar_prompts(args.prompts)

    if not args.faiss_path:
        raise SystemExit(
            "Informe --faiss-path com o índice do HotpotQA "
            "(gere com: python3 build_faiss_hotpot.py --emb %d)." % args.emb
        )

    executor = ExecutorRAG(
        faiss_path=args.faiss_path,
        emb_switch=args.emb,
        modelo=args.modelo,
        metrica=args.metrica,
        dataset=args.dataset,
        peso_f1=args.peso_f1,
        peso_juiz=args.peso_juiz,
        repeticoes_juiz=args.repeticoes_juiz,
        corrigir_threshold=not args.sem_correcao_threshold,
        repeat_last_n=args.repeat_last_n,
        review=args.review,
        timeout_geracao=args.timeout_geracao,
        retentativas_questao=args.retentativas_questao,
        reasoning={"off": False, "on": True, "padrao": None}[args.reasoning],
        modo_sub_queries=args.sub_queries,
        prefixo_e5=args.prefixo_e5,
        metrica_por_estagio=metrica_por_estagio,
        bertscore=(AvaliadorBERTScore(device=args.bertscore_device)
                   if args.dataset == "eli5" else None),
        grading=None if args.grading_original else ConfigGrading(
            modelo=args.grading_modelo,
            votos=args.grading_votos,
            workers=args.grading_workers,
            num_ctx=(args.grading_num_ctx if args.grading_num_ctx > 0
                     else int(PARAMETROS_BASE["num_ctx"])),
            timeout_s=args.grading_timeout,
            temperature=args.grading_temperature,
            aprovacao=float(PARAMETROS_BASE.get("grading_aprovacao", 0.6)),
            nota_falha=args.grading_nota_falha,
            cache_path=(
                None if args.sem_cache_grading
                else (args.cache_grading
                      or os.path.join(args.saida_dir, "cache_grading.json"))
            ),
        ),
    )

    executor.cobertura_do_indice(amostra)

    if (not args.grading_original) and 0 < args.grading_num_ctx != int(PARAMETROS_BASE["num_ctx"]):
        print(
            f"[!] --grading-num-ctx {args.grading_num_ctx} difere do num_ctx do gerador "
            f"({int(PARAMETROS_BASE['num_ctx'])}). O Ollama recarrega o modelo a cada "
            "troca entre grading e geração — são minutos por alternância com um modelo "
            "de 26B. Use --grading-num-ctx 0 para igualar."
        )

    if (not args.grading_original) and args.grading_workers > 1 \
            and not os.environ.get("OLLAMA_NUM_PARALLEL"):
        print(
            f"[i] --grading-workers {args.grading_workers} sem OLLAMA_NUM_PARALLEL no "
            "ambiente. Se o servidor Ollama não estiver configurado para atender "
            "requisições em paralelo, elas enfileiram: o ganho some e a espera na fila "
            "pode estourar --grading-timeout. Configure no SERVIDOR "
            "(Environment=OLLAMA_NUM_PARALLEL=4 no systemd) ou use --grading-workers 1."
        )

    if not args.sem_verificacao_llm:
        executor.instalar_llm(dict(PARAMETROS_BASE))
        executor.verificar_llm(timeout=args.timeout_verificacao)

    carimbo = time.strftime("%Y%m%d_%H%M%S")
    jsonl = os.path.join(args.saida_dir, f"avaliacoes_{carimbo}.jsonl")
    checkpoint = os.path.join(args.saida_dir, "checkpoint_hpo.json")

    # Amostra de confirmação: sai do mesmo pool, mas sem repetir as questões da
    # busca — reconfirmar nas mesmas perguntas não testaria nada.
    amostra_confirmacao: List[Dict] = []
    if args.confirmar > 0:
        ids_busca = {i["id"] for i in amostra}
        restante = [i for i in pool if i["id"] not in ids_busca]
        amostra_confirmacao = subamostra_estratificada(
            restante,
            args.confirmar,
            seed=args.seed + 101,
            estratificar_nivel=args.estratificar_nivel,
            verbose=False,
        )
        print(f"Amostra de confirmação: {len(amostra_confirmacao)} questões disjuntas "
              f"das {len(amostra)} da busca.")
        executor.cobertura_do_indice(amostra_confirmacao)

    contexto_log: Dict[str, Any] = {}
    objetivo_busca = criar_funcao_objetivo(
        executor, amostra, jsonl, rotulo="hpo", contexto=contexto_log,
        abortar_se_tudo_falhar=not args.continuar_com_erros,
    )
    objetivo_conf = (
        criar_funcao_objetivo(
            executor, amostra_confirmacao, jsonl, rotulo="confirmacao",
            contexto=contexto_log,
        )
        if amostra_confirmacao
        else None
    )

    if args.otimizador == "bayes":
        # Estágios na ordem de espaco_busca.ESTAGIOS: arquitetura antes do LLM.
        otimizador = OtimizadorEmEstagios(
            objetivo=objetivo_busca,
            trials=trials_por_estagio(args),
            seed=args.seed,
            checkpoint=checkpoint,
            estagios=args.estagios,
            contexto=contexto_log,
            margem=args.margem,
            objetivo_confirmacao=objetivo_conf,
            metrica_por_estagio=metrica_por_estagio,
        )
    else:
        otimizador = OtimizadorSequencialWarmStart(
            objetivo=objetivo_busca,
            pop_size=args.pop,
            geracoes=args.geracoes,
            seed=args.seed,
            checkpoint=checkpoint,
            parametros=args.parametros,
            contexto=contexto_log,
            margem=args.margem,
            objetivo_confirmacao=objetivo_conf,
        )

    if args.retomar:
        otimizador.retomar()

    inicio = time.perf_counter()
    melhores = otimizador.executar()
    duracao = time.perf_counter() - inicio

    validacao: Dict[str, Any] = {}
    if args.avaliar_pool:
        print(f"\n{'='*70}\nAvaliação no pool de HPO ({len(pool)} questões)\n{'='*70}")
        contexto_log.update({"param_otimizado": None, "geracao": None})
        objetivo_pool = criar_funcao_objetivo(
            executor, pool, jsonl, rotulo="pool", contexto=contexto_log
        )
        print("\n[base]")
        _, res_base_pool = objetivo_pool(dict(PARAMETROS_BASE))
        print("\n[otimizado]")
        _, res_otim_pool = objetivo_pool(dict(melhores))
        validacao["pool"] = {
            "n": len(pool),
            "base": {k: res_base_pool[k] for k in ("score_medio", "em_medio", "f1_medio")},
            "otimizado": {k: res_otim_pool[k] for k in ("score_medio", "em_medio", "f1_medio")},
        }

    if args.validar > 0:
        # Amostra disjunta: reportar o ganho na mesma amostra do ajuste
        # superestima o efeito dos hiperparâmetros.
        ids_pool = {i["id"] for i in pool}
        if args.dataset == "eli5":
            holdout = [
                dl.como_item_hpo(item)
                for item in dl.amostra_balanceada(
                    [item for item in itens_eli5 if item["id"] not in ids_pool],
                    args.validar,
                    seed=args.seed + 1,
                )
            ]
        else:
            holdout = amostra_disjunta(
                args.hotpot,
                total_samples=args.validar,
                excluir_ids=list(ids_pool),
                seed=args.seed + 1,
                estratificar_nivel=args.estratificar_nivel,
            )
        print(f"\n{'='*70}\nValidação em {len(holdout)} questões disjuntas\n{'='*70}")
        objetivo_val = criar_funcao_objetivo(
            executor, holdout, jsonl, rotulo="validacao", contexto=contexto_log,
            cache_limpo_por_pergunta=args.cache_limpo_na_validacao,
        )
        # As mesmas perguntas para todas: produção, a segunda referência (só no
        # ELI5: os limiares da rodada do Felipe) e o otimizado desta rodada.
        configuracoes = {"producao": dict(PARAMETROS_BASE)}
        if args.dataset == "eli5":
            configuracoes["felipe"] = {**PARAMETROS_BASE, **LIMIARES_FELIPE}
        configuracoes["otimizado"] = dict(melhores)
        resumos: Dict[str, Dict[str, Any]] = {}
        for nome_cfg, params_cfg in configuracoes.items():
            print(f"\n[{nome_cfg}] {params_efetivos(params_cfg)}")
            contexto_log.update({"param_otimizado": None, "geracao": None,
                                 "configuracao": nome_cfg})
            _, resumos[nome_cfg] = objetivo_val(params_cfg)
        contexto_log.pop("configuracao", None)
        validacao["holdout"] = {
            "n": len(holdout),
            "questoes": [i["id"] for i in holdout],
            "metrica_score": resumos["producao"].get("metrica_score"),
            "configuracoes": {
                nome_cfg: {
                    "params": params_efetivos(params_cfg),
                    **{k: resumos[nome_cfg][k] for k in ("score_medio", "em_medio", "f1_medio")},
                    "metricas": resumos[nome_cfg].get("metricas"),
                }
                for nome_cfg, params_cfg in configuracoes.items()
            },
            "delta_score": resumos["otimizado"]["score_medio"] - resumos["producao"]["score_medio"],
            "analise": "IC, Wilcoxon e Holm: python3 analise_holdout.py --logs " + jsonl,
        }
        # chaves do formato antigo, que o aplicar_params.py lê
        for chave, nome_cfg in (("base", "producao"), ("otimizado", "otimizado")):
            validacao["holdout"][chave] = {
                k: resumos[nome_cfg][k] for k in ("score_medio", "em_medio", "f1_medio")}

    resultado = {
        "melhores_parametros": melhores,
        "decisoes": otimizador.decisoes,
        "metrica_por_estagio": metrica_por_estagio,
        "bertscore": executor.bertscore.info() if executor.bertscore is not None else None,
        "parametros_base": PARAMETROS_BASE,
        "config": vars(args),
        "faiss_path": executor.faiss_path,
        "embedding_model": executor.embedding_model,
        "questoes_pool": [i["id"] for i in pool],
        "questoes_busca": [i["id"] for i in amostra],
        "validacao": validacao or None,
        "duracao_horas": duracao / 3600,
    }
    caminho = os.path.join(args.saida_dir, f"melhores_parametros_{carimbo}.json")
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("OTIMIZAÇÃO CONCLUÍDA. RESULTADO FINAL:")
    print(json.dumps(melhores, indent=4, ensure_ascii=False))
    if validacao:
        print("Validação (disjunta):", json.dumps(validacao, indent=4, ensure_ascii=False))
    print(f"Duração: {duracao/3600:.2f} h")
    print(f"Resultado salvo em: {caminho}")
    print(f"Avaliações detalhadas em: {jsonl}")
    print("=" * 70)


if __name__ == "__main__":
    main()