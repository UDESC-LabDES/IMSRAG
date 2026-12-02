# Codigo para resgate de informações
import psutil
import functools
import os
import torch
import time  
from pynvml import *

# Funções de ajuda para formatação
def bytes_to_mb(bytes_value):
    return f"{bytes_value / (1024 * 1024):.2f} MB"

def bytes_to_gb(bytes_value):
    return f"{bytes_value / (1024 * 1024 * 1024):.2f} GB"

# DECORADOR FINAL com monitoramento de RAM, PICO de VRAM e TEMPO DE EXECUÇÃO
def monitor_recursos(func):
    """
    Decorador que monitora o uso de RAM, VRAM (incluindo pico)
    e o tempo de execução da função.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        
        process = psutil.Process(os.getpid())
        ram_process_before = process.memory_info().rss
        ram_system_before = psutil.virtual_memory()

        print(f"\n--- [MONITOR] Iniciando '{func.__name__}' ---")
        print(f"    -> RAM do Processo: {bytes_to_mb(ram_process_before)}")
        print(f"    -> RAM Total Sistema: {ram_system_before.percent}% ({bytes_to_gb(ram_system_before.used)} / {bytes_to_gb(ram_system_before.total)})")

        if torch.cuda.is_available():
            try:
                nvmlInit()
                torch_device_count = torch.cuda.device_count()
                for i in range(torch_device_count):
                    handle = nvmlDeviceGetHandleByIndex(i)
                    mem_info = nvmlDeviceGetMemoryInfo(handle)
                    print(f"    -> VRAM GPU {i} ({nvmlDeviceGetName(handle)}): "
                          f"{(mem_info.used / mem_info.total * 100):.2f}% ({bytes_to_gb(mem_info.used)} / {bytes_to_gb(mem_info.total)})")
                
                try:
                    for i in range(torch_device_count):
                        print(f"    -> VRAM Alocada (PyTorch) GPU {i}: {bytes_to_mb(torch.cuda.memory_allocated(i))}")
                        torch.cuda.reset_peak_memory_stats(i)
                except RuntimeError as e:
                    if "Invalid device argument" in str(e):
                        print("    -> Aviso: Contexto CUDA ainda não inicializado pelo PyTorch. Medição de pico será feita nos próximos passos.")
                    else:
                        raise e
            
            except NVMLError as error:
                print(f"    -> Aviso: Não foi possível monitorar a VRAM via NVML: {error}")
            finally:
                try:
                    nvmlShutdown()
                except NVMLError:
                    pass

        result = func(*args, **kwargs)

        end_time = time.perf_counter()
        duration = end_time - start_time
        
        ram_process_after = process.memory_info().rss
        ram_system_after = psutil.virtual_memory()
        ram_process_diff = ram_process_after - ram_process_before

        print(f"--- [MONITOR] Finalizado '{func.__name__}' ---")
        print(f"    -> Duração da Execução: {duration:.4f} segundos")
        print(f"    -> RAM do Processo: {bytes_to_mb(ram_process_after)} (Variação: +{bytes_to_mb(ram_process_diff)})")
        print(f"    -> RAM Total Sistema: {ram_system_after.percent}% ({bytes_to_gb(ram_system_after.used)} / {bytes_to_gb(ram_system_after.total)})")

        if torch.cuda.is_available():
            try:
                nvmlInit()
                torch_device_count = torch.cuda.device_count()
                for i in range(torch_device_count):
                    handle = nvmlDeviceGetHandleByIndex(i)
                    mem_info = nvmlDeviceGetMemoryInfo(handle)
                    print(f"    -> VRAM GPU {i} ({nvmlDeviceGetName(handle)}): "
                          f"{(mem_info.used / mem_info.total * 100):.2f}% ({bytes_to_gb(mem_info.used)} / {bytes_to_gb(mem_info.total)})")
                    
                    allocated_after = torch.cuda.memory_allocated(i)
                    peak_vram = torch.cuda.max_memory_allocated(i)
                    print(f"    -> VRAM Alocada (Final) GPU {i}: {bytes_to_mb(allocated_after)}")
                    print(f"    -> PICO de VRAM Alocada (PyTorch) GPU {i}: {bytes_to_mb(peak_vram)}")
            except NVMLError as error:
                print(f"    -> Aviso: Não foi possível monitorar a VRAM via NVML: {error}")
            finally:
                try:
                    nvmlShutdown()
                except NVMLError:
                    pass
        print("-" * 60)

        return result
    return wrapper





# --------------------------------------------------------------------------
# graphstate
# --------------------------------------------------------------------------

from pydantic import BaseModel, Field
import torch
import asyncio
import math
from typing import List, Any, Dict, Tuple, Optional
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
# from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
# from transformers import MllamaForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig, Gemma2ForCausalLM
# from langchain_community.llms import VLLM
from langchain_ollama.llms import OllamaLLM
from langchain_ollama.chat_models import ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts.chat import ChatPromptTemplate
# from langchain_community.tools import DuckDuckGoSearchResults
from ragas import EvaluationDataset, evaluate, RunConfig
# from ragas.llms.base import instructor_llm_factory
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics import ContextUtilization, Faithfulness, SummarizationScore #ContextPrecision para precisão com contexto, AnswerRelevancy não considera os docs, NoiseSensitivity p/ erros ao fim e ContextRecall/ContextEntityRecall para "ground-truth"
from ragas.metrics import AspectCritic, ResponseGroundedness #Deprecated, mas não possue substituto na v1.0
from ragas.metrics import ContextRelevance #metrica de avaliacao de documentos, Deprecated, mas não tem substituto na v1.0
from ragas.metrics import ResponseRelevancy 
from ragas import SingleTurnSample
# from ragas.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama.embeddings import OllamaEmbeddings
from ragas.embeddings.base import LangchainEmbeddingsWrapper
from extract_functions import _internal_extract_resposta_gemma, _internal_extract_resposta_llama, _internal_extrair_descricao, _internal_extract_resposta_gemma_2
from prompts import PROMPT_ANSWER,PROMPT_GRADER_MMR,PROMPT_FALLBACK,PROMPT_ANSWER_FAULT,PROMPT_ANSWER_WITHOUT_HISTORY,PROMPT_AVALIAR_CONTEXTO,PROMPT_GRADER,PROMPT_RESUMO_HISTORICO,PROMPT_REVIEW,PROMPTS_EXPANSAO,MENSAGEM_RECUSA
import httpx
# from ragas.metrics import DiscreteMetric
# from ragas.dataset_schema import SingleTurnSample
import langchain
langchain.debug = True

# Configuração do PyTorch (mantida do original)
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

class GraphState(BaseModel):
    question: str
    model_id: str
    answer: str = ""
    search_method: str = "similarity"
    documents: List[Document] = Field(default_factory=list)
    sources: List[Dict[str, str]] = Field(default_factory=list)
    chat_history: List[BaseMessage] = Field(default_factory=list)
    sub_queries_embedded: List[list[float]] = Field(default_factory=list)
    sub_queries_str : List[str] = Field(default_factory=list)
    gen_lock: bool = False
    docs_avaliados: List[Tuple[Document, float]] = Field(default_factory=list)
    # True quando nenhum documento foi aprovado e a resposta é MENSAGEM_RECUSA
    recusa: bool = False
    # True quando a revisão reprovou a resposta em todos os degraus e ela foi
    # entregue mesmo assim (ramo else de gen_answer_fault)
    reprovada: bool = False
    # Notas da última revisão (RAGAS): Context Utilization e Answer Relevancy.
    # None quando não houve revisão ou a nota não saiu.
    nota_cu: Optional[float] = None
    nota_ar: Optional[float] = None




_model_cache = {}


def formatar_historico(hist: List[BaseMessage], max_messages: int) -> str:
    count = 0
    final_hist =[]
    if not hist:
        return "No conversation history yet."
    for c in hist:
        if count > max_messages:
            break
        final_hist.append(c)
        count += 1
    formatted_lines = []
    for msg in final_hist:
        if isinstance(msg, HumanMessage):
            formatted_lines.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            formatted_lines.append(f"Assistant: {msg.content}")
    return "\n".join(formatted_lines)




# Aplicando o monitorador nas funções mais pesadas
@monitor_recursos
def get_model_from_cache_gemma(model_id: str):
    """
    Verifica o cache. Se o modelo não estiver lá, ele o carrega,
    armazena no cache e o retorna.
    """
    global _model_cache
    if model_id not in _model_cache:
        # bnbConfig = BitsAndBytesConfig(
        #     load_in_4bit=True,
        #     bnb_4bit_quant_type="nf4",
        #     bnb_4bit_compute_dtype=torch.bfloat16,
        #     bnb_4bit_use_double_quant=True
        # )
        # model_llm = Gemma2ForCausalLM.from_pretrained(
        #     model_id, torch_dtype=torch.bfloat16, quantization_config=bnbConfig, device_map="auto", low_cpu_mem_usage=True, use_safetensors=True
        # )
        # tokenizer = AutoTokenizer.from_pretrained(model_id)
    
        # pipe = pipeline(
        #     "text-generation",
        #     model=model_llm,
        #     tokenizer=tokenizer,
        #     max_new_tokens=2048,
        #     temperature=0.25,
        #     do_sample=True,
        #     repetition_penalty=1.2,
        #     penalty_alpha= 0.7,
        #     top_k= 10,
        # )

        model = OllamaLLM(model=model_id,
                          temperature=0.2,
                          top_k=40,
                          num_ctx=8192,
                          top_p=0.9,
                          repeat_penalty=1.22, 
                          keep_alive=-1, 
                          verbose=True, 
                          client_kwargs={"timeout": httpx.Timeout(300.0)},
                          num_predict=3096,
                          repeat_last_n=-1,
                          model_config={"frequency_penalty": 0.85, "presence_penalty": 0.5}
                          )
        # hf_pipe = HuggingFacePipeline(pipeline=pipe)
        
        # _model_cache[model_id] = ChatHuggingFace(llm=hf_pipe)
        _model_cache[model_id] = model
        
    return _model_cache[model_id]

# @monitor_recursos
def get_model_from_cache_llama(model_id: str):
    """
    Verifica o cache. Se o modelo não estiver lá, ele o carrega,
    armazena no cache e o retorna.
    """
    global _model_cache
    if model_id not in _model_cache:
    #     bnbConfig = BitsAndBytesConfig(
    #         load_in_4bit=True,
    #         bnb_4bit_quant_type="nf4",
    #         bnb_4bit_compute_dtype=torch.bfloat16,
    #         bnb_4bit_use_double_quant=True
    #     )
    #     model_llm = MllamaForCausalLM.from_pretrained(
    #         model_id, torch_dtype=torch.bfloat16, quantization_config=bnbConfig, device_map="auto", low_cpu_mem_usage=True, use_safetensors=True
    #     )
    #     tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    #     pipe = pipeline(
    #         "text-generation",
    #         model=model_llm,
    #         tokenizer=tokenizer,
    #         max_new_tokens=2048,
    #         temperature=0.25,
    #         do_sample=True,
    #         repetition_penalty=1.2,
    #         penalty_alpha= 0.7,
    #         top_k= 10,
    #     )
    #     hf_pipe = HuggingFacePipeline(pipeline=pipe)
        
    #     _model_cache[model_id] = ChatHuggingFace(llm=hf_pipe)
        # model_llm = VLLM(
        #     model=model_id,
        #     trust_remote_code= True,
        #     max_new_tokens=2048,
        #     temperature=0.25,
        #     top_k=10,
        #     frequence_penalty=1.2,
        #     presence_penalty=0.7,
        #     dtype=torch.bfloat16,
        #     vllm_kwargs={"quantization":"bitsandbytes"}
        # )
        model = OllamaLLM(model=model_id,
                          temperature=0.2,
                          top_k=40,
                          top_p=0.9,
                          num_ctx=8192,
                          repeat_penalty=1.22, 
                          keep_alive=-1, 
                          verbose=True, 
                          client_kwargs={"timeout": httpx.Timeout(300.0)},
                          num_predict=3096,
                          repeat_last_n=-1,
                          model_config={"frequency_penalty": 0.75, "presence_penalty": 0.5}
                          )
        _model_cache[model_id] = model

    return _model_cache[model_id]


def get_model_from_cache(model_id:str):
    if model_id=="gemma4:26b":
        return get_model_from_cache_gemma(model_id)
    elif model_id=="myllama32-vision-11b":
        return get_model_from_cache_llama(model_id)
    
@monitor_recursos
def create_model_node(state: GraphState) -> None:
    """
    Este nó age como um "pré-aquecedor". Ele garante que o modelo
    especificado no estado (`model_id`) esteja carregado no cache.
    """
    model_id = state.model_id
    if not model_id:
        raise ValueError("model_id não foi fornecido no estado inicial do grafo.")
    get_model_from_cache(model_id)
    return

@monitor_recursos
def generate_new_query(prompt: str, model_id: str, original_question: str) -> str:
    print("\n\n\n\nGenerating new sub-query.....\n")
    chat = get_model_from_cache(model_id=model_id)

    prompt_template = ChatPromptTemplate.from_template(prompt)

    chain = prompt_template.pipe(chat).pipe(StrOutputParser())
    retry = 0
    gen = False

    try:
        while not gen and retry <= 3:
            resp = chain.invoke({
                "pergunta": original_question
            })
            print(resp)
            if resp:
                if resp!="":
                    gen = True
                else:
                    retry += 1
            else: 
                retry += 1
            print("\n\n\n")
    except Exception as e:
        print(f"Erro: {e}")
        retry += 1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if model_id=="gemma4:26b":
        fResp = _internal_extract_resposta_gemma(resp)
    elif model_id=="myllama32-vision-11b":
        fResp = _internal_extract_resposta_llama(resp)

    return fResp

@monitor_recursos
def gerar_sub_queries(state: GraphState, EMBEDDING_MODEL: str):
    embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={'device':'cpu'})
    new_queries = []
    # Expansão em três eixos: assunto, sinônimos e tópicos
    for prompt in PROMPTS_EXPANSAO:
        new_queries.append(generate_new_query(prompt=prompt, model_id=state.model_id,original_question=state.question))
    all_queries = [state.question] + new_queries 
    q_vectors = []
    for query in all_queries:
        print("\n\nEmbedding...\n\n")
        q_vectors.append(embedder.embed_query(query))
    print(all_queries)
    #print(q_vectors)
    return {"sub_queries_embedded": q_vectors, "sub_queries_str": all_queries}

@monitor_recursos
def retrieve_docs_similarity_node(state: GraphState,vectorstore: FAISS, k_docs: int = 5, fetch_k: int = 30) -> Dict[str, Any]:
    """
    Nó que recupera os k arquivos do FAISS usando a pergunta atual e o histórico do chat.
    Utiliza o método similarity_search_by_vector() para a busca.
    """
    print("\n\n\nRetrieving SIM...\n\n")
    search_query = state.question

    all_queries = state.sub_queries_str
    q_vectors = state.sub_queries_embedded

    all_retrieved_docs = []



    num_docs_per_query = max(1, k_docs // len(q_vectors))
    print("\n\nStarting retrieval...\n\n")
    for i, q_vector in enumerate(q_vectors):
    
        retrieved_docs = vectorstore.similarity_search_by_vector(
            embedding=q_vector,
            k=num_docs_per_query,      
            fetch_k=fetch_k
        )
        print(f"All retrieve docs for this query: {all_queries[i]}\n\n")
        print(retrieved_docs)

        all_retrieved_docs.extend(retrieved_docs)

        q_vector = []

    print("All_docs_size:\n")
    print(len(all_retrieved_docs))
    print("\nAll docs retrieved:\n\n")
    print(all_retrieved_docs)
    unique_docs = {}
    for doc in all_retrieved_docs:
        texto = doc.page_content
        if texto not in unique_docs:
            # Se é a primeira vez que vemos o texto, salvamos o documento
            unique_docs[texto] = doc
            # Convertendo os metadados em listas para podermos adicionar mais de um depois
            unique_docs[texto].metadata["titulos_agrupados"] = set([doc.metadata.get("titulo", "Sem título")])
            unique_docs[texto].metadata["arquivos_agrupados"] = set([doc.metadata.get("arquivo_origem", "")])
        else:
            # Se o texto já existe, apenas adicionamos a nova fonte/título ao documento existente
            unique_docs[texto].metadata["titulos_agrupados"].add(doc.metadata.get("titulo", "Sem título"))
            unique_docs[texto].metadata["arquivos_agrupados"].add(doc.metadata.get("arquivo_origem", ""))
    print("\n\nUnique docs retrieved:\n")
    print(unique_docs)
    print(f"\nTam. Unique Docs: {len(unique_docs)}\n")
    docs = list(unique_docs.values())
    print("Finished retrieval.\n\n")
    proc_docs = []
    for doc in docs:
        print(doc)
        titulo = doc.metadata.get("titulo", "Sem título")
        arquivo = doc.metadata.get("arquivo_origem", "")
        print(f"Arquivo {arquivo}. \n")
        url = f"https://sistemas.epagri.sc.gov.br/sedimob/consulta.action?subFuncao=consultaDiagnostico&cdEstrutura={arquivo.replace('.txt','')}&isEdicao=N&epagriTEC=S"
        descricao = _internal_extrair_descricao(doc.page_content)
        full_content = f"Title: {titulo}\n\nDescription: {descricao}"
        proc_docs.append(Document(page_content=full_content, metadata={"url": url, "title": titulo}))
    new_history = state.chat_history
    if len(new_history)> 2:
        if isinstance(new_history[len(new_history)-1], AIMessage) and new_history[len(new_history)-2].content != search_query:
            new_history.append(HumanMessage(search_query))
        else:  
            if search_query!=new_history[len(new_history)-1].content:
                new_history.append(HumanMessage(search_query))
    else:
        new_history.append(HumanMessage(search_query))
    return {"documents": proc_docs, "chat_history": new_history, "search_method": "Similarity"}

@monitor_recursos
def grading_node(state: GraphState, EMBEDDING_MODEL:str) -> Dict[str, Any]:
    """
    Nó que avalia os documentos recuperados do FAISS. Retorna os documentos que o modelo avaliar relevante para a pergunta do usuário.
    """

    print("\n\n\nGRADING...\n\n\n")
    question = state.question
    docs = state.documents

    if not docs:
        return {"documents": [], "sources": []}

    rel_docs = []
    sources = []

    embedder_hf = HuggingFaceEmbeddings(model=EMBEDDING_MODEL,model_kwargs={ 'device':'cpu'})
    embedder = LangchainEmbeddingsWrapper(embeddings=embedder_hf)
    data = []
    docs_avaliados = state.docs_avaliados
    modelo_anterior = "gemma4:26b"

    # Só manda descarregar se ele realmente estiver na VRAM
    if verificar_se_modelo_esta_ativo(modelo_anterior):
        print(f"Descarregando {modelo_anterior} para liberar espaço...")
        descarregar_modelo_ollama(modelo_anterior)
    else:
        print(f"O modelo {modelo_anterior} já não está na VRAM. Seguindo fluxo...")

    # llm_ragas = ChatOllama(
    #     model="qwen3.5:9b",
    #     format="json",
    #     temperature=0,
    #     request_timeout=1200, 
    #     num_ctx= 1024,
    #     keep_alive=-1
    # )

    # evaluator_llm = LangchainLLMWrapper(langchain_llm=llm_ragas)
    
    # runconfig = RunConfig(max_workers=1, timeout=600)
    max_retries = 5
    model_id = state.model_id
    chat = ChatOllama(
            model="qwen3.5:9b",
            temperature=0.1,
            num_ctx = 8196,
            keep_alive=-1,
            client_kwargs={"timeout": httpx.Timeout(600.0)}, 
            reasoning = False
            )
    if state.search_method == "mmr":
        prompt = ChatPromptTemplate.from_template(PROMPT_GRADER_MMR)
    else:
        prompt = ChatPromptTemplate.from_template(PROMPT_GRADER)
    chain = prompt.pipe(chat).pipe(StrOutputParser())
    for d in docs:
        if len(docs_avaliados) > 0:
            found = False
            for doc, value in docs_avaliados:
                if doc.page_content == d.page_content and value >= 0.8:
                    rel_docs.append(d)
                    sources.append({
                        "url": d.metadata.get("source", ""), 
                        "title": d.metadata.get("title", "Fonte desconhecida")
                    })
                    found = True
                    print("Document Already Graded!\n")
                    print(f"Grade: {value}\n")
                    break
            if not found:
                # data.append(
                # {"user_input": question,
                # "retrieved_contexts": [d.page_content]
                # }
                # )
                # print("Evaluating doc:\n")
                # print(d)
                # print("\n")
                # if len(data) > 0:
                #     eval_data = EvaluationDataset.from_list(data)
                #     try:
                #         results = evaluate(
                #             dataset=eval_data,
                #             metrics=[
                #                 ContextRelevance(llm=evaluator_llm)
                #             ],
                #             llm=evaluator_llm,
                #             embeddings=embedder,
                #             run_config=runconfig,
                #             show_progress=False
                #         )
                #         print("Doc results:\n")
                #         print(results)
                #         docs_avaliados.append((d,results['nv_context_relevance'][0]))
                #     except Exception as e:
                #         print(f"    -> ERRO RAGAs: Falha ao executar 'evaluate': {e}")
                #         results = {}
                #     print(results['nv_context_relevance'][0])
                #     data.clear()
                #     if((results['nv_context_relevance'][0])>=0.8):
                #         rel_docs.append(d)
                #         sources.append({"url": d.metadata.get("source", ""), "title": d.metadata.get("title", "Fonte desconhecida")})

                doc_nota = 0.0
                count = 0
                for _ in range(3):
                    modelo_anterior = "gemma4:26b"

                    # Só manda descarregar se ele realmente estiver na VRAM
                    if verificar_se_modelo_esta_ativo(modelo_anterior):
                        # print(f"Descarregando {modelo_anterior} para liberar espaço...")
                        descarregar_modelo_ollama(modelo_anterior)
                    # else:
                    #     print(f"O modelo {modelo_anterior} já não está na VRAM. Seguindo fluxo...")

                    chat = ChatOllama(
                            model="gemma4:26b",
                            temperature=0.0,
                            num_ctx = 8196,
                            keep_alive=-1,
                            client_kwargs={"timeout": httpx.Timeout(600.0)}, 
                            reasoning = False
                            )

                    if state.search_method == "mmr":
                        prompt = ChatPromptTemplate.from_template(PROMPT_GRADER_MMR)
                    else:
                        prompt = ChatPromptTemplate.from_template(PROMPT_GRADER)
                    chain = prompt.pipe(chat).pipe(StrOutputParser())


                    retry = 1
                    generated = False
                    while not generated and (retry <= max_retries or count==0):
                        with torch.no_grad():
                            response = chain.invoke({"pergunta": question, "doc": d.page_content})
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        finalResponse = _internal_extract_resposta_gemma(response.lower())
                        
                        print(finalResponse)
                        try:
                            nota = float(finalResponse.strip())
                        #print(nota)
                            if isinstance(nota, (int,float)):
                                doc_nota += nota
                                count += 1
                                generated = True
                            else:
                                retry += 1
                        except (ValueError, TypeError):
                            print("Valor não numérico!\n")
                            retry += 1
                        if retry>(max_retries*2):
                            count=-1
                            generated = True
                if count==-1:
                    doc_nota = 1.0
                else:
                    doc_nota /= count
                print(f"Nota Documento: {doc_nota}\n")
                if doc_nota>=0.6:
                    rel_docs.append(d)
                    sources.append({"url": d.metadata.get("source", ""), "title": d.metadata.get("title", "Fonte desconhecida")})
                docs_avaliados.append((d, doc_nota))
                    
        else:
            # data.append(
            #     {"user_input": question,
            #     "retrieved_contexts": [d.page_content]
            #     }
            # )
            # print("Evaluating doc:\n")
            # print(d)
            # print("\n")
            # if len(data) > 0:
            #     eval_data = EvaluationDataset.from_list(data)
            #     try:
            #         results = evaluate(
            #             dataset=eval_data,
            #             metrics=[
            #                 ContextRelevance(llm=evaluator_llm)
            #             ],
            #             llm=evaluator_llm,
            #             embeddings=embedder,
            #             run_config=runconfig,
            #             show_progress=False
            #         )
            #         print("Doc results:\n")
            #         print(results)
            #     except Exception as e:
            #         print(f"    -> ERRO RAGAs: Falha ao executar 'evaluate': {e}")
            #         results = {}
            #     print(results['nv_context_relevance'][0])
            #     data.clear()
            #     if((results['nv_context_relevance'][0])>=0.8):
            #         rel_docs.append(d)
            #         sources.append({"url": d.metadata.get("source", ""), "title": d.metadata.get("title", "Fonte desconhecida")})
            # docs_avaliados.append((d,results['nv_context_relevance'][0]))

            doc_nota = 0.0

            count_b = 0
            for _ in range(3):
                retry = 1
                generated = False
                while not generated and (retry <= max_retries or count_b==0):
                    modelo_anterior = "gemma4:26b"

                    # Só manda descarregar se ele realmente estiver na VRAM
                    if verificar_se_modelo_esta_ativo(modelo_anterior):
                        # print(f"Descarregando {modelo_anterior} para liberar espaço...")
                        descarregar_modelo_ollama(modelo_anterior)
                    # else:
                    #     print(f"O modelo {modelo_anterior} já não está na VRAM. Seguindo fluxo...")

                    chat = ChatOllama(
                            model="gemma4:26b",
                            temperature=0.0,
                            num_ctx = 8196,
                            keep_alive=-1,
                            client_kwargs={"timeout": httpx.Timeout(600.0)}, 
                            reasoning = False
                            )

                    if state.search_method == "mmr":
                        prompt = ChatPromptTemplate.from_template(PROMPT_GRADER_MMR)
                    else:
                        prompt = ChatPromptTemplate.from_template(PROMPT_GRADER)
                    chain = prompt.pipe(chat).pipe(StrOutputParser())
                    with torch.no_grad():
                        response = chain.invoke({"pergunta": question, "doc": d.page_content})
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    finalResponse = _internal_extract_resposta_gemma(response.lower())
                    
                    print(finalResponse)
                    try:
                        nota = float(finalResponse.strip())
                    #print(nota)
                        if isinstance(nota, (int,float)):
                            doc_nota += nota
                            generated = True
                            count_b += 1
                        else:
                            retry += 1
                    except (ValueError, TypeError):
                        print("Valor não numérico!\n")
                        retry += 1
                    if retry>(max_retries*2):
                            count_b=-1
                            generated = True
            if count_b==-1:
                doc_nota = 1.0
            else:
                doc_nota /= count_b

            print(f"Nota Documento: {doc_nota}\n")
            if doc_nota>=0.6:
                rel_docs.append(d)
                sources.append({"url": d.metadata.get("source", ""), "title": d.metadata.get("title", "Fonte desconhecida")})
            docs_avaliados.append((d, doc_nota))

    print("All aproved docs:\n")
    print(rel_docs)
    print("Size:\n")
    print(len(rel_docs))
    print("Finished grading.\n\n")



    return {"documents": rel_docs, "sources": sources, "docs_avaliados": docs_avaliados}


import requests

def descarregar_modelo_ollama(model_name: str):
    """
    Força o servidor do Ollama a remover o modelo da VRAM.
    """
    url = "http://localhost:11434/api/generate"
    data = {
        "model": model_name,
        "keep_alive": 0 # 0 segundos mantém o modelo descarregado
    }
    try:
        requests.post(url, json=data)
        print(f"\n[+] Modelo '{model_name}' descarregado da VRAM com sucesso.")
    except requests.exceptions.RequestException as e:
        print(f"\n[-] Erro ao tentar descarregar o modelo {model_name}: {e}")


def listar_modelos_ativos():
    """
    Consulta a API do Ollama para listar os modelos carregados na VRAM.
    Retorna uma lista com os nomes dos modelos ativos.
    """
    url = "http://localhost:11434/api/ps"
    
    try:
        response = requests.get(url)
        response.raise_for_status() # Lança um erro se a requisição falhar (ex: Ollama desligado)
        data = response.json()
        
        modelos = data.get("models", [])
        
        if not modelos:
            print("[i] Nenhum modelo está carregado na VRAM no momento.")
            return []
            
        print("[i] Modelos atualmente na VRAM:")
        nomes_ativos = []
        for modelo in modelos:
            nome = modelo.get("name")
            # O tamanho da VRAM vem em bytes, vamos converter para Gigabytes (GB)
            tamanho_vram_gb = modelo.get("size_vram", 0) / (1024 ** 3) 
            print(f"  -> {nome} (Ocupando ~{tamanho_vram_gb:.2f} GB)")
            nomes_ativos.append(nome)
            
        return nomes_ativos
        
    except requests.exceptions.RequestException as e:
        print(f"[-] Erro ao tentar conectar com o servidor do Ollama: {e}")
        return []

def verificar_se_modelo_esta_ativo(model_name: str) -> bool:
    """
    Verifica se um modelo específico está na lista de ativos.
    """
    modelos_ativos = listar_modelos_ativos()
    
    # Fazemos uma checagem flexível, pois o Ollama pode retornar 
    # "gemma4:26b" ou apenas "gemma4" dependendo de como foi chamado
    return any(model_name in ativo for ativo in modelos_ativos)


@monitor_recursos
def generate_answer_node(state: GraphState) -> Dict[str, Any]:
    """
    Nó que gera a resposta para a pergunta a partir dos documentos e do histórico do chat.
    """
    print("Generating Answer...\n")

    modelo_anterior = "qwen3.5:9b"

    # Só manda descarregar se ele realmente estiver na VRAM
    if verificar_se_modelo_esta_ativo(modelo_anterior):
        print(f"Descarregando {modelo_anterior} para liberar espaço...")
        descarregar_modelo_ollama(modelo_anterior)
    else:
        print(f"O modelo {modelo_anterior} já não está na VRAM. Seguindo fluxo...")
    model_id = state.model_id
    chat = get_model_from_cache(model_id)

    question = state.question
    docs = state.documents
    chat_history = state.chat_history
    
    all_content = "\n\n---\n\n".join([d.page_content for d in docs])
    

    
    formatted_history = formatar_historico(chat_history, 4)

    prompt_template = ChatPromptTemplate.from_template(PROMPT_ANSWER)
    
    chain = prompt_template.pipe(chat).pipe(StrOutputParser())
    with torch.no_grad():
        resp = chain.invoke({
            "pergunta": question, 
            "contexto": all_content,
            "historico": formatted_history
        })
        print(resp)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if state.model_id=="gemma4:26b":
        fResp = _internal_extract_resposta_gemma(resp)
    elif state.model_id=="myllama32-vision-11b":
        fResp = _internal_extract_resposta_llama(resp)
    print(fResp)
    new_history = state.chat_history
    if isinstance(new_history[len(new_history)-1], AIMessage):
        new_history.pop(len(new_history)-1)
        new_history.append(AIMessage(fResp))
    else:
        new_history.append(AIMessage(fResp))
    return {"answer": fResp, "chat_history": new_history}

# Notas mínimas da revisão (RAGAS) para a resposta ser aprovada.
ANSWER_MINIMAL_SCORE = 0.900000
MINIMAL_CONTEXT_UTIL = 0.900000


def _notas_review(state: GraphState, EMBEDDING_MODEL: str) -> Tuple[Optional[float], Optional[float]]:
    """
    Avalia a resposta com o RAGAS e devolve (nota_cu, nota_ar): Context
    Utilization e Answer Relevancy. Uma nota fica None quando nenhuma tentativa
    devolveu valor (exceção ou NaN).
    """

    ###Versão antiga: LLM-AS-A-JUDGE PURO
    model_id = state.model_id
    # chat = get_model_from_cache(model_id)

    # question = state.question
    # answer = state.answer

    # prompt = ChatPromptTemplate.from_template(PROMPT_REVIEW)
    # chain = prompt.pipe(chat).pipe(StrOutputParser())
    # with torch.no_grad():
    #     response = chain.invoke({"pergunta": question, "resposta": answer})
    # if torch.cuda.is_available():
    #     torch.cuda.empty_cache()
    # if state.model_id=="google/gemma-2-9b-it":
    #     finalResponse = _internal_extract_resposta_gemma(response.lower())
    # elif state.model_id=="meta-llama/Llama-3.2-11B-Vision-Instruct":
    #     finalResponse = _internal_extract_resposta_llama(response.lower())

    # if "não" in finalResponse and "A resposta anterior foi considerada insatisfatória, refaça." not in response:
    #     if state.search_method == "mmr":
    #         if state.answer=="":
    #             return "não"
    #         else:
    #             return "end"
    #     if state.search_method == "Similarity":
    #         return "MMR"
    #     return "Similarity"
    # else:
    #     return "sim"
    print("Reviewing answer...\n")
    ### Nova versão com o RAGAs
    query = state.question
    response = state.answer
    documents = state.documents
    embedder_hf = HuggingFaceEmbeddings(model=EMBEDDING_MODEL,model_kwargs={ 'device':'cpu'})
    embedder = LangchainEmbeddingsWrapper(embeddings=embedder_hf)
    # embedder = OllamaEmbeddings(model="gemma2")

    # data = [{"user_input": query,
    #      "response": response}]
    # eval_data = EvaluationDataset.from_list(data)

    modelo_anterior = "gemma4:26b"

    # Só manda descarregar se ele realmente estiver na VRAM
    if verificar_se_modelo_esta_ativo(modelo_anterior):
        print(f"Descarregando {modelo_anterior} para liberar espaço...")
        descarregar_modelo_ollama(modelo_anterior)
    else:
        print(f"O modelo {modelo_anterior} já não está na VRAM. Seguindo fluxo...")
    llm_ragas = OllamaLLM(
        model="qwen3.5:9b",
        temperature=0.0,        
        format="json",
        keep_alive=-1, 
        num_ctx=8128,
        num_predict=1024,              
        client_kwargs={"timeout": httpx.Timeout(1000.0)},
        reasoning= False
        )

    evaluator_llm = LangchainLLMWrapper(langchain_llm=llm_ragas)

    # 2. Configuração da Execução
    # runconfig = RunConfig(
    #     max_workers=1,
    #     timeout=1000,
    #     log_tenacity=True,
    #     max_retries=3
    # )
    scorer = ResponseRelevancy(llm=evaluator_llm, strictness=3, embeddings=embedder)
    
    # clarity_metric = DiscreteMetric(
    # name="abrangencia",
    # allowed_values=list(range(0, 11)),  # 1 to 5
    # prompt="""
    # Avalie se a resposta abrange todo o contexto que a pergunta pede em uma escala de 0-10: 
    # 0 = Não aborda do mesmo tema da pergunta.
    # 5 = Aborda o tema da pergunta superficialmente.
    # 10 = Abrange todo o contexto da pergunta, respondendo completamente a questão do usuário.

    # Resposta: {response}

    # Responda apenas com um número (0-10).""",
    # )

    # sample = SingleTurnSample(
    # user_input= query,
    # response=response
    # )
    score_cont = ContextUtilization(llm=evaluator_llm)
    # Repete a chamada só quando ela falha (exceção) ou volta sem nota (NaN: o
    # RAGAS não conseguiu ler a saída do LLM). Nota 0,00 é válida e vale: antes,
    # ela era tratada como erro, o que dava novas chances a respostas ruins.
    nota_ar = None
    mx_retries_eval = 3
    retries_ev = 0
    sample = SingleTurnSample(user_input= query, response=response)
    while nota_ar is None and retries_ev <= mx_retries_eval:
        try:
            valor = float(scorer.single_turn_score(sample))
            print({"answer_relevancy": valor})
            # result_abr = clarity_metric.score(response=sample.response, llm=evaluator_llm)
            # print(result_abr)
        except Exception as e:
            print(f"    -> ERRO RAGAs: Falha ao executar 'score': {e}")
            valor = None
        if valor is None or math.isnan(valor):
            retries_ev += 1
            print(f"Retry: {retries_ev}")
        else:
            nota_ar = valor


    max_retries = 5
    model_id = state.model_id
    chat = OllamaLLM(
            model="qwen3.5:9b",
            temperature=0.0,
            num_ctx = 8128,
            keep_alive=-1
            )

    answer = state.answer
    context = ""
    for d in documents:
        context += d.page_content
    # Mesma regra do Answer Relevancy: repete só em exceção ou NaN.
    nota_cu = None
    ret_cont = 0
    mx_ret_cont = 5
    s_cont = SingleTurnSample(user_input=query, response=response, retrieved_contexts=[context])
    while nota_cu is None and ret_cont <= mx_ret_cont:
        try:
            valor = float(score_cont.single_turn_score(s_cont))
            print(valor)
        except Exception as e:
            print(f"    -> ERRO RAGAs: Falha ao executar 'score': {e}")
            valor = None
        if valor is None or math.isnan(valor):
            ret_cont += 1
            print(f"Retry: {ret_cont}")
        else:
            nota_cu = valor
    # if results['answer_relevancy']:
    #     cmp = f"{results['answer_relevancy']:.2f}"
    # else:
    #     cmp=""
    # if not results or cmp == "0.00":
    #     modelo_anterior = "qwen3.5:9b"

    #     # Só manda descarregar se ele realmente estiver na VRAM
    #     if verificar_se_modelo_esta_ativo(modelo_anterior):
    #         # print(f"Descarregando {modelo_anterior} para liberar espaço...")
    #         descarregar_modelo_ollama(modelo_anterior)
    #     # else:
    #     #     print(f"O modelo {modelo_anterior} já não está na VRAM. Seguindo fluxo...")
    #     modelo_anterior = "gemma4:26b"

    #     # Só manda descarregar se ele realmente estiver na VRAM
    #     if verificar_se_modelo_esta_ativo(modelo_anterior):
    #         # print(f"Descarregando {modelo_anterior} para liberar espaço...")
    #         descarregar_modelo_ollama(modelo_anterior)
    #     # else:
    #     #     print(f"O modelo {modelo_anterior} já não está na VRAM. Seguindo fluxo...")
    #     llm_ragas_fallback = OllamaLLM(
    #                         model="gemma4:26b",              
    #                         temperature=0.1,                     
    #                         keep_alive=-1, 
    #                         num_ctx=4098,
    #                         top_k=40,
    #                         top_p=0.9,
    #                         num_predict=512,
    #                         client_kwargs={"timeout": httpx.Timeout(600.0)},
    #                         reasoning=False
    #                         )
    #     prompt_fallback_ragas = ChatPromptTemplate.from_template(PROMPT_FALLBACK)
    #     print(state.answer)
    #     prompt_renderizado = prompt_fallback_ragas.format(pergunta=query, resposta=state.answer)
    #     print("=== PROMPT ENVIADO AO OLLAMA ===")
    #     print(prompt_renderizado)
    #     print("================================")
    #     chain_fb = prompt_fallback_ragas.pipe(llm_ragas_fallback).pipe(StrOutputParser())
    #     mret = 10
    #     final_nt = 0.0
    #     vgen = 0
    #     for _ in range(3):
    #         gen = False
    #         ret = 0
    #         nt = 0.0
    #         while not gen and (ret <= mret or vgen==0):
                
    #             try:
    #                 print(f"Acionando Ollama com modelo: {llm_ragas_fallback.model}...")
    #                 r_fb = chain_fb.invoke({"pergunta": query, "resposta": state.answer})
    #                 print(f"Retorno bruto (r_fb): '{r_fb}'")
    #             except Exception as e:
    #                 print(f"Erro CRÍTICO ao chamar o fallback no Ollama: {e}")
    #                 r_fb = ""
    #             fr_fb = _internal_extract_resposta_gemma(r_fb.lower())
    #             print(f"fr_fb: {fr_fb}\n")
    #             # print(fr_fb)
    #             try:
    #                 nt = float(fr_fb.strip())
    #                 print(f"nt: {nt}, type: {type(nt)}\n")
    #                 if isinstance(nt, (int, float)):
    #                     if nt>1.0 and nt<=10.0:
    #                         final_nt += nt/10.0
    #                         vgen += 1
    #                         gen = True
    #                     elif 0.0<nt<=1.0:
    #                         final_nt += nt
    #                         vgen += 1
    #                         gen = True
    #                     elif nt==0.0:
    #                         print("Nota 0.0 retry.\n")
    #                         ret += 1
    #                     else:
    #                         print("Value out of bounds!!!\n")
    #                         ret += 1
    #                 else:
    #                     ret += 1
    #             except (ValueError, TypeError):
    #                 ret += 1
    #     results= {'answer_relevancy': [final_nt/vgen]}
    # prompt = ChatPromptTemplate.from_template(PROMPT_REVIEW)
    # chain = prompt.pipe(chat).pipe(StrOutputParser())
    # count = 0
    # for _ in range(3):
    #     retry = 0
    #     generated = False
    #     while not generated and retry <= max_retries:
    #         with torch.no_grad():
    #             response = chain.invoke({"resposta": answer, "contexto": context})


    #         finalResponse = _internal_extract_resposta_gemma(response.lower())
    #         print(finalResponse)
    #         try:
    #             nota = float(finalResponse.strip())
    #             if isinstance(nota, (int, float)):
    #                 if nota<=1.0 and nota>0.0:
    #                     average_context_util += nota
    #                     count += 1
    #                     generated = True
    #                 elif nota>1.0 and nota<=10.0:
    #                     average_context_util += nota/10.0
    #                     count += 1
    #                     generated = True  
    #                 elif nota==0.0:
    #                     retry += 1
    #                     print("Nota 0.0, retry.\n")
    #                 else:
    #                     print("Value out of bounds!!!\n")
    #                     retry += 1                      
    #             else:
    #                 retry += 1 
    #         except (ValueError, TypeError):
    #             print("Valor não numérico!\n")
    #             #print(nota)
    #             retry += 1
    # average_context_util /= count
    #print(average_context_util)


    # try:
    #     llm_ragas_context = chat_llm = ChatOllama(
    #         model="qwen3.5:9b",
    #         format="json",
    #         temperature=0,
    #         num_ctx = 2048,
    #         keep_alive=-1
    #     )

    #     evaluator_llm_c = LangchainLLMWrapper(langchain_llm=llm_ragas_context)
    #     results_context = evaluate(
    #         dataset=eval_data,
    #         metrics=[
    #            ContextUtilization(llm=evaluator_llm_c),
    #             #ResponseRelevancy(llm=evaluator_llm, strictness=3, embeddings=embedder),
    #            # Faithfulness(llm=evaluator_llm),
    #             # ResponseGroundedness(llm=evaluator_llm),
    #             # AspectCritic(name="reviewer", definition="Is the answer useful to solve the user question?", llm=evaluator_llm)
    #         ],
    #         llm=evaluator_llm_c,
    #         embeddings=embedder,
    #         run_config=runconfig,
    #         raise_exceptions=True,
    #         show_progress=False
    #     )
    # except Exception as e:
    #     print(f"    -> ERRO RAGAs: Falha ao executar 'evaluate': {e}")
    #     results_context = {}
    print("\n\nResultados Avaliacao\n\n")
    print(f"answer_relevancy: {nota_ar}")
    print(f"context_util_score: {nota_cu}\n")
    return nota_cu, nota_ar


def revisao_aprovada(nota_cu: Optional[float], nota_ar: Optional[float]) -> bool:
    """
    Regra de aprovação da revisão: CU e AR no mínimo 0,9. Nota que não saiu
    (None) reprova, como antes, quando a falha virava 0.
    """
    if nota_cu is None or nota_ar is None:
        return False
    # CU comparada em texto com 6 casas, como no código original
    if f"{nota_cu:.6f}" < f"{MINIMAL_CONTEXT_UTIL:.6f}":
        return False
    return nota_ar >= ANSWER_MINIMAL_SCORE


def _rota_review(search_method: str, nota_cu: Optional[float], nota_ar: Optional[float]) -> str:
    """Próximo passo depois da revisão: 'sim' encerra; senão, desce um degrau."""
    if revisao_aprovada(nota_cu, nota_ar):
        print(f"    -> Revisão aprovou (CU={nota_cu}, AR={nota_ar})")
        return "sim"
    print(f"    -> Revisão reprovou (CU={nota_cu}, AR={nota_ar}; mínimos "
          f"{MINIMAL_CONTEXT_UTIL} e {ANSWER_MINIMAL_SCORE})")
    if search_method == "mmr":
        return "não"
    if search_method == "Similarity":
        return "MMR"
    return "Similarity"


@monitor_recursos
def review_answer_node(state: GraphState, EMBEDDING_MODEL: str) -> str:
    """
    Avalia a resposta e decide o próximo passo. É usada como aresta condicional
    (model_for_tests_full.py), e aresta não grava no estado. Para ter nota_cu e
    nota_ar no estado, use review_notas_node como nó e decidir_review como aresta.
    """
    nota_cu, nota_ar = _notas_review(state, EMBEDDING_MODEL)
    return _rota_review(state.search_method, nota_cu, nota_ar)


@monitor_recursos
def review_notas_node(state: GraphState, EMBEDDING_MODEL: str) -> Dict[str, Any]:
    """Nó de revisão: calcula CU e AR e grava as notas no estado."""
    nota_cu, nota_ar = _notas_review(state, EMBEDDING_MODEL)
    return {"nota_cu": nota_cu, "nota_ar": nota_ar}


def decidir_review(state: GraphState) -> str:
    """Aresta depois de review_notas_node: mesma decisão de review_answer_node."""
    return _rota_review(state.search_method, state.nota_cu, state.nota_ar)


def review_state(state:GraphState):
    return

@monitor_recursos
def decide_to_generate(state: GraphState) -> str:
    """
    Decide o próximo passo: gerar com documentos, gerar apenas com histórico, ou terminar.
    """
    if state.documents:
        return "generate"
    else:
        print(state.search_method)
        if state.search_method=="Similarity":
            return "no_docs_try_mmr"
        elif state.search_method=="similarity_threshold":
            return "no_docs_try_sim"
        else:
            if state.answer=="":
                return "no"
            else:
                return "end"

@monitor_recursos
def gen_answer_fault(state: GraphState):
    recusa = False
    reprovada = False
    if state.answer=="":
        # Nenhum documento aprovado e nenhuma resposta gerada: recusa com a
        # mensagem fixa, sem chamar o LLM. Antes, PROMPT_ANSWER_FAULT fazia o
        # modelo responder de memória.
        fResp = MENSAGEM_RECUSA
        nw_sm = state.search_method
        recusa = True
    else:
        # A revisão reprovou a resposta em todos os degraus: ela continua sendo
        # entregue, mas marcada.
        fResp = state.answer
        nw_sm = "Falha"
        reprovada = True
    new_history = state.chat_history
    new_history.append(AIMessage(fResp))
    return {"answer": fResp, "chat_history": new_history, "search_method": nw_sm,
            "recusa": recusa, "reprovada": reprovada}


@monitor_recursos
def retrieve_docs_similarity_threshold_node(state: GraphState, vectorstore: FAISS, threshold: float = 0.5,  k_docs: int = 4,fetch_k: int = 30) -> Dict[str, Any]:
    """
    Nó que recupera os k arquivos do FAISS usando a pergunta atual e o histórico do chat.
    Utiliza o método as_retriever() para a busca.
    """
    print("Retrieving Threshold...\n")

    search_query = state.question

    all_queries = state.sub_queries_str
    all_retrieved_docs = []
    q_vectors = state.sub_queries_embedded

    num_docs_per_query = max(1, k_docs // len(q_vectors))
    print("\n\nStarting retrieval...\n\n")
    for i, q_vector in enumerate(q_vectors):

        retrieved_docs = vectorstore.similarity_search_with_score_by_vector(
            embedding=q_vector,
            k=num_docs_per_query,
            fetch_k=fetch_k,
            kwargs={"score_threshold": threshold}
        )
        all_retrieved_docs.extend(retrieved_docs)
        print(f"\nFor query:{all_queries[i]}\n\n")
        print("Docs:\n")
        print(retrieved_docs)
        q_vector = []
    print("\nTam all retrieved docs:\n")
    print(len(all_retrieved_docs))
    print("\nDocs:\n")
    print(all_retrieved_docs)
    unique_docs = {}
    for doc in all_retrieved_docs:
        unique_docs[doc[0].page_content] = doc
    print("Unique docs:\n")
    print(unique_docs)
    print(f"\nTam. Unique Docs: {len(unique_docs)}\n")
    docs = list(unique_docs.values())
    print("Finished retrieval.\n\n")
    proc_docs = []
    for doc in docs:
        print(doc)
        titulo = doc[0].metadata.get("titulo", "Sem título")
        arquivo = doc[0].metadata.get("arquivo_origem", "")
        print(f"Arquivo {arquivo}. \n")
        url = f"https://sistemas.epagri.sc.gov.br/sedimob/consulta.action?subFuncao=consultaDiagnostico&cdEstrutura={arquivo.replace('.txt','')}&isEdicao=N&epagriTEC=S"
        descricao = _internal_extrair_descricao(doc[0].page_content)
        full_content = f"Title: {titulo}\n\nDescription: {descricao}"
        proc_docs.append(Document(page_content=full_content, metadata={"source": url}))
    
    new_history = state.chat_history
    if len(new_history)> 2:
        if isinstance(new_history[len(new_history)-1], AIMessage) and new_history[len(new_history)-2].content != search_query:
            new_history.append(HumanMessage(search_query))
        else:  
            if search_query!=new_history[len(new_history)-1].content:
                new_history.append(HumanMessage(search_query))
    else:
        new_history.append(HumanMessage(search_query))
    return {"documents": proc_docs, "chat_history": new_history, "search_method": "similarity_threshold"}


@monitor_recursos
def retrieve_docs_mmr_node(state: GraphState, vectorstore: FAISS, k_docs: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5) -> Dict[str, Any]:
    """
    Nó que recupera os k arquivos do FAISS usando a pergunta atual e o histórico do chat.
    Utiliza o método as_retriever() para a busca.
    """
    print("Retrieving MMR...\n")
    search_query = state.question



    all_queries = state.sub_queries_str 

    all_retrieved_docs = []
    q_vectors = state.sub_queries_embedded

    num_docs_per_query = max(1, k_docs // len(q_vectors))
    print("\n\nStarting retrieval...\n\n")
    for i, q_vector in enumerate(q_vectors):


        retrieved_docs = vectorstore.max_marginal_relevance_search_by_vector(
            embedding=q_vector,
            k=num_docs_per_query,
            lambda_mult=lambda_mult,
            fetch_k=fetch_k
        )
        all_retrieved_docs.extend(retrieved_docs)
        print(f"Docs for query: {all_queries[i]}:\n")
        print(retrieved_docs)
        q_vector = []

    print("All docs:\n")
    print(all_retrieved_docs)
    unique_docs = {}
    for doc in all_retrieved_docs:
        unique_docs[doc.page_content] = doc
    print("\nUnique docs:\n")
    print(unique_docs)
    print(f"\nTam. Unique Docs: {len(unique_docs)}\n")
    docs = list(unique_docs.values())
    
    print("Retrieval finished.\n\n")
    proc_docs = []
    for doc in docs:
        print(doc)
        titulo = doc.metadata.get("titulo", "Sem título")
        arquivo = doc.metadata.get("arquivo_origem", "")
        print(f"Arq {arquivo}\n")
        url = f"https://sistemas.epagri.sc.gov.br/sedimob/consulta.action?subFuncao=consultaDiagnostico&cdEstrutura={arquivo.replace('.txt','')}&isEdicao=N&epagriTEC=S"
        descricao = _internal_extrair_descricao(doc.page_content)
        full_content = f"Title: {titulo}\n\nDescription: {descricao}"
        # title na metadata, como nas outras estratégias: só é lido na montagem
        # das fontes e na medição; a geração não muda
        proc_docs.append(Document(page_content=full_content, metadata={"source": url, "title": titulo}))
    
    new_history = state.chat_history
    if len(new_history)> 2:
        if isinstance(new_history[len(new_history)-1], AIMessage) and new_history[len(new_history)-2].content != search_query:
            new_history.append(HumanMessage(search_query))
        else:  
            if search_query!=new_history[len(new_history)-1].content:
                new_history.append(HumanMessage(search_query))
    else:
        new_history.append(HumanMessage(search_query))
    return {"documents": proc_docs, "chat_history": new_history, "search_method": "mmr"}

@monitor_recursos
def reset_answer(state: GraphState):
    return {"answer": "", "documents": [], "sources": [],"search_method": "similarity_threshold", "gen_lock": False}

@monitor_recursos
def resume_historico(state: GraphState):
    print("Resumindo histórico...\n")
    ##Montar o prompt
    history = []
    for i in state.chat_history:
        if isinstance(i,HumanMessage):
            history.append(f"User: '{i.content}'")
        elif isinstance(i,AIMessage):
            history.append(f"Assistant: '{i.content}'")
    formatted_hist = "\n".join(history)

    model_id = state.model_id
    chat = get_model_from_cache(model_id)
    prompt_template = ChatPromptTemplate.from_template(PROMPT_RESUMO_HISTORICO)
    chain = prompt_template.pipe(chat).pipe(StrOutputParser())
    # flag = True
    # embedder_hf = HuggingFaceEmbeddings(model=EMBEDDING_MODEL,model_kwargs={ 'device':'cpu'})
    # embedder = LangchainEmbeddingsWrapper(embeddings=embedder_hf)
    # while flag:
    with torch.no_grad():
        resp = chain.invoke({
            "historico": formatted_hist
        })
    if torch.cuda.is_available():
        torch.cuda.empty_cache()    
    if state.model_id=="gemma4:26b":
        fResp = _internal_extract_resposta_gemma(resp)
    elif state.model_id=="myllama32-vision-11b":
        fResp = _internal_extract_resposta_llama(resp)

        # data = []
        # data.append(
        #     {
        #         "reference_contexts": [formatted_hist],
        #         "response":fResp
        #     }
        # )
        # eval_data = EvaluationDataset.from_list(data)
        # evaluator_llm = LangchainLLMWrapper(langchain_llm=chat)
        # runconfig = RunConfig(max_workers=1)

        # try:
        #     results = evaluate(
        #         dataset=eval_data, 
        #         metrics=[
        #             SummarizationScore(llm=evaluator_llm)
        #         ],
        #         llm=evaluator_llm, 
        #         embeddings=embedder, 
        #         run_config=runconfig
        #     )
        #     print(results)
        # except Exception as e:
        #     print(f"    -> ERRO RAGAs: Falha ao executar 'evaluate': {e}")
        #     results = {}

        # print(fResp)
    new_history = []
    new_history.append(AIMessage(fResp))
    return {"chat_history": new_history}

@monitor_recursos
def verify_history(state: GraphState):
    print(f"\n\nTam chat_history: {len(state.chat_history)}\n\n")
    if len(state.chat_history) >= 1:
        return "yes"
    else:
        return "no"
    
@monitor_recursos
def verify_context(state:GraphState):
    print("Verificando contexto...\n")
    context = state.chat_history
    pergunta = state.question
    model_id = state.model_id
    chat = get_model_from_cache(model_id)
    prompt_template = ChatPromptTemplate.from_template(PROMPT_AVALIAR_CONTEXTO)
    chain = prompt_template.pipe(chat).pipe(StrOutputParser())
    with torch.no_grad():
        resp = chain.invoke({
            "contexto": context,
            "pergunta": pergunta
        })
    if torch.cuda.is_available():
        torch.cuda.empty_cache()    
    if state.model_id=="gemma4:26b":
        fResp = _internal_extract_resposta_gemma(resp)
    elif state.model_id=="myllama32-vision-11b":
        fResp = _internal_extract_resposta_llama(resp)
    # print(f"\n\nVERIFY CONTEXT: {fResp}\n\n")
    # PROMPT_AVALIAR_CONTEXTO responde 'yes'/'no'; checa a primeira palavra
    # para não confundir 'no' com palavras como 'not' ou 'know'.
    palavras = fResp.strip().lower().split()
    primeira = palavras[0].strip(".,;:!'\"*") if palavras else ""
    if primeira == "no":
        return {"chat_history": []}
    else:
        return {"chat_history": context}
    

@monitor_recursos
def generate_answer_without_history(state:GraphState):
    model_id = state.model_id
    chat = get_model_from_cache(model_id)

    question = state.question
    docs = state.documents
    
    all_content = "\n\n---\n\n".join([d.page_content for d in docs])
    

    print("Gerando resposta sem histórico...\n")
    modelo_anterior = "qwen3.5:9b"

    # Só manda descarregar se ele realmente estiver na VRAM
    if verificar_se_modelo_esta_ativo(modelo_anterior):
        print(f"Descarregando {modelo_anterior} para liberar espaço...")
        descarregar_modelo_ollama(modelo_anterior)
    else:
        print(f"O modelo {modelo_anterior} já não está na VRAM. Seguindo fluxo...")
    prompt_template = ChatPromptTemplate.from_template(PROMPT_ANSWER_WITHOUT_HISTORY)
    print(state.question)
    prompt_renderizado = prompt_template.format(pergunta=question, contexto=all_content)
    print("=== PROMPT ENVIADO AO OLLAMA ===")
    print(prompt_renderizado)
    print("================================")
    chain = prompt_template.pipe(chat).pipe(StrOutputParser())
    print(chain)
    gerado = False
    retry = 0
    max_retry = 5
    while not gerado and retry<=max_retry:
        resp = chain.invoke({
            "pergunta": question, 
            "contexto": all_content
        })
        print(f"Resposta Pré-Scrap:\n{resp}\n")
        if resp:
            gerado = True
        else:
            retry += 1
    

    if state.model_id=="gemma4:26b":
        fResp = _internal_extract_resposta_gemma(resp)
    elif state.model_id=="myllama32-vision-11b":
        fResp = _internal_extract_resposta_llama(resp)
    new_history = state.chat_history
    if isinstance(new_history[len(new_history)-1], AIMessage):
        new_history.pop(len(new_history)-1)
        new_history.append(AIMessage(fResp))
    else:
        new_history.append(AIMessage(fResp))
    return {"answer": fResp, "chat_history": new_history}

def verify_gen_lock(state: GraphState):
    if state.gen_lock:
        return "yes"
    else:
        return "no"

def gen_answer_state(state:GraphState):
    return

def gen_prev_hist(state:GraphState):
    return
@monitor_recursos
def generate_choice(state:GraphState):
    if state.gen_lock:
        return "end"
    resp = decide_to_generate(state)
    if resp=="no":
       if "yes" in verify_history(state):
            return "gen_fault"
       return "gen_wout_hist"
    elif resp=="no_docs_try_mmr":
        return "mmr"
    elif resp=="no_docs_try_sim":
        return "similarity"
    elif resp=="generate":
        if resp=="yes":
            return "generate"
        return "gen_wout_hist"
    elif resp=="end":
        return "end"
    
def gen_choice_state(state:GraphState):
    return

def verify_lock_state(state:GraphState):
    return

def gen_locker(state:GraphState):
    return {"gen_lock": True}








# def search_duckduck(state: GraphState):
#     pergunta = state.question

#     ferramenta = DuckDuckGoSearchResults()

#     results = ferramenta.invoke(f"site:https://sistemas.epagri.sc.gov.br/sedimob/ {pergunta}")

#     print(results)
