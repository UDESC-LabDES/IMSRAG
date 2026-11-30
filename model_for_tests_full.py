from functools import partial

from GraphState_full import GraphState, monitor_recursos, verify_lock_state, verify_gen_lock, gen_locker, gen_answer_state
from GraphState_full import gen_answer_fault, generate_answer_node, generate_answer_without_history, generate_choice, gen_choice_state
from GraphState_full import reset_answer, create_model_node, decide_to_generate, resume_historico, grading_node, review_answer_node, verify_history, verify_context
from GraphState_full import retrieve_docs_similarity_node, retrieve_docs_similarity_threshold_node, retrieve_docs_mmr_node, gen_prev_hist, review_state, gerar_sub_queries
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from IPython.display import Image
from langchain_community.vectorstores import FAISS
from bert_score import BERTScorer
import tracemalloc
import sys
import uuid

import nest_asyncio
nest_asyncio.apply()

RAG_APP = None

# ==============================================================================
# DEFINIÇÕES 
# ==============================================================================
# EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
# EMBEDDING_MODEL = "intfloat/multilingual-e5-large" 
# DEFAULT_LLM_MODEL = "google/gemma-2-9b-it"
# DEFAULT_LLM_MODEL = "meta-llama/Llama-3.2-11B-Vision-Instruct"
# FAISS_PATH = "back/bd/faiss_v1" #V1_all-mpnet-base-v2)
# FAISS_PATH = "back/bd/faiss_index_com_chunking_intfloatmultilingual-e5-large"  #Bd com embedding model diferente com chunking (multilingual-e5-large) ==== V1_multilingual-e5-large
# FAISS_PATH = "back/bd/faiss_index_com_chunking,pior_que_o_outro-mpnet-base-v2" #Bd com chunking e all-mpnet-base-v2 ===== V3_all-mpnet-base-v2
# FAISS_PATH = "back/bd/faiss_index_sem_chunking-mpnet-base-v2" #Bd sem chunking, V2_all-mpnet-base-v2


# ==============================================================================
# CONSTRUÇÃO E EXECUÇÃO DO GRAFO
# ==============================================================================

@monitor_recursos
def _constroeGrafo(switch_faiss: int, k_docs: int):
    """
    Função que constroi o grafo de execução do RAG
    """
    match switch_faiss:
        case 1:
            FAISS_PATH = "bd/faiss_v1" #V1_all-mpnet-base-v2)
            EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
        case 2:
            FAISS_PATH = "bd/faiss_index_com_chunking,pior_que_o_outro-mpnet-base-v2" #Bd com chunking e all-mpnet-base-v2 ===== V3_all-mpnet-base-v2
            EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
        case 3:
            FAISS_PATH = "bd/faiss_index_sem_chunking-mpnet-base-v2" #Bd sem chunking, V2_all-mpnet-base-v2
            EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
        case 4:
            EMBEDDING_MODEL = "intfloat/multilingual-e5-large" 
            FAISS_PATH = "bd/faiss_index_com_chunking_intfloatmultilingual-e5-large"  #Bd com embedding model diferente com chunking (multilingual-e5-large) ==== V1_multilingual-e5-large
    embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={'device':'cpu'})
    try:
        vectorstore = FAISS.load_local(FAISS_PATH, embeddings=embedder, allow_dangerous_deserialization=True)
    except Exception as e:
        print(f"ERRO: Não foi possível carregar o índice FAISS de '{FAISS_PATH}'. {e}")
    retrieve_docs_with_args = partial(retrieve_docs_similarity_node,vectorstore=vectorstore, k_docs=k_docs,fetch_k=50)
    retrieve_docs_with_args_sim_threshold = partial(retrieve_docs_similarity_threshold_node,vectorstore=vectorstore, k_docs=k_docs, threshold=0.9,fetch_k=50)
    retrieve_docs_with_args_mmr = partial(retrieve_docs_mmr_node, vectorstore=vectorstore, k_docs=k_docs, fetch_k=50,lambda_mult=0.5)
    review_w_args = partial(review_answer_node, EMBEDDING_MODEL=EMBEDDING_MODEL)
    grading_w_args = partial(grading_node,EMBEDDING_MODEL=EMBEDDING_MODEL)
    gen_subqueries_w_args = partial(gerar_sub_queries, EMBEDDING_MODEL=EMBEDDING_MODEL)


    workflow = StateGraph(GraphState)

    workflow.add_node("get_model", create_model_node)
    workflow.add_node("retrieve_docs_sim", retrieve_docs_with_args)
    workflow.add_node("grading", grading_w_args)
    workflow.add_node("generate_answer", generate_answer_node, defer=True)
    workflow.add_node("retrieve_docs_threshold", retrieve_docs_with_args_sim_threshold)
    workflow.add_node("retrieve_docs_mmr", retrieve_docs_with_args_mmr)
    workflow.add_node("reset_answer_field", reset_answer)
    workflow.add_node("gen_response_fault", gen_answer_fault)
    workflow.add_node("gen_subqueries", gen_subqueries_w_args)
    # workflow.add_node("resume_history", resume_historico)
    workflow.add_node("gen_resp_without_hist", generate_answer_without_history, defer=True)
    # workflow.add_node("verify_context", verify_context)
    workflow.add_node("choice_gen", gen_choice_state, defer=True)
    # workflow.add_node("verify_lock", verify_lock_state)
    # workflow.add_node("locker", gen_locker)
    # workflow.add_node("answer_state", gen_answer_state)
    # workflow.add_node("ver_hist", gen_prev_hist)
    workflow.add_node("review", review_state)


    workflow.add_edge(START, "get_model")
    workflow.add_edge("get_model", "reset_answer_field")
    workflow.add_edge("reset_answer_field", "gen_subqueries")
    # workflow.add_conditional_edges(
    #     "reset_answer_field",
    #     verify_history,
    #     {"yes": "resume_history","no": "choice_gen"}
    # )
    #workflow.add_edge("resume_history", "verify_context")
    #workflow.add_edge("verify_context", "choice_gen")
    workflow.add_edge("gen_subqueries", "retrieve_docs_threshold")
    workflow.add_edge("retrieve_docs_threshold", "grading")
    workflow.add_edge("grading", "choice_gen")

    workflow.add_conditional_edges(
        "choice_gen",
        generate_choice,
        {"gen_fault": "gen_response_fault", "gen_wout_hist": "gen_resp_without_hist", "mmr": "retrieve_docs_mmr", "similarity": "retrieve_docs_sim", "generate": "gen_resp_without_hist", "end":END}
    )

    # workflow.add_conditional_edges(
    #     "verify_lock",
    #     verify_gen_lock,
    #     {"yes": END, "no": "answer_state"}
    # )

    workflow.add_edge("retrieve_docs_mmr", "grading")
    workflow.add_edge("retrieve_docs_sim", "grading")

    # workflow.add_conditional_edges(
    #     "answer_state",
    #     decide_to_generate,
    #     {"generate": "gen_resp_without_hist", "no_docs_try_mmr": "retrieve_docs_mmr", "no_docs_try_sim": "retrieve_docs_sim", "no": "gen_response_fault"}
    # )

    # workflow.add_conditional_edges(
    #     "ver_hist",
    #     verify_history,
    #     {"yes": "generate_answer", "no":"gen_resp_without_hist"}
    # )

    # workflow.add_edge("generate_answer", "review")
    workflow.add_edge("gen_resp_without_hist", "review")

    workflow.add_conditional_edges(
        "review",
        review_w_args,
        {"não": "gen_response_fault", "MMR": "retrieve_docs_mmr", "Similarity": "retrieve_docs_sim", "sim": END}
    )

    workflow.add_edge("gen_response_fault", END)


    ###Testes de busca
    # workflowTestesFAISS = StateGraph(GraphState)
    # workflowTestesFAISS.add_node("create", create_model_node)
    # workflowTestesFAISS.add_node("sim", retrieve_docs_with_args)
    # workflowTestesFAISS.add_node("thr", retrieve_docs_with_args_sim_threshold)
    # workflowTestesFAISS.add_node("mmr", retrieve_docs_with_args_mmr)
    # workflowTestesFAISS.add_edge(START, "create")
    # workflowTestesFAISS.add_edge("create", "sim")
    # workflowTestesFAISS.add_edge("sim", "thr")
    # workflowTestesFAISS.add_edge("thr", "mmr")
    # workflowTestesFAISS.add_edge("mmr", END)

    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    
    return app

@monitor_recursos
def initialize_model(emb:int, k_docs:int):
    """
    Função pública para ser chamada UMA VEZ no início da aplicação Flask.
    Ela carrega o modelo na memória.
    """
    global RAG_APP
    if RAG_APP is None:

        # print("Construindo o grafo e carregando o modelo... Isso pode levar alguns minutos.")
        
        RAG_APP = _constroeGrafo(emb,k_docs)
        
        print("Modelo e grafo carregados com sucesso!")
        try:
            img_data = RAG_APP.get_graph().draw_mermaid_png(max_retries=5, retry_delay=2.0)
            with open("graph_final.png", "wb") as f:
                f.write(img_data)
            Image(img_data)
            # print(RAG_APP.get_graph().draw_mermaid())
            print("Grafo visual salvo como 'graph_final.png'")
        except Exception as e:
            print(f"Não foi possível gerar a imagem do grafo: {e}")

@monitor_recursos
def search(pergunta: str, thread_id: str, model:int):
    """
    Função que envia a pergunta pro RAG e retorna a resposta resultante do RAG.
    """

    if RAG_APP is None:
        raise RuntimeError("O modelo não foi inicializado. Chame a função initialize_model() antes de usar a busca.")
    
    # print(f"Processando pergunta para a thread: {thread_id}")
    match model:
        case 1: 
            DEFAULT_LLM_MODEL = "gemma4:26b"
        case 2:
            DEFAULT_LLM_MODEL = "myllama32-vision-11b"

    initial_input = {
        "question": pergunta, 
        "model_id": DEFAULT_LLM_MODEL
    }

    config = {"configurable": {"thread_id": thread_id},"recursion_limit": 100}
    final_state = RAG_APP.invoke(initial_input, config)
    final_answer = "\n"
    final_answer += final_state.get('answer', 'Nenhuma resposta foi gerada.')
    final_answer += "\n"
    source = final_state.get('sources', [])
    sources = ""
    for s in source:
        sources += "\n"
        sources += s.get('url')
        sources += "\n"
    histories = final_state.get('chat_history', None)
    history = ""
    for i, h in enumerate(histories):
        history += f"\n{i} Pergunta\n"
        history += h.content
        history += "\n"
    s_method = final_state.get('search_method', None)
    print(f"Sources (finals):\n{sources}")
    return {"answer": final_answer, "sources": sources, "history": history, "search_method": s_method, "question": pergunta}

def calculate_bert(num_model: int, resposta_modelo: str, ground_truth: str):
    if num_model == 0:
        BERT_MODEL_NAME = "FacebookAI/xlm-roberta-large"

        scorer = BERTScorer(
            model_type=BERT_MODEL_NAME,
            num_layers=17,
            lang="pt",
            rescale_with_baseline=False,
            device="cpu"
        )
    elif num_model == 1:
        BERT_MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
        scorer = BERTScorer(
            model_type=BERT_MODEL_NAME,
            num_layers=12,
            lang="pt",
            rescale_with_baseline=False,
            device="cpu"
        )        
    else:
        print("Insira um numero válido (0 ou 1) para modelo BertScorer!\n")
        return -1.0,-1.0,-1.0
    


    scorer._tokenizer.model_max_length = 512
    scorer._model.config.max_position_embeddings = 512 

    precision, recall, f1_score = scorer.score([resposta_modelo], [ground_truth])

    return precision, recall, f1_score




from huggingface_hub import login
login("token")

tracemalloc.start()

p1 = "Como deve ser realizado o manejo da água no cultivo do arroz irrigado, considerando o estado de Santa Catarina?"
p2 = "Como o clima no litoral de Santa Catarina pode interferir na colheita do arroz?"
p3 = "Há uma discussão importante sobre o cultivo da soca no arroz. O que seria mais adequado, considerando produtividade e receita para o produtor?"
p5 = "Quais os principais problemas fitossanitários no cultivo do arroz irrigado, incluindo pragas, doenças e plantas daninhas? "


p7 = "Quais as vantagens do transplante de mudas no cultivo do arroz em SC?"


p9 = "Quais os problemas relacionados ao uso de água dos rios para o cultivo do arroz irrigado em SC?"


p13 = "Como realizar o manejo de pragas do armazenamento de sementes e grãos de arroz?"

p14 = "Quais as características da produtividade do cultivo da soca na cultura do arroz em SC?"


perguntas = []
# perguntas.append(p1)
# perguntas.append(p2)
# perguntas.append(p3)
perguntas.append(p5)
# perguntas.append(p7)
# perguntas.append(p9)
# perguntas.append(p13)
# perguntas.append(p14)

r1 = """
O manejo da água no arroz irrigado em Santa Catarina segue princípios técnicos bem estabelecidos pela Epagri. 
1) Planejamento e preparo do solo: Realizar nivelamento preciso do talhão, essencial no sistema irrigado. Áreas bem niveladas permitem: lâmina uniforme, menor consumo de água, melhor controle de plantas daninhas, eficiência no uso de fertilizantes. 
2) Entrada da água na lavoura: Em SC, recomenda‑se entrar com água cedo, geralmente entre 15 a 25 dias após a emergência (DAE), dependendo do cultivar e da infestação de plantas daninhas. A lâmina inicial deve ser rasteira (2 a 5 cm) para favorecer o perfilhamento e evitar sufocamento. Após adaptação das plantas, estabilizar lâmina entre 5 e 10 cm. 
3) Manutenção da lâmina durante o desenvolvimento: Recomendações típicas para SC: Perfilhamento: lâmina baixa e estável (5–7 cm). Emborrachamento e florescimento: lâmina constante entre 7–12 cm (fase mais sensível ao estresse hídrico). Grão leitoso a farináceo: manter água sem grandes oscilações para evitar esterilidade e queda de produtividade. Importante: Evitar variações bruscas, drenagens acidentais, entrada de água fria de rios no início da manhã (piora a brusone). 
4) Drenagem: A drenagem é estratégica e deve ser planejada: Pré-colheita: de 10 a 15 dias antes da colheita para diminuir umidade do solo e facilitar a operação. Correções de manejo: quando necessário para aplicação de fertilizantes ou controle de plantas daninhas específicas. Evitar drenagens completas durante o ciclo, pois favorecem plantas daninhas e reduzem eficiência de nitrogênio. 
5) Qualidade da água: Em SC, muitas lavouras recebem água de rios frios da serra: No início do ciclo isso pode causar choque térmico, pelos atrasos no desenvolvimento. Recomendação: Evitar entrada de água fria em horários de menor temperatura (manhã cedo). Priorizar entrada de água nas horas mais quentes do dia. 
6) Infraestrutura de irrigação: Em SC é comum o uso de: barragens pequenas, açudes, derivações de rios serranos. Aspectos importantes: garantir bom dimensionamento de canais, evitar perdas por infiltração e vazamentos, manter comportas e drenos sempre funcionais. 
7) Integração água x manejo de plantas daninhas A lâmina contínua é uma das principais ferramentas contra: capim‑arroz, tiriricas, arroz‑daninho. Se a lâmina falha, há germinação explosiva dessas infestantes. 
"""

r2 = """
O clima do litoral de Santa Catarina exerce influência direta sobre a colheita do arroz irrigado, porque essa fase depende de condições ambientais estáveis para garantir qualidade de grãos, baixo índice de perdas e operação adequada das máquinas. Os principais efeitos são: 
1. Chuvas frequentes no verão e início do outono: A colheita do arroz em SC ocorre geralmente entre fevereiro e abril, período em que ainda há alta frequência de chuvas no litoral. Isso pode causar atraso da colheita, pois a colheitadeira não opera bem em solo encharcado; germinação na panícula se as chuvas são persistentes em arroz maduro; perdas por acamamento, quando a planta cai devido à saturação do solo e ventos; e maior incidência de fungos, piorando a qualidade industrial. 
2. Alta umidade relativa do ar: O litoral catarinense costuma ter umidade acima de 80%, especialmente no fim do verão. Isso provoca dificuldade para atingir a umidade ideal do grão (entre 18% e 21% para colheita), necessidade de maior uso de secadores, aumentando custos, e risco de manchas e deterioração quando o arroz permanece muito tempo no campo. 
3. Neblina e ausência de insolação Dias nublados e com pouco sol retardam a seca natural das panículas, gerando atrasos na operação da colheitadeira e maior risco de perdas por arrozeira passada do ponto. 
4. Ventos fortes do litoral: Ventos da costa podem derrubar panículas maduras, aumentando perdas na pré-colheita, e dificultar a operação de colhedoras em áreas com solo instável. 
5. Temperaturas amenas no final do ciclo: Se o fim do ciclo coincide com frentes frias, pode ocorrer maturação mais lenta, atraso na secagem natural dos grãos e maior vulnerabilidade às doenças tardias, especialmente fungos de espiga.
"""

r3 = """
O cultivo da soca (ratoon crop) no arroz, ou seja, a produção de uma segunda safra a partir da rebrota após a colheita principal, é uma prática conhecida, mas que exige análise criteriosa, porque não é sempre a opção mais vantajosa para o produtor. A adequação depende de fatores agronômicos, econômicos e de manejo. 
1. Quando o cultivo da soca pode ser vantajoso? A soca é considerada adequada quando a lavoura inicial teve alta produtividade, pois áreas que colheram acima de 8 t/ha tendem a apresentar rebrota mais vigorosa e maior potencial produtivo; a colheita da safra principal foi precoce, garantindo maior tempo para enchimento da soca antes de condições climáticas desfavoráveis; o arroz recebeu bom manejo de fertilidade, especialmente nitrogênio e potássio, permitindo boa rebrota com baixo custo adicional; o controle de plantas daninhas, pragas e doenças foi eficiente, já que a soca herda o estado sanitário da lavoura mãe; e o custo de produção da soca é baixo, normalmente entre 30 e 40% do custo da lavoura principal, resultando em boa relação benefício/custo. 
2. Quando a soca não é recomendada? Normalmente não compensa quando a colheita da safra principal ocorre tarde, pois colheitas após março expõem a soca a baixa radiação e temperaturas mais baixas; a lavoura apresentou alta infestação de arroz‑daninho, agravando problemas e afetando a qualidade dos grãos; há alta incidência de brusone, já que a rebrota é muito suscetível e fungicidas raramente tornam o sistema rentável; a produtividade potencial da soca é inferior a 2,5–3,0 t/ha, o que geralmente não cobre custos; ou o mercado está com preços baixos, já que a soca tende a ter qualidade industrial inferior. 
3. Quanto à produtividade e à receita, a soca produz em média 40–60% da produção da lavoura mãe (por exemplo, 8 t/ha resultando em 3 a 5 t/ha), com custo muito menor, cerca de 35% da safra principal. Assim, a receita líquida da soca pode ser positiva desde que a produtividade inicial seja alta, a colheita seja precoce e não haja forte pressão de plantas daninhas ou doenças. 
Quando esses fatores se alinham, a soca pode elevar a rentabilidade anual por hectare sem necessidade de novo plantio, o que constitui seu principal atrativo, além de evitar a resistência à ação de pesticidas, principalmente herbicidas, intensificada pelo cultivo da soca. 
"""

r5 = "Os principais problemas fitossanitários do arroz irrigado — considerando pragas, doenças e plantas daninhas — são bem conhecidos e amplamente documentados por instituições como Embrapa, IRGA e Epagri. Pragas importantes do arroz irrigado: o bicheira-da-raiz (Oryzophagus oryzae), uma das pragas mais relevantes no Sul do Brasil, cujas larvas atacam raízes e são favorecidas por manejo inadequado da água; a lagarta‑militar (Spodoptera frugiperda), que danifica panículas e grãos em formação; a broca‑da-cana (Diatraea saccharalis), que perfura colmos, reduz o fluxo de nutrientes e causa quebramento de plantas e o percevejo-do-grão (Oebalus spp.), que compromete o enchimento dos grãos e pode causar esterilidade parcial. Principais doenças do arroz irrigado: brusone (Pyricularia oryzae), considerada a doença mais importante da cultura no Brasil, atacando folhas, nós e panículas e causando perdas severas; manchas foliares, como a mancha‑parda (Bipolaris oryzae), que reduzem área fotossintética e são favorecidas por alta umidade; podridão da bainha (Sarocladium oryzae), que afeta bainhas e pode comprometer o espigamento. Plantas daninhas mais problemáticas: capim‑arroz (Echinochloa spp.), principal daninha da cultura, altamente competitiva e frequentemente resistente a herbicidas; azevém (Lolium multiflorum), problemático em sistemas de rotação pela facilidade de resistência; buva (Conyza spp.), cada vez mais presente em áreas de pousio e com alta resistência; arroz vermelho ou arroz‑daninho (Oryza sativa), muito competitivo e difícil de controlar pela semelhança com a cultura, causando perdas e contaminação de grãos; e cyperáceas, como tiriricas e junquinhos (Cyperus spp.), comuns em ambientes úmidos e difíceis de eliminar após o estabelecimento da lavoura. ",


r7 = """
- Forte redução da quantidade de sementes necessária por hectare. 
- Alta eficiência do controle de plantas daninhas e indesejadas. 
- Maior controle da população e alta homogeneidade da distribuição de plantas na lavoura. 
- Maior capacidade de inativação do banco de sementes, reduzindo a infestação por plantas daninhas na implantação da lavoura de arroz.
"""


r9 = """
PROBLEMAS RELACIONADOS AO USO DE ÁGUA DOS RIOS: Nas estiagens, além dos conflitos pelo uso da água entre irrigantes, há conflitos com outros usos, como o  abastecimento urbano e industrial. Os conflitos podem ainda ser agravados pela qualidade da água. No Litoral Sul, muitos rios têm a qualidade da água comprometida pelas atividades da mineração do carvão e também pela poluição industrial. Outro problema de qualidade da água, nas áreas mais próximas ao litoral, é a alta salinidade proveniente da intrusão da cunha salina nos rios. O excesso de sais dissolvidos na água de irrigação, além de ser fator de salinização do solo, prejudica diretamente a cultura do arroz, pois a planta tolera apenas moderadamente o excesso de sais. A água de boa qualidade deve conter menos de 0,5g/L de sais solúveis, o que corresponde a uma condutividade elétrica de 0,75mS/cm (miliSiemens por centímetro) ou 0,75mmhos/cm (milimhos por centímetro). Em épocas de elevadas demandas hídricas e baixa precipitação pluviométrica, alguns rios de Santa Catarina apresentam salinização das águas nos trechos próximos ao mar, chegando a concentrações muito altas de sais (maiores que 15mS/cm).
"""





r13 = """
Para minimizar os problemas relacionados à ocorrência de pragas durante o armazenamento, é necessário:
- Realizar a limpeza (recolher e queimar os resíduos) e a higienização (pulverização de água sanitária a 50% nas paredes) antes do enchimento dos armazéns.
- Aplicar de terra de diatomáceas (pó inerte) no enchimento dos armazéns. 
- Monitorar diariamente a ocorrência de pragas.
Caso constatada a presença de pragas, se possível, realizar a movimentação da massa de grãos ou o expurgo. Este último deve ser feito de acordo com as recomendações descritas na bula do produto.
"""

r14 = """
A qualidade de colheita da safra principal afeta diretamente o potencial produtivo da soca, sendo importante evitar o trânsito excessivo de máquinas na lavoura, para reduzir o amassamento das plantas que irão rebrotar. A colheita em períodos com alta precipitação pluviométrica deve ser evitada, pois causa a destruição das plantas e consequentemente o estabelecimento deficitário da lavoura de soca.
PRODUTIVIDADE DA SOCA:
A variação de produtividade nos cultivos de soca pode ser intensa, inclusive em um mesmo município, conforme verificado no Litoral Norte de Santa Catarina, na safra 2019/2020. Isso demonstra a grande dependência a diversos fatores, que interferem diretamente no resultado de produção.
O ciclo e produtividade do cultivo da soca estão relacionados com o manejo da resteva, empregado logo após a colheita da safra principal. Recomenda-se realizar a roçada da resteva, ou o seu amassamento com uso de rodas de ferro acopladas ao trator ou com o rolo amassador. Quando a colheita principal for realizada após fevereiro, é interessante que se mantenha a resteva intacta, o que proporciona um encurtamento no ciclo da soca, possibilitando a colheita ainda em tempo hábil.
"""



respostas = []
# respostas.append(r1)
# respostas.append(r2)
# respostas.append(r3)
respostas.append(r5)
# respostas.append(r7)
# respostas.append(r9)
# respostas.append(r13)
# respostas.append(r14)



initialize_model(4,30) #multilingual
for i in range(1):
  thread_id=str(uuid.uuid4())
  resp = search(pergunta=perguntas[i], thread_id=thread_id, model=1)#llama
  print("Resposta do modelo:\n")
  print(resp)

  print("Ground-Truth:\n")
  print(respostas[i])

  p_r, r_r, f1_r = calculate_bert(0, resp["answer"], respostas[i])
  p_t, r_t, f1_t = calculate_bert(1, resp["answer"], respostas[i])

  print("Roberta: Precision = " )
  print(p_r)
  print("Recall = ")
  print(r_r)
  print("F1 = ")
  print(f1_r)
  print("\n")
  print("\n\nTimbau: Precision = " )
  print(p_t)
  print("Recall = ")
  print(r_t)
  print("F1 = ")
  print(f1_t)
  print("\n")


print("-----------------------FIM DA EXEC ------------------------------------------\n")
