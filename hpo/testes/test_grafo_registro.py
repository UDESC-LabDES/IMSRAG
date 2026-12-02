"""
O grafo de construir_grafo rodando de verdade, com vectorstore, LLM, grader e
revisão falsos: caminho, tempo por nó, latência, recusa, reprovada, T e o cache
limpo da validação.
"""

import pytest

PERGUNTA = "Why is the sky blue?"


class LojaPorEstrategia:
    """Cada estratégia de busca devolve documentos próprios (páginas A, B e C)."""

    def __init__(self):
        from langchain_core.documents import Document

        def docs(rotulo, pagina):
            return [Document(page_content=f"Text {rotulo} {i}.",
                             metadata={"titulo": f"Page {pagina}{i}", "arquivo_origem": ""})
                    for i in range(3)]

        self.rs1, self.rs2, self.rs3 = docs("RS1", "A"), docs("RS2", "B"), docs("RS3", "C")

    def similarity_search_with_score_by_vector(self, embedding, k=4, fetch_k=20, **kw):
        return [(d, 0.1 * i) for i, d in enumerate(self.rs1[:k])]

    def similarity_search_by_vector(self, embedding, k=4, fetch_k=20, **kw):
        return self.rs2[:k]

    def max_marginal_relevance_search_by_vector(self, embedding, k=4, fetch_k=20,
                                                lambda_mult=0.5, **kw):
        return self.rs3[:k]

    def _select_relevance_score_fn(self):
        return lambda distancia: 1.0 - distancia


class EmbedderFalso:
    def embed_query(self, texto):
        return [0.1, 0.2]


@pytest.fixture
def montar(gs, hpo, monkeypatch):
    """montar(notas={'RS1':..,'RS2':..,'RS3':..}, revisoes=[(cu, ar), ...])."""
    from langchain_core.language_models.fake import FakeListLLM

    def _montar(notas, revisoes=()):
        fila_revisoes = list(revisoes)
        monkeypatch.setattr(gs, "generate_new_query",
                            lambda prompt, model_id, original_question: "sub query")
        monkeypatch.setattr(gs, "verificar_se_modelo_esta_ativo", lambda nome: False)
        monkeypatch.setattr(gs, "get_model_from_cache",
                            lambda model_id: FakeListLLM(responses=["Air scatters blue light."]))
        monkeypatch.setattr(gs, "_notas_review",
                            lambda state, EMBEDDING_MODEL: fila_revisoes.pop(0))

        executor = hpo.ExecutorRAG(
            faiss_path="indice-falso", emb_switch=4, dataset="eli5", review=True,
            grading=hpo.ConfigGrading(cache_path=None, workers=1, votos=1),
            metrica_por_estagio={"limiares": "f1_contexto", "topk": "f1_contexto",
                                 "llm": "f1_contexto"},
        )
        monkeypatch.setitem(hpo._CACHE_VECTORSTORE, "indice-falso", LojaPorEstrategia())
        monkeypatch.setitem(hpo._CACHE_EMBEDDER, executor.embedding_model, EmbedderFalso())
        monkeypatch.setattr(executor, "instalar_llm", lambda params: None)

        executor.chamadas_grader = []

        def votar(pergunta, texto, prompt_txt, rotulo=""):
            executor.chamadas_grader.append(texto)
            nota = notas[next(r for r in ("RS1", "RS2", "RS3") if r in texto)]
            return nota, True, [nota], []

        executor.grading_node._votar = votar
        params = {**hpo.PARAMETROS_BASE, "threshold_similarity": 0.5, "k_docs": 12,
                  "fetch_k": 10, "grading_aprovacao": 0.6}
        return executor, executor.construir_grafo(params), params

    return _montar


INICIO = ["get_model", "reset_answer_field", "gen_subqueries", "retrieve_docs_threshold",
          "grading", "choice_gen"]
PAGINAS_A = ["Page A0", "Page A1", "Page A2"]


def _confere_tempos(saida):
    assert saida["latencia_s"] > 0
    for nome in set(saida["caminho"]):
        tempo = saida["tempos_nos"][nome]
        assert tempo["chamadas"] == saida["caminho"].count(nome)
        assert 0 <= tempo["soma_s"] <= saida["latencia_s"]


def test_resposta_aprovada_na_rs1(montar):
    executor, app, _ = montar({"RS1": 0.9, "RS2": 0.0, "RS3": 0.0}, revisoes=[(0.95, 0.95)])
    saida = executor.responder(app, PERGUNTA)

    assert saida["caminho"] == INICIO + ["gen_resp_without_hist", "review"]
    _confere_tempos(saida)
    assert saida["estrategia_final"] == "RS1"
    assert saida["recusa"] is False and saida["reprovada"] is False
    assert saida["veio_de_falha"] is False
    assert saida["titulos"] == PAGINAS_A
    assert saida["answer"] == "Air scatters blue light."
    assert (saida["nota_cu"], saida["nota_ar"]) == (0.95, 0.95)
    assert saida["aprovados_por_estrategia"] == [
        {"estrategia": "similarity_threshold", "titulos": PAGINAS_A}]
    assert saida["notas_avaliador"][0]["documentos"][0] == {"titulo": "Page A0", "nota": 0.9}


def test_recusa_quando_nenhuma_estrategia_aprova(montar, gs):
    executor, app, _ = montar({"RS1": 0.0, "RS2": 0.0, "RS3": 0.0})
    saida = executor.responder(app, PERGUNTA)

    assert saida["caminho"] == INICIO + ["retrieve_docs_sim", "grading", "choice_gen",
                                         "retrieve_docs_mmr", "grading", "choice_gen",
                                         "gen_response_fault"]
    _confere_tempos(saida)
    assert saida["answer"] == gs.MENSAGEM_RECUSA
    assert saida["recusa"] is True and saida["veio_de_falha"] is True
    assert saida["estrategia_final"] == "recusa" and saida["titulos"] == []
    assert "gen_resp_without_hist" not in saida["tempos_nos"]   # o gerador não foi chamado


def test_reprovada_que_sai_direto_para_end(montar):
    # revisão reprova a resposta da RS1; RS2 e RS3 não aprovam nada; o grafo vai
    # a END sem passar por gen_answer_fault
    executor, app, _ = montar({"RS1": 0.9, "RS2": 0.0, "RS3": 0.0}, revisoes=[(0.1, 0.1)])
    saida = executor.responder(app, PERGUNTA)

    assert saida["caminho"] == INICIO + ["gen_resp_without_hist", "review",
                                         "retrieve_docs_sim", "grading", "choice_gen",
                                         "retrieve_docs_mmr", "grading", "choice_gen"]
    assert saida["n_docs"] == 0 and saida["search_method"] == "mmr"
    assert saida["reprovada"] is True and saida["recusa"] is False
    assert saida["estrategia_final"] == "reprovada"
    assert saida["titulos"] == PAGINAS_A          # T: os da última geração
    assert saida["revisoes"] == [{"estrategia": "similarity_threshold", "nota_cu": 0.1,
                                  "nota_ar": 0.1, "aprovada": False}]


def test_reprovada_pelo_ramo_else_de_gen_answer_fault(montar):
    executor, app, _ = montar({"RS1": 0.0, "RS2": 0.0, "RS3": 0.9}, revisoes=[(0.1, 0.1)])
    saida = executor.responder(app, PERGUNTA)

    assert saida["caminho"][-3:] == ["gen_resp_without_hist", "review", "gen_response_fault"]
    assert saida["reprovada"] is True and saida["search_method"] == "Falha"
    assert saida["titulos"] == ["Page C0", "Page C1", "Page C2"]


@pytest.mark.parametrize("limpo, chamadas_esperadas", [(True, 6), (False, 3)])
def test_cache_limpo_a_cada_pergunta_na_validacao(montar, hpo, limpo, chamadas_esperadas):
    from test_recusa_metricas import _BERTScoreFixo

    executor, _, params = montar({"RS1": 0.9, "RS2": 0.0, "RS3": 0.0},
                                 revisoes=[(0.95, 0.95)] * 2)
    executor.bertscore = _BERTScoreFixo()
    cache_da_busca = executor.grading_node.cache
    item = {"type": "pergunta_curta", "level": "-", "question": PERGUNTA, "answer": "x",
            "answers": ["Blue light scatters more."], "gold_sets": [["Page A0"]],
            "supporting_titles": ["Page A0"]}
    objetivo = hpo.criar_funcao_objetivo(
        executor, [{**item, "id": "q1"}, {**item, "id": "q2"}], rotulo="validacao",
        contexto={"param_otimizado": None}, cache_limpo_por_pergunta=limpo)

    _, resumo = objetivo(params)

    # mesma pergunta duas vezes: com o cache limpo, o grader avalia de novo
    assert len(executor.chamadas_grader) == chamadas_esperadas
    assert executor.grading_node.cache is cache_da_busca   # devolvido no fim
    assert resumo["cache_limpo_por_pergunta"] is limpo
    latencia = resumo["latencia"]
    assert latencia["total"]["n"] == 2 and latencia["total"]["p90_s"] >= latencia["total"]["mediana_s"]
    assert set(latencia["por_estrategia"]) == {"RS1"}
    pergunta = resumo["perguntas"][0]
    assert pergunta["resposta"] == "Air scatters blue light."
    assert pergunta["resposta_curta"] and pergunta["caminho"] and pergunta["tempos_nos"]


def test_percentil(hpo):
    assert hpo.percentil([], 0.5) is None
    assert hpo.percentil([3.0], 0.9) == 3.0
    assert hpo.percentil([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert hpo.percentil(list(range(11)), 0.9) == pytest.approx(9.0)
