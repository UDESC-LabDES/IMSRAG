"""gen_answer_fault: recusa com mensagem fixa, sem chamar o LLM."""


def _llm_proibido(*args, **kwargs):
    raise AssertionError("gen_answer_fault não pode chamar o LLM na recusa")


def test_recusa_devolve_mensagem_fixa_sem_chamar_llm(gs, monkeypatch):
    monkeypatch.setattr(gs, "get_model_from_cache", _llm_proibido)
    monkeypatch.setattr(gs, "get_model_from_cache_gemma", _llm_proibido)
    estado = gs.GraphState(question="Why is the sky blue?", model_id="gemma4:26b",
                           search_method="mmr")

    saida = gs.gen_answer_fault(estado)

    assert saida["answer"] == gs.MENSAGEM_RECUSA
    assert saida["recusa"] is True
    assert saida["reprovada"] is False
    assert saida["search_method"] == "mmr"  # mantém a estratégia em que parou


def test_resposta_reprovada_e_entregue_e_marcada(gs, monkeypatch):
    monkeypatch.setattr(gs, "get_model_from_cache", _llm_proibido)
    estado = gs.GraphState(question="Why is the sky blue?", model_id="gemma4:26b",
                           search_method="mmr", answer="Because of Rayleigh scattering.")

    saida = gs.gen_answer_fault(estado)

    assert saida["answer"] == "Because of Rayleigh scattering."
    assert saida["reprovada"] is True
    assert saida["recusa"] is False
    assert saida["search_method"] == "Falha"


def test_mensagem_recusa_vem_do_prompts(gs):
    import prompts

    assert gs.MENSAGEM_RECUSA == prompts.MENSAGEM_RECUSA
    assert gs.MENSAGEM_RECUSA == ("No documents or sufficient context were found "
                                  "to answer this question.")
