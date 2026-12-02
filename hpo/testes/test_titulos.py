"""Toda estratégia de recuperação entrega documentos com título da página."""

import pytest

from conftest import LojaFalsa


def _estado(gs):
    return gs.GraphState(question="q", model_id="gemma4:26b",
                         sub_queries_embedded=[[0.1, 0.2]], sub_queries_str=["q"])


def _titulos(saida):
    return [d.metadata.get("title") for d in saida["documents"]]


def test_rs1_limiar_corrigido_do_hpo(gs, hpo, documentos_kilt):
    saida = hpo._retrieve_threshold_corrigido(
        _estado(gs), vectorstore=LojaFalsa(documentos_kilt), threshold=0.5,
        k_docs=3, fetch_k=10)
    assert saida["documents"], "o limiar 0.5 deveria aprovar os três documentos"
    assert _titulos(saida) == ["Page 0", "Page 1", "Page 2"]


def test_rs2_similaridade(gs, documentos_kilt):
    saida = gs.retrieve_docs_similarity_node(
        _estado(gs), vectorstore=LojaFalsa(documentos_kilt), k_docs=3, fetch_k=10)
    assert _titulos(saida) == ["Page 0", "Page 1", "Page 2"]


def test_rs3_mmr(gs, documentos_kilt):
    saida = gs.retrieve_docs_mmr_node(
        _estado(gs), vectorstore=LojaFalsa(documentos_kilt), k_docs=3, fetch_k=10,
        lambda_mult=0.5)
    assert _titulos(saida) == ["Page 0", "Page 1", "Page 2"]


@pytest.mark.parametrize("metadata, texto, esperado", [
    ({"title": "Page A"}, "Title: outro\n\nDescription: x", ("Page A", True)),
    ({"titulo": "Page B"}, "x", ("Page B", True)),
    ({"source": "url"}, "Title: Page C\n\nDescription: x", ("Page C", False)),
    ({}, "Título: Página D\n\nDescrição: x", ("Página D", False)),
    ({}, "sem rótulo", ("", False)),
])
def test_titulo_do_documento(hpo, metadata, texto, esperado):
    from langchain_core.documents import Document

    assert hpo.titulo_do_documento(Document(page_content=texto, metadata=metadata)) == esperado
