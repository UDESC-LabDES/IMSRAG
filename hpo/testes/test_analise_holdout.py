"""analise_holdout.py com dados sintéticos: um par com diferença clara e um sem."""

import json
import random

import pytest

import analise_holdout as ah


def _linha(configuracao, valores, timestamp):
    return {"rotulo": "validacao", "configuracao": configuracao, "timestamp": timestamp,
            "perguntas": [{"id": f"q{i}", **v} for i, v in enumerate(valores)]}


@pytest.fixture
def jsonl(tmp_path):
    rng = random.Random(7)
    n = 60
    producao = [{"f1_contexto": rng.uniform(0.1, 0.5), "bertscore": rng.uniform(0.0, 0.3),
                 "rouge_l": rng.uniform(0.1, 0.3)} for _ in range(n)]
    # felipe: idêntico à produção (sem diferença nenhuma)
    felipe = [dict(v) for v in producao]
    # otimizado: F1 de contexto claramente maior; BERTScore só com ruído simétrico
    otimizado = [{"f1_contexto": v["f1_contexto"] + 0.2 + rng.uniform(-0.02, 0.02),
                  "bertscore": v["bertscore"] + rng.choice([-1, 1]) * rng.uniform(0, 0.01),
                  "rouge_l": v["rouge_l"]} for v in producao]
    otimizado[0]["erro"] = "timeout"   # sai do par
    caminho = tmp_path / "avaliacoes_teste.jsonl"
    linhas = [_linha("producao", producao, 1), _linha("felipe", felipe, 2),
              _linha("otimizado", [{"f1_contexto": 0.0}] * n, 3),   # versão antiga
              _linha("otimizado", otimizado, 4),                    # a mais recente vale
              {"rotulo": "hpo", "perguntas": []}]
    caminho.write_text("\n".join(json.dumps(l) for l in linhas), encoding="utf-8")
    return caminho


def _linha_de(linhas, a, b, metrica):
    return next(l for l in linhas if (l["config_a"], l["config_b"], l["metrica"]) == (a, b, metrica))


def test_par_com_diferenca_clara(jsonl):
    linhas = ah.analisar(ah.carregar([str(jsonl)]), metricas=("f1_contexto", "bertscore"),
                         reamostragens=2000)
    l = _linha_de(linhas, "producao", "otimizado", "f1_contexto")
    assert l["n"] == 59 and l["n_excluidas_por_erro"] == 1
    assert l["delta"] == pytest.approx(0.2, abs=0.01)
    assert l["ic_inferior"] > 0.15 and l["ic_superior"] < 0.25
    assert l["p_wilcoxon"] < 1e-6 and l["p_holm"] < 0.05
    b = _linha_de(linhas, "producao", "otimizado", "bertscore")
    assert b["p_holm"] >= b["p_wilcoxon"]   # Holm nunca diminui o p
    assert ah.decidir(linhas)["substitui"] is True


def test_par_sem_diferenca(jsonl):
    linhas = ah.analisar(ah.carregar([str(jsonl)]), metricas=("f1_contexto", "bertscore",
                                                             "rouge_l"),
                         reamostragens=2000)
    for metrica in ("f1_contexto", "bertscore", "rouge_l"):
        l = _linha_de(linhas, "producao", "felipe", metrica)
        assert l["delta"] == 0.0 and l["n_zeros"] == l["n"] == 60
        assert (l["ic_inferior"], l["ic_superior"]) == (0.0, 0.0)
        assert l["p_wilcoxon"] == 1.0


def test_holm():
    assert ah.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
    assert ah.holm({"a": 0.03, "b": 0.02}) == {"b": 0.04, "a": 0.04}   # monotônico


def test_regra_nao_substitui_se_piora_a_outra():
    linhas = [
        {"config_a": "producao", "config_b": "otimizado", "metrica": "f1_contexto",
         "principal": True, "delta": 0.1, "p_holm": 0.01},
        {"config_a": "producao", "config_b": "otimizado", "metrica": "bertscore",
         "principal": True, "delta": -0.05, "p_holm": 0.03},
    ]
    assert ah.decidir(linhas) == {"substitui": False, "melhora": ["f1_contexto"],
                                  "piora": ["bertscore"]}


def test_cli_grava_markdown_e_csv(jsonl, tmp_path):
    md, csv = tmp_path / "h.md", tmp_path / "h.csv"
    decisao = ah.main(["--logs", str(jsonl), "--saida-md", str(md), "--saida-csv", str(csv),
                       "--metricas", "rouge_l", "--reamostragens", "500"])
    texto = md.read_text(encoding="utf-8")
    assert decisao["substitui"] is True
    assert "Regra de decisão" in texto and "SUBSTITUI" in texto
    assert "## producao × otimizado" in texto and "## producao × felipe" in texto
    cabecalho, *corpo = csv.read_text(encoding="utf-8").strip().splitlines()
    assert cabecalho.startswith("config_a,config_b,metrica")
    assert len(corpo) == 3 * 3   # 3 pares x (2 principais + rouge_l)


# ------------------------------------------------------------- sorteio do holdout --
def test_holdout_de_200_fica_fora_do_pool_e_contem_o_de_100():
    import dataset_longform as dl

    itens = [{"id": f"e{i}", "type": f"pergunta_{('curta', 'media', 'longa')[i % 3]}",
              "answers": ["x"]} for i in range(1500)]
    pool = dl.amostra_balanceada(itens, 600, seed=42)
    ids_pool = {x["id"] for x in pool}
    fora = [x for x in itens if x["id"] not in ids_pool]
    h100 = {x["id"] for x in dl.amostra_balanceada(fora, 100, seed=43)}
    h200 = {x["id"] for x in dl.amostra_balanceada(fora, 200, seed=43)}
    assert len(h200) == 200 and not (h200 & ids_pool)
    assert h100 <= h200   # a mesma semente estende o holdout antigo


def test_grafico_usa_a_producao_como_base():
    import plot_hpo

    tres = [{"configuracao": c, "score_medio": s}
            for c, s in (("producao", 0.1), ("felipe", 0.2), ("otimizado", 0.3))]
    assert [r["configuracao"] for r in plot_hpo._par_base_otimizado(tres)] == [
        "producao", "otimizado"]
    antigo = [{"score_medio": 0.1}, {"score_medio": 0.2}]   # logs da rodada antiga
    assert plot_hpo._par_base_otimizado(antigo) == antigo
