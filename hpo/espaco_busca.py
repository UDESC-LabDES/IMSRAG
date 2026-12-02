"""
Espaço de busca do HPO, isolado num módulo sem dependências.

Fica separado de hpo_rag_full.py porque o script de gráficos (plot_hpo.py) e o
de avaliação final também precisam desta definição, e importar hpo_rag_full
puxaria GraphState_full — logo torch, ragas e langchain — só para ler nomes e
limites de parâmetros.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

# Valores hoje em produção (get_model_from_cache_gemma + partials de
# _constroeGrafo em model_for_tests_full.py). São o warm-start do otimizador.
PARAMETROS_BASE: Dict[str, Any] = {
    # geração (OllamaLLM)
    "temperature": 0.2,
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.22,
    "num_predict": 3096,
    "num_ctx": 8192,
    # recuperação
    "k_docs": 30,
    "fetch_k": 50,
    "threshold_similarity": 0.9,
    "lambda_mult": 0.5,
    # grading: nota mínima (0–1) para um documento chegar ao gerador. 0.6 é o
    # corte do grading_node do projeto (GRADING_APROVACAO no GraphState_full).
    "grading_aprovacao": 0.6,
}

# Estágios da otimização, NESTA ordem: limiares, depois quantidade de documentos,
# depois o LLM gerador.
#
# O motivo da ordem: os parâmetros de recuperação determinam QUE contexto chega
# ao gerador. Ajustar temperatura sobre uma recuperação mal calibrada otimiza o
# modelo para compensar ruído de entrada, e o valor encontrado deixa de valer
# quando a recuperação muda. Dentro da recuperação, o limiar vem antes do k:
# o corte decide quais documentos são elegíveis, e só faz sentido calibrar
# quantos trazer depois de saber que os certos passam pelo filtro.
ESTAGIOS: List[Tuple[str, List[str]]] = [
    # 1) Limiares: decidem O QUE passa. threshold_similarity corta por relevância
    #    e lambda_mult regula o quanto o MMR troca relevância por diversidade.
    #    Com o limiar errado, nenhum valor de k_docs recupera o documento certo —
    #    por isso vêm primeiro.
    # O corte de aprovação do grader é o segundo filtro: o limiar decide o que é
    # recuperado, o corte decide o que, disso, chega ao gerador.
    ("limiares", ["threshold_similarity", "lambda_mult", "grading_aprovacao"]),
    # 2) Quantidade: com o corte já calibrado, k_docs e fetch_k definem QUANTOS
    #    documentos entram (e quanto contexto sobra para a geração).
    ("topk", ["k_docs", "fetch_k"]),
    # 3) Geração: só depois que a evidência está estável faz sentido ajustar a
    #    decodificação, senão otimiza-se a resposta sobre um contexto que ainda muda.
    ("llm", ["temperature", "top_p", "top_k", "repeat_penalty"]),
]

# Limites de cada parâmetro. A ordem desta lista segue os estágios acima e é
# usada pelo otimizador sequencial antigo (--otimizador genetico).
SEQUENCIA_PARAMETROS: List[Tuple[str, Tuple[float, float]]] = [
    ("threshold_similarity", (0.3, 0.95)),
    ("lambda_mult", (0.1, 0.9)),
    ("grading_aprovacao", (0.25, 0.95)),
    ("k_docs", (10, 50)),
    ("fetch_k", (20, 120)),
    ("temperature", (0.0, 1.2)),
    ("top_p", (0.5, 1.0)),
    ("top_k", (10, 100)),
    ("repeat_penalty", (1.0, 1.5)),
    # presence_penalty / frequency_penalty ficaram FORA de propósito: OllamaLLM
    # não expõe esses campos, e o `model_config={...}` usado em
    # get_model_from_cache_gemma não chega às options da API do Ollama.
    # Para otimizá-los é preciso chamar /api/generate direto ou estender a classe.
]

# Arredondamento por parâmetro (reduz repetição de avaliações caras no cache).
DECIMAIS: Dict[str, int] = {
    "temperature": 2,
    "top_p": 2,
    "threshold_similarity": 2,
    "lambda_mult": 2,
    "repeat_penalty": 2,
    "grading_aprovacao": 2,
}

LIMITES: Dict[str, Tuple[float, float]] = dict(SEQUENCIA_PARAMETROS)

# Degraus do corte do grader. As notas do grader são quase discretas: no cache
# da rodada antiga só aparecem 0; 0,3; 0,4; ...; 0,9 e 1,0. Entre dois degraus, o
# corte aprova exatamente os mesmos documentos, então avaliar 0,62 e 0,58 é
# repetir a mesma configuração.
DEGRAUS_GRADING: Tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def arredondar_grading(valor: float) -> float:
    """Degrau mais próximo de DEGRAUS_GRADING; no empate, o de cima (0,55 -> 0,6)."""
    # distância arredondada para o empate não depender de ruído de ponto flutuante
    return min(DEGRAUS_GRADING, key=lambda d: (round(abs(d - float(valor)), 9), -d))


def params_efetivos(params: Dict[str, Any]) -> Dict[str, Any]:
    """Cópia de `params` com o valor que de fato vale na avaliação."""
    efetivos = dict(params)
    if "grading_aprovacao" in efetivos:
        efetivos["grading_aprovacao"] = arredondar_grading(efetivos["grading_aprovacao"])
    return efetivos


def dentro_dos_limites(params: Dict[str, Any], nomes: List[str]) -> bool:
    """Se todos os `nomes` de `params` estão dentro de LIMITES."""
    return all(LIMITES[n][0] <= float(params[n]) <= LIMITES[n][1] for n in nomes)

# Rótulos para os gráficos.
ROTULOS: Dict[str, str] = {
    "temperature": "temperature (geração)",
    "top_p": "top_p (geração)",
    "top_k": "top_k (geração)",
    "repeat_penalty": "repeat_penalty (geração)",
    "k_docs": "k_docs (recuperação)",
    "fetch_k": "fetch_k (recuperação)",
    "threshold_similarity": "threshold_similarity (recuperação)",
    "lambda_mult": "lambda_mult (MMR)",
    "grading_aprovacao": "grading_aprovacao (corte do grader)",
    "num_predict": "num_predict (geração)",
    "num_ctx": "num_ctx (geração)",
}


def estagio_de(nome: str) -> str:
    """A qual estágio o parâmetro pertence ('arquitetura' ou 'llm')."""
    for estagio, nomes in ESTAGIOS:
        if nome in nomes:
            return estagio
    return "outros"


def parametros_do_estagio(nome_estagio: str) -> List[str]:
    """Parâmetros de um estágio, na ordem em que serão otimizados."""
    for nome, params in ESTAGIOS:
        if nome == nome_estagio:
            return list(params)
    raise KeyError(f"Estágio desconhecido: {nome_estagio}. Disponíveis: "
                   f"{[e for e, _ in ESTAGIOS]}")


def eh_inteiro(nome: str) -> bool:
    return isinstance(PARAMETROS_BASE[nome], int)


def rotulo(nome: str) -> str:
    return ROTULOS.get(nome, nome)