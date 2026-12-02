"""
Otimização bayesiana (GP + Expected Improvement) para o HPO do RAG.

Por que substituir o torneio: o algoritmo genético gastava ~33 avaliações por
parâmetro varrendo um eixo de cada vez, com mutação uniforme (sorteio no
intervalo inteiro) e sem modelo nenhum do que já tinha sido observado. Cada
avaliação custa minutos, então o que falta é eficiência amostral — exatamente o
que a otimização bayesiana dá: um modelo substituto (GP) da superfície de
resposta, e um critério (EI) que escolhe o próximo ponto equilibrando explorar e
refinar. E, por ser conjunta, ela captura interações entre parâmetros, que a
busca por coordenadas ignora por construção.

Implementação própria em numpy (sem optuna/skopt) porque o ambiente do projeto
já tem numpy via torch/faiss, e acrescentar dependência num servidor de produção
é atrito desnecessário. Se `optuna` estiver instalado, `criar_otimizador` usa o
TPE dele, que é mais testado.

O GP é simples de propósito: kernel RBF isotrópico com comprimento de escala
escolhido por verossimilhança marginal numa grade pequena, ruído estimado dos
erros padrão observados (cada avaliação do HPO já reporta o seu). Em 4 dimensões
e algumas dezenas de pontos, isso basta — refinamentos de GP não competem com o
ruído de medir F1 em 20 questões.
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ------------------------------------------------------------------------------
# Espaço de busca normalizado
# ------------------------------------------------------------------------------
class Espaco:
    """Converte entre valores reais dos parâmetros e o cubo [0, 1]^d do GP."""

    def __init__(self, nomes: Sequence[str], limites: Dict[str, Tuple[float, float]],
                 inteiros: Sequence[str], decimais: Dict[str, int]):
        self.nomes = list(nomes)
        self.limites = [limites[n] for n in self.nomes]
        self.inteiros = set(inteiros)
        self.decimais = decimais

    @property
    def dim(self) -> int:
        return len(self.nomes)

    def para_cubo(self, params: Dict[str, Any]) -> np.ndarray:
        vetor = []
        for nome, (lo, hi) in zip(self.nomes, self.limites):
            valor = float(params[nome])
            vetor.append(0.0 if hi <= lo else (valor - lo) / (hi - lo))
        return np.clip(np.array(vetor, dtype=float), 0.0, 1.0)

    def para_params(self, ponto: np.ndarray) -> Dict[str, Any]:
        saida: Dict[str, Any] = {}
        for valor, nome, (lo, hi) in zip(ponto, self.nomes, self.limites):
            bruto = lo + float(valor) * (hi - lo)
            if nome in self.inteiros:
                saida[nome] = int(round(bruto))
            else:
                saida[nome] = round(bruto, self.decimais.get(nome, 3))
        return saida

    def amostrar(self, rng: random.Random, n: int) -> np.ndarray:
        """Amostra estratificada (Latin Hypercube): cobre melhor que uniforme puro."""
        pontos = np.empty((n, self.dim))
        for j in range(self.dim):
            cortes = [(i + rng.random()) / n for i in range(n)]
            rng.shuffle(cortes)
            pontos[:, j] = cortes
        return pontos


# ------------------------------------------------------------------------------
# Processo gaussiano
# ------------------------------------------------------------------------------
def _kernel(a: np.ndarray, b: np.ndarray, escala: float) -> np.ndarray:
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-0.5 * d2 / (escala ** 2))


class GP:
    """GP com média constante, kernel RBF e ruído observado."""

    def __init__(self, ruido_min: float = 1e-4):
        self.ruido_min = ruido_min
        self.escala = 0.3
        self._pronto = False

    def ajustar(self, X: np.ndarray, y: np.ndarray, ruido: np.ndarray) -> None:
        self.X = X
        self.media = float(np.mean(y))
        self.escala_y = float(np.std(y)) or 1.0
        self.y = (y - self.media) / self.escala_y
        self.ruido = np.maximum((ruido / self.escala_y) ** 2, self.ruido_min)

        # comprimento de escala por verossimilhança marginal, numa grade curta:
        # com poucas dezenas de pontos, otimizar mais que isso é ruído sobre ruído
        melhor = (-np.inf, 0.3)
        for escala in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2):
            try:
                L = np.linalg.cholesky(
                    _kernel(X, X, escala) + np.diag(self.ruido) + 1e-8 * np.eye(len(X))
                )
            except np.linalg.LinAlgError:
                continue
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, self.y))
            logml = -0.5 * self.y @ alpha - np.log(np.diag(L)).sum()
            if logml > melhor[0]:
                melhor = (logml, escala)
        self.escala = melhor[1]

        K = _kernel(X, X, self.escala) + np.diag(self.ruido) + 1e-8 * np.eye(len(X))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.y))
        self._pronto = True

    def prever(self, Xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self._pronto:
            raise RuntimeError("GP não ajustado.")
        Ks = _kernel(self.X, Xs, self.escala)
        mu = Ks.T @ self.alpha
        v = np.linalg.solve(self.L, Ks)
        var = np.clip(1.0 - (v ** 2).sum(axis=0), 1e-12, None)
        return mu * self.escala_y + self.media, np.sqrt(var) * self.escala_y


def _phi(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x ** 2) / math.sqrt(2 * math.pi)


def _Phi(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2)))


def expected_improvement(mu: np.ndarray, sigma: np.ndarray, melhor: float,
                         xi: float = 0.01) -> np.ndarray:
    """EI clássico. `xi` empurra para exploração; 0.01 é o valor usual."""
    sigma = np.maximum(sigma, 1e-9)
    z = (mu - melhor - xi) / sigma
    return (mu - melhor - xi) * _Phi(z) + sigma * _phi(z)


# ------------------------------------------------------------------------------
# Laço de otimização
# ------------------------------------------------------------------------------
class OtimizadorBayesianoGP:
    """
    Sugere pontos por EI sobre um GP ajustado às observações.

    Uso:
        opt = OtimizadorBayesianoGP(espaco, seed=42)
        opt.registrar(params, score, erro_padrao)   # observações já existentes
        proximo = opt.sugerir()                     # dict de parâmetros
    """

    def __init__(self, espaco: Espaco, seed: int = 42, n_candidatos: int = 4000,
                 xi: float = 0.01):
        self.espaco = espaco
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.n_candidatos = n_candidatos
        self.xi = xi
        self.X: List[np.ndarray] = []
        self.y: List[float] = []
        self.ruido: List[float] = []
        self.gp = GP()

    def registrar(self, params: Dict[str, Any], score: float,
                  erro_padrao: float = 0.0) -> None:
        self.X.append(self.espaco.para_cubo(params))
        self.y.append(float(score))
        self.ruido.append(float(erro_padrao))

    @property
    def melhor(self) -> Tuple[Optional[Dict[str, Any]], float]:
        if not self.y:
            return None, -float("inf")
        i = int(np.argmax(self.y))
        return self.espaco.para_params(self.X[i]), self.y[i]

    def sugerir(self) -> Dict[str, Any]:
        """Próximo ponto: EI sobre o GP; aleatório enquanto não há dados suficientes."""
        if len(self.X) < 3:
            return self.espaco.para_params(self.espaco.amostrar(self.rng, 1)[0])

        X = np.array(self.X)
        y = np.array(self.y)
        ruido = np.array(self.ruido)
        if float(np.std(y)) < 1e-9:   # tudo igual: o GP não tem o que modelar
            return self.espaco.para_params(self.espaco.amostrar(self.rng, 1)[0])

        self.gp.ajustar(X, y, ruido)

        # candidatos: aleatórios + perturbações em torno do melhor ponto, para o
        # EI poder refinar sem depender de sorte na amostragem
        candidatos = self.np_rng.random((self.n_candidatos, self.espaco.dim))
        melhor_x = X[int(np.argmax(y))]
        locais = np.clip(
            melhor_x + self.np_rng.normal(0, 0.08, (self.n_candidatos // 4, self.espaco.dim)),
            0.0, 1.0,
        )
        candidatos = np.vstack([candidatos, locais])

        mu, sigma = self.gp.prever(candidatos)
        ei = expected_improvement(mu, sigma, float(np.max(y)), self.xi)
        return self.espaco.para_params(candidatos[int(np.argmax(ei))])

    def resumo(self) -> Dict[str, Any]:
        return {
            "n_observacoes": len(self.y),
            "melhor_score": max(self.y) if self.y else None,
            "comprimento_escala_gp": getattr(self.gp, "escala", None),
        }