"""
Grading paralelo com cache de notas, para substituir o `grading_node` no HPO.

Problemas do nó original que este módulo resolve:

  1. Swap de modelo por voto. Dentro do laço `for _ in range(3)` o código
     descarrega 'gemma4:26b' da VRAM e em seguida o invoca, forçando um
     recarregamento do modelo de 26B por voto — ~108 recarregamentos por
     questão (36 docs x 3 votos). Aqui não há nenhuma chamada de descarregamento.
  2. Serialização. Um documento por vez, com a GPU subutilizada em prompts
     curtos. Aqui os documentos são avaliados por um pool de threads (exige
     OLLAMA_NUM_PARALLEL > 1 no servidor para virar ganho real; com 1, o Ollama
     enfileira e o tempo é o mesmo).
  3. Cache só de nota >= 0.8. O vetor `docs_avaliados` guarda todas as notas,
     mas a consulta só aproveita >= 0.8: documento aprovado com 0.6-0.8 e
     documento reprovado são reavaliados sempre. Aqui qualquer nota conhecida é
     reaproveitada, e o cache persiste em disco entre questões e entre as
     avaliações do HPO (as mesmas questões são repetidas centenas de vezes).
  4. num_ctx 8196 para um prompt de ~800 tokens, o que infla o KV cache e
     atrapalha o paralelismo. O padrão aqui é 2048.
  5. Falha de parse virava nota 1.0, ou seja, documento aprovado por não ter
     sido possível avaliá-lo. Aqui o valor é configurável e o padrão é 0.0;
     use `nota_falha=1.0` para reproduzir o comportamento original.

O contrato do nó é o mesmo do original: lê `documents`, `question`,
`search_method` e `docs_avaliados` do estado e devolve `documents` (só os
aprovados), `sources` e `docs_avaliados` (todos, com as notas).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts.chat import ChatPromptTemplate
from langchain_ollama.chat_models import ChatOllama


# ------------------------------------------------------------------------------
# Configuração
# ------------------------------------------------------------------------------
@dataclass
class ConfigGrading:
    modelo: str = "gemma4:26b"
    votos: int = 3               # o original usa 3; com temperature 0 costuma bastar 1
    workers: int = 4
    num_ctx: int = 2048
    temperature: float = 0.0
    aprovacao: float = 0.6       # mesmo corte do nó original
    nota_falha: float = 0.0      # o original usava 1.0 (aprovava por falha de parse)
    max_tentativas: int = 3
    timeout_s: float = 600.0
    cache_path: Optional[str] = None

    def assinatura(self) -> str:
        """Identifica a configuração que produziu uma nota (entra na chave do cache)."""
        return f"{self.modelo}|v{self.votos}|t{self.temperature}|c{self.num_ctx}"


# ------------------------------------------------------------------------------
# Cache de notas
# ------------------------------------------------------------------------------
class CacheNotas:
    """
    Cache {pergunta + documento + config} -> (nota, parse_ok), persistido em JSON.

    A nota do grader não depende dos hiperparâmetros de recuperação nem dos de
    geração (o grader tem modelo, prompt e temperatura próprios), então ela pode
    ser reaproveitada entre indivíduos do HPO. O que a invalida — modelo, prompt,
    nº de votos, temperatura — está na chave.
    """

    def __init__(self, caminho: Optional[str] = None):
        self.caminho = caminho
        self._dados: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.reaproveitadas = 0   # nota já estava no cache
        self.novas = 0            # nota ainda não existia (não é erro)
        self._sujo = False
        if caminho and os.path.exists(caminho):
            try:
                with open(caminho, "r", encoding="utf-8") as f:
                    self._dados = json.load(f)
                print(f"[i] Cache de grading: {len(self._dados)} notas em '{caminho}'.")
            except (json.JSONDecodeError, OSError) as erro:
                print(f"[!] Cache de grading ilegível ({erro}); começando vazio.")

    @staticmethod
    def chave(assinatura: str, prompt_txt: str, pergunta: str, doc: str) -> str:
        bruto = "\u0000".join(
            (assinatura, hashlib.sha1(prompt_txt.encode()).hexdigest(), pergunta, doc)
        )
        return hashlib.sha1(bruto.encode()).hexdigest()

    def obter(self, chave: str) -> Optional[Tuple[float, bool]]:
        with self._lock:
            registro = self._dados.get(chave)
            if registro is None:
                self.novas += 1
                return None
            self.reaproveitadas += 1
            return float(registro["nota"]), bool(registro.get("ok", True))

    def guardar(self, chave: str, nota: float, ok: bool) -> None:
        with self._lock:
            self._dados[chave] = {"nota": nota, "ok": ok}
            self._sujo = True

    def salvar(self) -> None:
        if not (self.caminho and self._sujo):
            return
        with self._lock:
            temporario = self.caminho + ".tmp"
            os.makedirs(os.path.dirname(self.caminho) or ".", exist_ok=True)
            with open(temporario, "w", encoding="utf-8") as f:
                json.dump(self._dados, f)
            os.replace(temporario, self.caminho)  # troca atômica: nunca meio arquivo
            self._sujo = False

    def __len__(self) -> int:
        return len(self._dados)


# ------------------------------------------------------------------------------
# Extração da nota
# ------------------------------------------------------------------------------
_DECIMAL = re.compile(r"\d+(?:\.\d+)?")
_MARCADOR = re.compile(r"(?:score|nota)\s*[:=]\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_RESULTADO = re.compile(r"=\s*(\d+(?:\.\d+)?)\s*$")


def extrair_nota(resposta: str) -> Optional[float]:
    """
    Nota em [0, 1] a partir da resposta do grader.

    A ordem importa. O prompt do grader descreve punições progressivas ("nota
    inicial 1.0", "subtraia -0.1", "nota é imediatamente 0.0"), e o modelo às
    vezes ecoa esse raciocínio antes de responder. Pegar o ÚLTIMO número — como
    fazia a versão anterior e como faz `_internal_extract_resposta_gemma_2` do
    projeto — captura o 0.0 da última linha da escala, e todo documento leva
    nota zero. Pegar o primeiro captura o 1.0 da nota inicial.

      1. número após 'Score:' / 'Nota:' (o prompt termina nesse marcador);
      2. resultado de um cálculo no fim do texto ("1.0 - 0.1 - 0.1 = 0.8");
      3. único número da resposta;
      4. primeiro número, que é onde a nota fica quando o modelo responde direto.
    """
    if not resposta:
        return None
    texto = resposta.strip()

    bruto = None
    marcados = _MARCADOR.findall(texto)
    if marcados:
        bruto = marcados[-1]
    else:
        calculo = _RESULTADO.search(texto)
        if calculo:
            bruto = calculo.group(1)
        else:
            numeros = _DECIMAL.findall(texto)
            if not numeros:
                return None
            bruto = numeros[0] if len(numeros) == 1 else numeros[0]

    try:
        nota = float(bruto)
    except (TypeError, ValueError):
        return None
    if nota > 1.0:
        nota = nota / 10.0 if nota <= 10.0 else 1.0
    return max(0.0, min(nota, 1.0))


# ------------------------------------------------------------------------------
# Nó
# ------------------------------------------------------------------------------
class GradingParalelo:
    """Fábrica do nó de grading: `GradingParalelo(cfg, obter_prompt).node`."""

    def __init__(
        self,
        cfg: ConfigGrading,
        obter_prompt: Callable[[str], str],
        cache: Optional[CacheNotas] = None,
    ):
        self.cfg = cfg
        self.obter_prompt = obter_prompt
        self.cache = cache if cache is not None else CacheNotas(cfg.cache_path)
        self._chat = None
        self._chains: Dict[str, Any] = {}
        self._avisou_votos = False
        self.chamadas_llm = 0
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- infra --
    def _chain(self, prompt_txt: str):
        """Uma chain por texto de prompt (grader normal x grader MMR), reutilizada."""
        import httpx

        if self._chat is None:
            self._chat = ChatOllama(
                model=self.cfg.modelo,
                temperature=self.cfg.temperature,
                num_ctx=self.cfg.num_ctx,
                keep_alive=-1,  # sem descarregar: é o que matava o desempenho
                client_kwargs={"timeout": httpx.Timeout(self.cfg.timeout_s)},
                reasoning=False,
            )
        chave = hashlib.sha1(prompt_txt.encode()).hexdigest()
        if chave not in self._chains:
            self._chains[chave] = (
                ChatPromptTemplate.from_template(prompt_txt)
                .pipe(self._chat)
                .pipe(StrOutputParser())
            )
        return self._chains[chave]

    def _votar(
        self, pergunta: str, doc_texto: str, prompt_txt: str, rotulo: str = ""
    ) -> Tuple[float, bool, List[float], List[str]]:
        """
        Devolve (nota, parse_ok, votos, problemas).

        `votos` e `problemas` existem para o log: sem eles não se distingue
        "documento avaliado e reprovado" de "documento que o grader não soube
        avaliar" — os dois terminavam com nota baixa e a mesma mensagem.
        """
        chain = self._chain(prompt_txt)
        notas: List[float] = []
        problemas: List[str] = []
        for _ in range(max(1, self.cfg.votos)):
            for _tentativa in range(max(1, self.cfg.max_tentativas)):
                try:
                    with self._lock:
                        self.chamadas_llm += 1
                    resposta = chain.invoke({"pergunta": pergunta, "doc": doc_texto})
                except Exception as erro:
                    problemas.append(f"exceção: {erro}")
                    continue
                nota = extrair_nota(resposta)
                if nota is not None:
                    texto = str(resposta)
                    if (len(_DECIMAL.findall(texto)) > 1
                            and not _MARCADOR.search(texto)
                            and not _RESULTADO.search(texto.strip())):
                        print(f"    [grading:{rotulo}] resposta com vários números "
                              f"({texto[:70]!r}) -> usei {nota}. Se estiver ecoando a "
                              "escala do prompt, o número real pode ser outro.")
                    notas.append(nota)
                    break
                problemas.append(f"sem número em {str(resposta)[:80]!r}")
        if problemas:
            print(f"    [grading:{rotulo}] {len(problemas)} tentativa(s) ilegível(is): "
                  f"{problemas[0]}")
        if not notas:
            return self.cfg.nota_falha, False, notas, problemas
        return sum(notas) / len(notas), True, notas, problemas

    # ------------------------------------------------------------------- nó --
    def node(self, state) -> Dict[str, Any]:
        inicio = time.perf_counter()
        docs = list(state.documents or [])
        pergunta = state.question
        prompt_txt = self.obter_prompt(state.search_method or "similarity")
        assinatura = self.cfg.assinatura()

        if self.cfg.votos > 1 and self.cfg.temperature == 0.0 and not self._avisou_votos:
            print(f"[i] {self.cfg.votos} votos com temperature 0.0 tendem a dar a mesma "
                  "nota; --grading-votos 1 corta o custo proporcionalmente.")
            self._avisou_votos = True

        # notas já obtidas nesta mesma questão (reentradas por MMR/Similarity)
        herdadas: Dict[str, float] = {
            d.page_content: nota for d, nota in (state.docs_avaliados or [])
        }

        notas: Dict[int, float] = {}
        origem: Dict[int, str] = {}
        pendentes: List[int] = []
        vindos_do_estado = 0
        for i, d in enumerate(docs):
            if d.page_content in herdadas:
                notas[i] = herdadas[d.page_content]
                origem[i] = "estado"
                vindos_do_estado += 1
                continue
            chave = CacheNotas.chave(assinatura, prompt_txt, pergunta, d.page_content)
            registro = self.cache.obter(chave)
            if registro is not None:
                notas[i] = registro[0]
                origem[i] = "cache"
            else:
                pendentes.append(i)

        def avaliar(indice: int) -> Tuple[int, float, bool, List[float]]:
            texto = docs[indice].page_content
            rotulo = (docs[indice].metadata.get("title")
                      or docs[indice].metadata.get("titulo") or f"doc{indice}")
            nota, ok, votos, _ = self._votar(pergunta, texto, prompt_txt, str(rotulo)[:40])
            return indice, nota, ok, votos

        if pendentes:
            workers = max(1, min(self.cfg.workers, len(pendentes)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                falhas = 0
                for indice, nota, ok, votos in pool.map(avaliar, pendentes):
                    notas[indice] = nota
                    origem[indice] = "llm" if ok else "ilegivel"
                    if ok:
                        self.cache.guardar(
                            CacheNotas.chave(
                                assinatura, prompt_txt, pergunta, docs[indice].page_content
                            ),
                            nota,
                            ok,
                        )
                    else:
                        # falha de parse não vai para o cache: seria transformar um
                        # tropeço momentâneo do modelo em nota permanente
                        falhas += 1
            self.cache.salvar()
            if falhas:
                print(f"    [!] {falhas} documento(s) sem nota legível -> "
                      f"{self.cfg.nota_falha} (não cacheado)")

        # ordem original preservada, para não embaralhar o contexto da geração
        rel_docs, sources, docs_avaliados = [], [], []
        for i, d in enumerate(docs):
            nota = notas.get(i, self.cfg.nota_falha)
            if nota >= self.cfg.aprovacao:
                rel_docs.append(d)
                sources.append({
                    "url": d.metadata.get("source", ""),
                    "title": d.metadata.get("title", "Fonte desconhecida"),
                })
            docs_avaliados.append((d, nota))

        duracao = time.perf_counter() - inicio
        ilegiveis = [i for i, o in origem.items() if o == "ilegivel"]
        reprovados = [i for i in range(len(docs))
                      if notas.get(i, 0.0) < self.cfg.aprovacao and i not in ilegiveis]

        print(f"\n--- GRADING ({state.search_method}) ---")
        for i, d in enumerate(docs):
            nota = notas.get(i, self.cfg.nota_falha)
            titulo = str(d.metadata.get("title") or d.metadata.get("titulo") or f"doc{i}")[:48]
            estado_doc = (
                "ILEGÍVEL " if i in ilegiveis
                else ("APROVADO " if nota >= self.cfg.aprovacao else "reprovado")
            )
            print(f"  {estado_doc} nota={nota:.2f} [{origem.get(i, '?'):7}] {titulo}")

        if notas:
            valores = sorted(notas.values())
            faixa = (f"min={valores[0]:.2f} mediana={valores[len(valores)//2]:.2f} "
                     f"max={valores[-1]:.2f}")
        else:
            faixa = "sem notas"
        print(
            f"  RESUMO: {len(rel_docs)}/{len(docs)} aprovados (corte {self.cfg.aprovacao}) | "
            f"{len(reprovados)} reprovados | {len(ilegiveis)} ilegíveis | {faixa}"
        )
        print(
            f"  ORIGEM: {vindos_do_estado} do estado, "
            f"{sum(1 for o in origem.values() if o == 'cache')} do cache, "
            f"{len(pendentes)} avaliados agora | {duracao:.1f}s | "
            f"{self.chamadas_llm} chamadas ao LLM acumuladas | "
            f"cache com {len(self.cache)} notas "
            f"({self.cache.reaproveitadas} reaproveitadas nesta rodada)"
        )
        if not rel_docs:
            print(
                "  [!] NENHUM documento aprovado: o grafo vai tentar outra recuperação "
                "(MMR/Similarity) ou cair em gen_response_fault, e a resposta sairá vazia. "
                f"Se as notas estão todas baixas, o problema é o prompt do grader; se estão "
                f"altas mas abaixo de {self.cfg.aprovacao}, baixe --grading-aprovacao."
            )
        elif ilegiveis:
            print(
                f"  [i] {len(ilegiveis)} documento(s) receberam {self.cfg.nota_falha} por "
                "resposta ilegível do grader — isso NÃO é falha do pipeline, os aprovados "
                "acima seguem para a geração."
            )

        return {"documents": rel_docs, "sources": sources, "docs_avaliados": docs_avaliados}