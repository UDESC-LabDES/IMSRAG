"""
BERTScore (Zhang et al., 2020) das respostas do ELI5, calculado por lote.

Configuração fixa: roberta-large, inglês, com rescale pelo baseline da
biblioteca. Vale o F1 do BERTScore; com várias respostas de referência, vale a
nota máxima entre elas, como no ROUGE-L do protocolo do KILT.

Textos longos: o bert_score codifica cada texto com
`tokenizer.encode(..., max_length=tokenizer.model_max_length, truncation=True)`
(função sent_encode). No roberta-large, model_max_length é 512 tokens, contando
os especiais: o que passa disso é cortado em silêncio. Por isso cada pergunta
registra se a resposta ou alguma referência passou do limite.

Com o rescale, 0 corresponde mais ou menos à nota de um par de textos sem
relação, e uma resposta ruim pode ficar negativa. Como a recusa vale 0, uma
resposta negativa valeria menos que recusar. Por isso a métrica que guia o HPO,
"bertscore", é max(0, F1): nenhuma resposta vale menos que a recusa. O valor
sem o piso fica em "bertscore_bruto". Recusa, resposta vazia e pergunta com
erro valem 0 nos dois, sem chamar o modelo.

O modelo é carregado uma vez, no primeiro uso, e reaproveitado. O dispositivo
padrão é a CPU, para não disputar a GPU com o Ollama.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

MODELO = "roberta-large"
IDIOMA = "en"


class AvaliadorBERTScore:
    def __init__(self, device: str = "cpu", modelo: str = MODELO, idioma: str = IDIOMA,
                 rescale: bool = True, batch_size: int = 16):
        self.device = device
        self.modelo = modelo
        self.idioma = idioma
        self.rescale = rescale
        self.batch_size = batch_size
        self._scorer = None

    # ----------------------------------------------------------------- infra --
    def _carregar(self):
        if self._scorer is None:
            from bert_score import BERTScorer

            print(f"[i] Carregando BERTScore ({self.modelo}, {self.idioma}, "
                  f"rescale={self.rescale}, device={self.device})...")
            self._scorer = BERTScorer(model_type=self.modelo, lang=self.idioma,
                                      rescale_with_baseline=self.rescale,
                                      device=self.device)
        return self._scorer

    def _tokenizer(self):
        return self._carregar()._tokenizer

    def limite_tokens(self) -> int:
        return int(self._tokenizer().model_max_length)

    def n_tokens(self, texto: str) -> int:
        """Tokens do texto como o sent_encode do bert_score conta, sem cortar."""
        from bert_score import utils as bsu

        tokenizer = self._tokenizer()
        argumentos: Dict[str, Any] = {"add_special_tokens": True}
        if isinstance(tokenizer, (bsu.GPT2Tokenizer, bsu.RobertaTokenizer)):
            argumentos["add_prefix_space"] = True
        return len(tokenizer.encode(texto.strip(), **argumentos))

    def info(self) -> Dict[str, Any]:
        """Modelo, versão e hash de configuração, para o JSON de saída."""
        from importlib import metadata

        import bert_score

        scorer = self._carregar()
        return {
            "modelo": self.modelo,
            "idioma": self.idioma,
            "rescale_with_baseline": self.rescale,
            # O pacote 0.3.13 declara __version__ = "0.3.12" (e é isso que vai no
            # hash); a versão instalada de fato vem do metadata do pip.
            "versao_bert_score": bert_score.__version__,
            "versao_pacote": metadata.version("bert-score"),
            "hash": scorer.hash,
            "device": self.device,
            "limite_tokens": self.limite_tokens(),
        }

    # ------------------------------------------------------------- avaliação --
    def pontuar(self, respostas: Sequence[str], referencias: Sequence[Sequence[str]],
                zerar: Optional[Sequence[bool]] = None) -> List[Dict[str, Any]]:
        """
        Uma entrada por pergunta, com "bertscore_bruto" (F1 máximo entre as
        referências, pode ser negativo), "bertscore" (max(0, bruto), a métrica
        do HPO), "bertscore_truncado_resposta" e
        "bertscore_truncado_referencia". `zerar[i]` verdadeiro (recusa, erro)
        dá 0 sem chamar o modelo. Todos os pares vão numa chamada só.
        """
        saida = [{"bertscore": 0.0, "bertscore_bruto": 0.0,
                  "bertscore_truncado_resposta": False,
                  "bertscore_truncado_referencia": False} for _ in respostas]
        candidatos: List[str] = []
        alvos: List[str] = []
        dono: List[int] = []
        for i, (resposta, refs) in enumerate(zip(respostas, referencias)):
            refs = [r for r in refs if r and r.strip()]
            if (zerar is not None and zerar[i]) or not (resposta or "").strip() or not refs:
                continue
            limite = self.limite_tokens()
            saida[i]["bertscore_truncado_resposta"] = self.n_tokens(resposta) > limite
            saida[i]["bertscore_truncado_referencia"] = any(
                self.n_tokens(r) > limite for r in refs)
            for ref in refs:
                candidatos.append(resposta)
                alvos.append(ref)
                dono.append(i)

        if candidatos:
            _, _, f1 = self._carregar().score(candidatos, alvos,
                                              batch_size=self.batch_size)
            melhor: Dict[int, float] = {}
            for i, valor in zip(dono, f1.tolist()):
                melhor[i] = max(melhor.get(i, float("-inf")), float(valor))
            for i, valor in melhor.items():
                saida[i]["bertscore_bruto"] = valor
                # piso 0: nenhuma resposta vale menos que a recusa
                saida[i]["bertscore"] = max(0.0, valor)
        return saida
