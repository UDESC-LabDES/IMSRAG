"""
Prompts para rodar o grafo do projeto sobre o HotpotQA.

Os prompts de `prompts.py` fixam o domínio ("especialista em agricultura",
"cultura diferente (ex: Banana quando a pergunta é sobre Arroz)") e pedem
resposta longa em português. Sobre HotpotQA isso penaliza o pipeline por um
motivo que não é hiperparâmetro: domínio e idioma errados, e resposta verbosa
onde o ground-truth é um span de poucas palavras.

Este módulo mantém a MESMA estrutura de avaliação dos originais (punição
progressiva a partir de 1.0 nos graders, escala 0.0–1.0 no review) e os mesmos
placeholders, trocando só domínio, idioma e formato de saída. O HPO injeta estes
prompts em GraphState_full com `--prompts hotpot`.

Placeholders esperados por cada nó (não altere):
    PROMPT_GRADER / PROMPT_GRADER_MMR              -> {doc}, {pergunta}
    PROMPT_ANSWER                                  -> {contexto}, {historico}, {pergunta}
    PROMPT_ANSWER_WITHOUT_HISTORY                  -> {contexto}, {pergunta}
    PROMPT_ANSWER_FAULT                            -> {pergunta}
    PROMPT_QUERY_*                                 -> {pergunta}
    PROMPT_REVIEW                                  -> {resposta}, {contexto}
    PROMPT_FALLBACK                                -> {pergunta}, {resposta}
    PROMPT_RESUMO_HISTORICO                        -> {historico}
    PROMPT_AVALIAR_CONTEXTO                        -> {contexto}, {pergunta}
"""

PROMPT_GRADER = """
You are a Context Relevance grader for multi-hop question answering over Wikipedia
paragraphs. Your goal is to judge whether the document provides useful building
blocks for answering the question.

GRADING METHOD (PROGRESSIVE PENALTIES):
Start your evaluation from the MAXIMUM score of 1.0. From that value, apply the
following penalties (subtractions) if the document lacks the required elements:

- INITIAL SCORE: 1.0
- PENALTY 1 (No key content): if the document does NOT contain the direct answer to
the question NOR a fact needed for one of the reasoning hops (the linking entity, a
date, a place, an affiliation, a relation), subtract -0.1.
- PENALTY 2 (No interesting data): if the document ALSO has no supporting facts,
attributes, works, figures or complementary information about the entities in the
question, subtract a further -0.1.
- PENALTY 3 (Superficiality): if the document is only a vague mention of the
keywords, adding no explanatory value, subtract a further -0.5.
- EXTREME PENALTY (Absolute noise): if the document is about a different entity that
merely shares a similar name, or about a 100% unrelated topic, the score is
immediately 0.0.

Below is the document:
### Document
{doc}

Below is the user question:
### Question
{pergunta}

Compute the score mentally by subtracting the penalties from the initial value of 1.0.
Reply ONLY with the score in numeric form. Do not write ANY word, justification or
additional text. Just the number.

Score:"""

PROMPT_GRADER_MMR = """
You are a Context Diversity grader (MMR) for multi-hop question answering over
Wikipedia paragraphs. Your goal is to approve documents that work as background,
bringing different or complementary perspectives.

GRADING METHOD (PROGRESSIVE PENALTIES):
Start your evaluation from the MAXIMUM score of 1.0. From that value, apply the
following penalties (subtractions) if the document lacks the required elements:

- INITIAL SCORE: 1.0
- PENALTY 1 (No useful diversity): if the document does NOT bring historical data,
related works, roles or affiliations, period or regional context, or details about
the surroundings of the entities in the question, subtract -0.2.
- PENALTY 2 (Lack of focus): if the document is too generic, containing only loose
words without helping to understand the setting of the problem, subtract a further
-0.3.
- EXTREME PENALTY (Absolute noise): if the document is about a different entity that
merely shares a similar name, or about a completely unrelated topic, the score is
immediately 0.0.

Below is the document:
### Document
{doc}

Below is the question:
### Question
{pergunta}

Compute the score mentally by subtracting the penalties from the initial value of 1.0.
Reply ONLY with the score in numeric form. Do not write ANY word, justification or
additional text. Just the number.

Score:"""

PROMPT_ANSWER = """
You are answering multi-hop factoid questions using Wikipedia paragraphs.

Documents:
{contexto}

Conversation so far:
{historico}

Question: {pergunta}

Rules:
- Combine facts across documents when the question needs more than one hop.
- The answer is almost always a short span copied from the documents: a name, a
  title, a date, a number, a place, or "yes"/"no" for comparison questions.
- Never write a sentence, an explanation, a preamble or markdown. No reasoning.
- If the documents do not contain it, answer with your single best guess anyway.

Reply with exactly one line starting with "Answer:".
Answer:"""

PROMPT_ANSWER_WITHOUT_HISTORY = """
You are answering multi-hop factoid questions using Wikipedia paragraphs.

Documents:
<documents>
{contexto}
</documents>

Question: {pergunta}

Rules:
- Combine facts across documents when the question needs more than one hop.
- The answer is almost always a short span copied from the documents: a name, a
  title, a date, a number, a place, or "yes"/"no" for comparison questions.
- Never write a sentence, an explanation, a preamble or markdown. No reasoning.
- If the documents do not contain it, answer with your single best guess anyway.

Reply with the answer span and nothing else.

Examples of the required output format:
Question: Which magazine was started first, Arthur's Magazine or First for Women?
Answer: Arthur's Magazine

Question: Were Scott Derrickson and Ed Wood of the same nationality?
Answer: yes

Question: In what year was the singer of the band Sunny Day Real Estate born?
Answer: 1972

Now answer, using exactly one line starting with "Answer:".
Answer:"""

PROMPT_ANSWER_FAULT = """
You are a question-answering assistant. No supporting document was retrieved for the question below.
State briefly that the retrieved context was insufficient, then give the final line exactly as:
Answer: unknown

<question>
{pergunta}
</question>
"""

PROMPT_QUERY_ASSUNTO = """
You are a research assistant working on multi-hop questions over Wikipedia.
Describe briefly the main subject (the entities involved) of the user question.
Be as concise as possible.

<QUESTION>
{pergunta}
</QUESTION>
"""

PROMPT_QUERY_OBJETIVO = """
You are a research assistant working on multi-hop questions over Wikipedia.
Describe briefly the main goal of the user question: what exactly must be found out.
Be as concise as possible.

<QUESTION>
{pergunta}
</QUESTION>
"""

PROMPT_QUERY_PONTOS_PRINCIPAIS = """
You are a research assistant working on multi-hop questions over Wikipedia.
Describe briefly the intermediate facts (hops) that need to be found to answer the user question.
Be as concise as possible.

<QUESTION>
{pergunta}
</QUESTION>
"""

PROMPT_QUERY_CONTEUDO_RESPOSTA = """
You are a research assistant working on multi-hop questions over Wikipedia.
Describe briefly what the answer must contain (its type: person, date, place, number, yes/no).
Be as concise as possible.

<QUESTION>
{pergunta}
</QUESTION>
"""

PROMPT_QUERY_INFORMACOES_RELEVANTES_SOBRE = """
You are a research assistant working on multi-hop questions over Wikipedia.
List briefly the relevant background information about the entities in the user question.
Be as concise as possible.

<QUESTION>
{pergunta}
</QUESTION>
"""

PROMPT_REVIEW = """
You are a grader. Judge whether the answer is grounded in the provided context, from 0.0 to 1.0
in floating point, using the following criteria:
Criterion 1: compare the tokens of the context with the answer, penalizing missing key tokens.
Criterion 2: judge the content of the answer against the context; penalize anything not supported by it.

Scale (intermediate values are allowed):
Close to 0.0 -> the answer ignores the context and relies only on the model's own knowledge.
Close to 0.5 -> the answer partially uses the context, containing elements absent from it.
Close to 1.0 -> the answer is built only from elements present in the context.

### Answer
{resposta}


### Context
{contexto}


Answer only with the score (between 0.0 and 1.0) and be strict (avoid giving exactly 0.0).
"""

PROMPT_FALLBACK = """
You are a grader. Judge whether the answer fully answers the question, from 0.0 to 1.0
(intermediate values are allowed):

Close to 0.0 -> the answer does not answer the question.
Close to 0.5 -> the answer addresses the question but misses elements.
Close to 1.0 -> the answer fully answers the question.

### Question
{pergunta}


### Answer
{resposta}


Be strict and return only the score (between 0.0 and 1.0, avoid giving exactly 0.0).
"""

PROMPT_RESUMO_HISTORICO = """
You are an assistant for multi-hop question answering. Below is a previous exchange between an AI
and a human. Summarize and condense that exchange, focusing on the entities discussed and the facts
already established. Use only the content of the exchange.

MESSAGES:
<history>
{historico}
</history>
"""

PROMPT_AVALIAR_CONTEXTO = """
You are a context grader. Decide whether the context below is valid for the question.
Answer with 'yes' or 'no'.

<context>
{contexto}
</context>

<question>
{pergunta}
</question>
"""

# ------------------------------------------------------------------------------
# EXPANSÃO EM TRÊS CONSULTAS (modo --sub-queries tres, o padrão)
#
# Assunto principal / termos alternativos / tópicos da resposta. Cada prompt
# devolve UMA linha de termos de busca, não uma frase descritiva: o texto vai
# direto para o embedder, e frase explicativa ("a pergunta trata de uma
# comparação entre duas revistas") dilui os nomes próprios que o índice casa.
# ------------------------------------------------------------------------------
PROMPT_EXP_ASSUNTO = """
What is the main subject of the question below?

Reply with one line of search terms: the entities and the topic, proper names
copied verbatim. No sentence, no explanation, no numbering.

Question: {pergunta}

Search terms:"""

PROMPT_EXP_SINONIMOS = """
Which alternative terms or synonyms could be used for the question below?

Include, on one line: alternative names, aliases, spelling variants, and
equivalent wording for the entities and concepts in the question. Keep the
original proper names as well. No sentence, no explanation, no numbering.

Question: {pergunta}

Alternative terms:"""

PROMPT_EXP_TOPICOS = """
Which topics must the answer to the question below cover?

Reply with one line of search terms naming those topics — the facts, attributes
or relations that have to be found. Keep proper names verbatim. No sentence, no
explanation, no numbering.

Question: {pergunta}

Topics:"""


# ------------------------------------------------------------------------------
# Sub-queries voltadas a BUSCA POR ENTIDADE (modo --sub-queries entidades)
#
# As sub-queries do projeto descrevem a pergunta ("qual o assunto principal",
# "qual o objetivo"). Isso serve a busca temática no corpus agrícola, mas no
# HotpotQA a recuperação é lookup de entidade: a paráfrase apaga justamente os
# nomes próprios que o índice precisa casar. Estas duas devolvem termos de busca.
# ------------------------------------------------------------------------------
PROMPT_SUBQUERY_ENTIDADES = """
List the named entities from the question below, exactly as written: people,
works, organizations, places, dates. Nothing else — no explanation, no numbering.

Question: {pergunta}

Entities:"""

PROMPT_SUBQUERY_SEGUNDO_HOP = """
The question below needs two lookups to answer. Write the search phrase for the
SECOND lookup: the fact that has to be found once the first entity is known.
Keep proper names verbatim. One line, no explanation.

Question: {pergunta}

Search phrase:"""


# Nomes que o HPO sobrescreve em GraphState_full quando --prompts hotpot.
PROMPTS_HOTPOT = {
    "PROMPT_GRADER": PROMPT_GRADER,
    "PROMPT_GRADER_MMR": PROMPT_GRADER_MMR,
    "PROMPT_ANSWER": PROMPT_ANSWER,
    "PROMPT_ANSWER_WITHOUT_HISTORY": PROMPT_ANSWER_WITHOUT_HISTORY,
    "PROMPT_ANSWER_FAULT": PROMPT_ANSWER_FAULT,
    "PROMPT_QUERY_ASSUNTO": PROMPT_QUERY_ASSUNTO,
    "PROMPT_QUERY_OBJETIVO": PROMPT_QUERY_OBJETIVO,
    "PROMPT_QUERY_PONTOS_PRINCIPAIS": PROMPT_QUERY_PONTOS_PRINCIPAIS,
    "PROMPT_QUERY_CONTEUDO_RESPOSTA": PROMPT_QUERY_CONTEUDO_RESPOSTA,
    "PROMPT_QUERY_INFORMACOES_RELEVANTES_SOBRE": PROMPT_QUERY_INFORMACOES_RELEVANTES_SOBRE,
    "PROMPT_REVIEW": PROMPT_REVIEW,
    "PROMPT_FALLBACK": PROMPT_FALLBACK,
    "PROMPT_RESUMO_HISTORICO": PROMPT_RESUMO_HISTORICO,
    "PROMPT_AVALIAR_CONTEXTO": PROMPT_AVALIAR_CONTEXTO,
}