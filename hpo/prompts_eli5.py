"""
Prompts em inglês, generalistas, para QA de resposta longa (ELI5 e afins).

Mesmos nomes e placeholders dos prompts do projeto e de prompts_hotpot.py, para
serem instalados sobre o GraphState_full sem editar o grafo. Diferenças em
relação ao HotpotQA:

  * Resposta: parágrafo explicativo em prosa, não um span. Sem "Answer:", sem
    markdown e sem listas — as referências do ELI5 são prosa corrida, e o ROUGE
    penaliza estrutura que não existe nelas. Tamanho orientado (~100–200
    palavras), porque ROUGE-L e F1 caem tanto com respostas curtas demais
    (cobertura) quanto longas demais (precisão).
  * Graders: sem viés de domínio (nada de "multi-hop", "Wikipedia", "agricultura");
    julgam se o documento ajuda a EXPLICAR, que é o que uma resposta longa precisa.
  * Expansão de consulta: os mesmos três eixos (assunto, sinônimos, tópicos), em
    termos genéricos.

Os graders seguem o padrão de penalidades progressivas do prompts.py original
(nota inicial 1.0 e descontos), que é o que o parser de nota espera.
"""

PROMPT_GRADER = """
You are a Context Relevance grader for a question-answering assistant. Your goal is
to judge whether the document below helps to answer and explain the user question.

GRADING METHOD (PROGRESSIVE PENALTIES):
Start from the MAXIMUM score of 1.0 and subtract the penalties that apply:

- INITIAL SCORE: 1.0
- PENALTY 1 (No key content): if the document does NOT state the answer NOR a fact,
  mechanism, cause or definition needed to explain it, subtract -0.1.
- PENALTY 2 (No supporting detail): if the document ALSO lacks examples, context,
  figures or background about the concepts in the question, subtract a further -0.1.
- PENALTY 3 (Superficiality): if the document only mentions the keywords in passing,
  adding no explanatory value, subtract a further -0.5.
- EXTREME PENALTY (Absolute noise): if the document is about a different subject that
  merely shares words with the question, the score is immediately 0.0.

### Document
{doc}

### Question
{pergunta}

Compute the score mentally by subtracting the penalties from 1.0.
Reply ONLY with the score as a number. No words, no justification. Just the number.

Score:"""

PROMPT_GRADER_MMR = """
You are a Context Diversity grader (MMR) for a question-answering assistant. Your goal
is to approve documents that add useful background or a complementary perspective
for explaining the answer.

GRADING METHOD (PROGRESSIVE PENALTIES):
Start from the MAXIMUM score of 1.0 and subtract the penalties that apply:

- INITIAL SCORE: 1.0
- PENALTY 1 (No useful diversity): if the document does NOT bring background,
  related concepts, causes, consequences, examples or context that would enrich the
  explanation, subtract -0.2.
- PENALTY 2 (Lack of focus): if the document is too generic to help understand the
  question, subtract a further -0.3.
- EXTREME PENALTY (Absolute noise): if the document is about an unrelated subject,
  the score is immediately 0.0.

### Document
{doc}

### Question
{pergunta}

Compute the score mentally by subtracting the penalties from 1.0.
Reply ONLY with the score as a number. No words, no justification. Just the number.

Score:"""

_REGRAS_RESPOSTA = """Rules:
- Explain the answer clearly, as you would to a curious person without specialist
  background: state the answer, then the reason or mechanism behind it.
- Ground your explanation in the documents. Use them for facts, causes and examples.
- If the documents only partly cover the question, complete the explanation with
  well-established general knowledge, without inventing specific names, numbers or
  dates.
- Write plain prose in one to three short paragraphs, about 100 to 200 words.
- Do not use headings, bullet points, markdown, or a preamble such as "Answer:" or
  "Based on the documents". Do not mention the documents."""

PROMPT_ANSWER = """
You are a helpful assistant that answers questions with clear explanations.

Documents:
<documents>
{contexto}
</documents>

Conversation so far:
<history>
{historico}
</history>

Question: {pergunta}

""" + _REGRAS_RESPOSTA + """

Explanation:"""

PROMPT_ANSWER_WITHOUT_HISTORY = """
You are a helpful assistant that answers questions with clear explanations.

Documents:
<documents>
{contexto}
</documents>

Question: {pergunta}

""" + _REGRAS_RESPOSTA + """

Explanation:"""

PROMPT_ANSWER_FAULT = """
You are a helpful assistant. No supporting document was found for the question below.
Give a short, careful explanation from well-established general knowledge, in plain
prose (about 60 to 120 words), without inventing specific names, numbers or dates.
Do not use markdown or a preamble.

Question: {pergunta}

Explanation:"""

PROMPT_QUERY_ASSUNTO = """
What is the main subject of the question below? Describe it in one short line,
naming the key concepts. No explanation.

Question: {pergunta}

Subject:"""

PROMPT_QUERY_OBJETIVO = """
What must be explained to answer the question below? Describe the goal in one short
line. No explanation.

Question: {pergunta}

Goal:"""

PROMPT_QUERY_PONTOS_PRINCIPAIS = """
List, on one line, the main points a good answer to the question below should
address. No sentences, no numbering.

Question: {pergunta}

Main points:"""

PROMPT_QUERY_CONTEUDO_RESPOSTA = """
Describe in one line the kind of content that would answer the question below
(a definition, a cause, a process, a comparison, an example...). No explanation.

Question: {pergunta}

Expected content:"""

PROMPT_QUERY_INFORMACOES_RELEVANTES_SOBRE = """
Which background information would help to explain the answer to the question below?
Reply with one line of search terms. No sentences, no numbering.

Question: {pergunta}

Background terms:"""

PROMPT_REVIEW = """
You are a grader. Judge whether the answer is grounded in the provided context, from 0.0
to 1.0 in floating point, using the following criteria:
Criterion 1: compare the content of the answer with the context, penalizing claims that
the context does not support.
Criterion 2: penalize specific facts (names, numbers, dates) that are absent from the
context.

Scale (intermediate values are allowed):
Close to 0.0 -> the answer ignores the context.
Close to 0.5 -> the answer partly uses the context and adds unsupported content.
Close to 1.0 -> the answer is supported by the context.

### Answer
{resposta}

### Context
{contexto}

Answer only with the score (between 0.0 and 1.0) and be strict (avoid giving exactly 0.0).
"""

PROMPT_FALLBACK = """
You are a grader. Judge whether the answer explains what the question asks, from 0.0 to
1.0 (intermediate values are allowed):

Close to 0.0 -> the answer does not address the question.
Close to 0.5 -> the answer addresses the question but leaves out an important part.
Close to 1.0 -> the answer fully explains what was asked.

### Question
{pergunta}

### Answer
{resposta}

Be strict and return only the score (between 0.0 and 1.0, avoid giving exactly 0.0).
"""

PROMPT_RESUMO_HISTORICO = """
Below is a previous exchange between an assistant and a user. Summarize it briefly,
keeping the topics discussed and the facts already established. Use only the content
of the exchange.

<history>
{historico}
</history>
"""

PROMPT_AVALIAR_CONTEXTO = """
You are a context grader. Decide whether the context below is useful to answer the
question. Answer with 'yes' or 'no'.

<context>
{contexto}
</context>

<question>
{pergunta}
</question>
"""

# Expansão de consulta em três eixos (modo --sub-queries tres)
PROMPT_EXP_ASSUNTO = """
What is the main subject of the question below?

Reply with one line of search terms: the key concepts and entities. No sentence, no
explanation, no numbering.

Question: {pergunta}

Search terms:"""

PROMPT_EXP_SINONIMOS = """
Which alternative terms could be used to search for the question below?

Reply with one line: synonyms, related technical terms, and plain-language wording for
the concepts in the question. No sentence, no explanation, no numbering.

Question: {pergunta}

Alternative terms:"""

PROMPT_EXP_TOPICOS = """
Which topics must an explanation of the question below cover?

Reply with one line of search terms naming those topics — causes, mechanisms,
processes or effects involved. No sentence, no explanation, no numbering.

Question: {pergunta}

Topics:"""

PROMPTS_ELI5 = {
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
PROMPTS_EXPANSAO_ELI5 = (PROMPT_EXP_ASSUNTO, PROMPT_EXP_SINONIMOS, PROMPT_EXP_TOPICOS)