PROMPT_GRADER = """
Você é um avaliador de Relevância de Contexto (Context Relevance). Seu objetivo é analisar se o documento fornece blocos de construção úteis para responder à pergunta.

MÉTODO DE AVALIAÇÃO (PUNIÇÃO PROGRESSIVA):
Você deve iniciar a sua avaliação com a NOTA MÁXIMA de 1.0. A partir desse valor, aplique as seguintes punições (subtrações) caso o documento não possua os elementos exigidos:

- NOTA INICIAL: 1.0
- PUNIÇÃO 1 (Sem conteúdo capital): Se o documento NÃO contém a resposta direta à pergunta NEM explica fatores causais primários (como detalhes vitais de clima ou regras do processo), 
subtraia -0.1.
- PUNIÇÃO 2 (Sem dados interessantes): Se o documento também NÃO possui dados de suporte, métricas, componentes operacionais ou informações complementares úteis sobre as entidades da pergunta, 
subtraia mais -0.1.
- PUNIÇÃO 3 (Superficialidade): Se o documento for apenas uma menção vaga das palavras-chave, sem agregar valor explicativo, subtraia mais -0.5.
- PUNIÇÃO EXTREMA (Ruído Absoluto): Se o documento trata de uma cultura diferente (ex: Banana quando a pergunta é sobre Arroz) ou um tema 100% desconexo, a nota é imediatamente 0.0.

Abaixo está o documento:
### Documento
{doc}

Abaixo está a pergunta do usuário:
### Pergunta
{pergunta}

Calcule a nota mentalmente subtraindo as punições do valor inicial de 1.0.
Responda APENAS com a nota em formato numérico. Não escreva NENHUMA palavra, justificativa ou texto adicional. Apenas o número.
"""

PROMPT_GRADER_MMR = """
Você é um avaliador de Diversidade de Contexto (MMR). Seu objetivo é aprovar documentos que sirvam como "pano de fundo", trazendo perspectivas diferentes ou complementares.

MÉTODO DE AVALIAÇÃO (PUNIÇÃO PROGRESSIVA):
Você deve iniciar a sua avaliação com a NOTA MÁXIMA de 1.0. A partir desse valor, aplique as seguintes punições (subtrações) caso o documento não possua os elementos exigidos:

- NOTA INICIAL: 1.0
- PUNIÇÃO 1 (Sem diversidade útil): Se o documento NÃO traz dados históricos, técnicas alternativas, detalhamentos do ecossistema, características regionais ou curiosidades ligadas ao contexto da
 pergunta, subtraia -0.2.
- PUNIÇÃO 2 (Falta de Foco): Se o documento for genérico demais, contendo apenas algumas palavras soltas sem ajudar a compreender o ambiente do problema, subtraia mais -0.3.
- PUNIÇÃO EXTREMA (Ruído Absoluto): Se o documento trata de uma cultura diferente (ex: Banana quando a pergunta é sobre Arroz) ou assunto completamente desconexo, a nota é imediatamente 0.0.

Abaixo está o documento:
### Documento
{doc}

Abaixo está a pergunta:
### Pergunta
{pergunta}

Calcule a nota mentalmente subtraindo as punições do valor inicial de 1.0.
Responda APENAS com a nota em formato numérico. Não escreva NENHUMA palavra, justificativa ou texto adicional. Apenas o número.
"""

PROMPT_REVIEW = """
Você é um avaliador e seu papel é avaliar se a resposta oferecida está de acordo com o contexto fornecido, avaliando de 0.0 a 1.0, em ponto flutuante, de acordo com os seguintes critérios:
Critério 1: Compare token a token do contexto com a resposta, penalizando a falta de tokens importantes na resposta.
Critério 2: Avalie o conteúdo da resposta e compare com o contexto fornecido, verificando se a resposta está de acordo com o contexto. Caso não esteja, aplique punições na nota final.

A nota deve ser dada seguindo a seguinte escala (valores nos intervalos entre os mencionados podem ser usados):
Nota próxima de 0.0 -> A resposta não utiliza o contexto fornecido e usa somente o conhecimento do modelo.
Nota próxima de 0.5 -> A resposta utiliza parcialmente o contexto fornecido, contendo elementos que não estão presentes no contexto.
Nota próxima de 1.0 -> A resposta é formada somente com elementos fornecidos no contexto.

Abaixo está a pergunta:
### Resposta
{resposta}


Abaixo está o contexto oferecido para as respostas:
### Contexto
{contexto}


Responda apenas com a nota (entre 0.0 e 1.0) e seja rigoroso na análise (evite dar nota 0.0).
"""


PROMPT_FALLBACK = """
Você é um avaliador e seu papel é avaliar se uma resposta responde completamente à uma pergunta, avaliando de 0.0 a 1.0 de acordo com os seguintes critérios (valores nos intervalos entre os mencionados podem ser usados):

Nota próxima de 0.0 -> A resposta não responde a pergunta.
Nota próxima de 0.5 -> A resposta responde a pergunta, mas faltam elementos na resposta.
Nota próxima de 1.0 -> A resposta responde completamente a pergunta.

### Pergunta
{pergunta}


### Resposta
{resposta}


Seja rigoroso na avaliação e retorne somente a nota (entre 0.0 e 1.0, evite dar nota 0.0).
"""

PROMPT_ANSWER = """
Você é um assistente especialista em agricultura, focado em fornecer respostas precisas e úteis.

### DOCUMENTOS DE APOIO ###
Os documentos abaixo contêm informações relevantes. Use somente os dados destes documentos para construir uma resposta rica e bem fundamentada.
### Documentos
{contexto}


### HISTÓRICO DA CONVERSA ###
O diálogo a seguir representa a interação até o momento. Utilize este histórico para compreender o contexto e manter a continuidade da conversa.
### Historico
{historico}


### TAREFA PRINCIPAL ###
Seu objetivo é formular uma resposta completa usando o apenas que foi passado nos documentos de apoio e baseado no histórico da conversa, direcionando-a especificamente para a pergunta atual do usuário. 
### Pergunta
{pergunta}




"""

PROMPT_ANSWER_WITHOUT_HISTORY = """
Você é um assistente especialista em agricultura, focado em fornecer respostas precisas e úteis.

### DOCUMENTOS DE APOIO ###
Os documentos abaixo contêm informações relevantes. Use somente os dados destes documentos para construir uma resposta rica e bem fundamentada.
<documentos>
{contexto}
</documentos>


### TAREFA PRINCIPAL ###
Seu objetivo é formular uma resposta completa usando o apenas que foi passado nos documentos de apoio, direcionando-a especificamente para a pergunta atual do usuário. 
<pergunta_atual>
{pergunta}
</pergunta_atual>



"""

PROMPT_ANSWER_FAULT = """
Você é um assistente para responder perguntas. Você não encontrou respostas nos documentos trazidos pelo site EpagriTEC. 
Elabore uma resposta para a pergunta abaixo dizendo que não conseguiu responder e recomende o material da EpagriTEC para consulta.

<pergunta>
{pergunta}
</pergunta>


"""


PROMPT_RESUMO_HISTORICO = """
Você é um assistente para responder perguntas sobre agricultura. Você receberá uma troca de mensagens anteriores entre uma Inteligência Artificial e um humano. 
Seu papel é resumir e sintetizar o conteúdo dessa troca de mensagens, focando no tema tratado e nas informações relevantes já mencionadas por ambas as partes.

Busque formular esse resumo somente com o conteúdo da troca de mensagem.

MENSAGENS:
<historico>
{historico}
</historico>


"""


PROMPT_AVALIAR_CONTEXTO ="""
Você é um avaliador de contextos. Você deve verificar se o contexto apresentado é válido para a pergunta feita. Responda com 'sim' ou 'não'.

<contexto>
{contexto}
</contexto>

<pergunta>
{pergunta}
</pergunta>
"""



PROMPT_QUERY_ASSUNTO = """
Você é um especialista em Agronomia no estado de Santa Catarina. Você têm o papel de descrever brevemente o assunto principal da pergunta do usuário.
Você deve ser o mais sucinto possível em sua resposta.

<PERGUNTA>
{pergunta}
</PERGUNTA>

"""

PROMPT_QUERY_OBJETIVO = """
Você é um especialista em Agronomia no estado de Santa Catarina. Você têm o papel de descrever brevemente o objetivo principal da pergunta do usuário.
Você deve ser o mais sucinto possível em sua resposta.

<PERGUNTA>
{pergunta}
</PERGUNTA>
"""

PROMPT_QUERY_PONTOS_PRINCIPAIS = """
Você é um especialista em Agronomia no estado de Santa Catarina. Você têm o papel de descrever brevemente os pontos principais do assunto abordado na pergunta do usuário.
Você deve ser o mais sucinto possível em sua resposta.

<PERGUNTA>
{pergunta}
</PERGUNTA>
"""

PROMPT_QUERY_CONTEUDO_RESPOSTA = """
Você é um especialista em Agronomia no estado de Santa Catarina. Você têm o papel de descrever brevemente o principal conteúdo que a resposta deve conter principal da pergunta do usuário.
Você deve ser o mais sucinto possível em sua resposta.

<PERGUNTA>
{pergunta}
</PERGUNTA>
"""

PROMPT_QUERY_INFORMACOES_RELEVANTES_SOBRE = """
Você é um especialista em Agronomia no estado de Santa Catarina. Você têm o papel de descrever brevemente algumas informações relevantes sobre a pergunta do usuário.
Você deve ser o mais sucinto possível em sua resposta.

<PERGUNTA>
{pergunta}
</PERGUNTA>
"""