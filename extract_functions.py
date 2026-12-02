import re

# Para Modelos Llama
def _internal_extract_resposta_llama(resposta: str) -> str:
    padrao = r"(?:assistant\s*<\|end_header_id\|>\s*|assistant\n)(.*)"
    res = re.search(padrao, resposta, re.DOTALL)
    return res.group(1).strip() if res else resposta.strip()

def _internal_extract_resposta_gemma(resposta: str) -> str:
    # Ancorado no início: o Ollama devolve só a resposta, e um "model " no meio
    # do texto (comum em inglês) não pode cortar o que vem antes.
    padrao = r"^\s*model\s+(.*)"
    res = re.search(padrao, resposta, re.DOTALL)
    return res.group(1).strip() if res else resposta.strip()


def _internal_extract_resposta_gemma_2(resposta: str) -> str:
    """
    Extrai o último número decimal (ex: 0.5) encontrado na string.
    Ignora qualquer texto adicional, justificativas ou formatações erradas.
    """
    # Expressão regular para encontrar números decimais (ex: 0.1, 1.0, 0.85)
    padrao = r"\d+\.\d+"
    
    # Encontra todas as ocorrências de decimais no texto retornado
    matches = re.findall(padrao, resposta)
    
    if matches:
        # Retorna o último número encontrado. 
        # Isso é útil se o modelo disser: "Considerando a escala de 0.0 a 1.0, a nota é 0.8"
        return matches[-1]
    
    # Se não encontrar nenhum número decimal, tenta procurar por um inteiro isolado (ex: "1" ou "0")
    padrao_inteiro = r"\b\d+\b"
    matches_inteiro = re.findall(padrao_inteiro, resposta)
    if matches_inteiro:
         return matches_inteiro[-1]

    # Se falhar completamente, retorna vazio para acionar o retry no loop superior
    return ""


def _internal_extrair_descricao(texto: str) -> str:
    padrao = r"(-- DESCRIÇÃO --)\s*(.+?)(\s*-- Informações Complementares --|$)"
    resultado = re.search(padrao, texto, re.DOTALL)
    if resultado:
        descricao = resultado.group(1).strip()
        # print(f"Desc: {descricao} \n")
        return descricao
    else:
        padrao =  r"\s*(.+?)(\s*-- Informações Complementares --|$)"
        resultado = re.search(padrao, texto, re.DOTALL)
        if resultado:
            descricao = resultado.group(1).strip()
            # print(f"Desc: {descricao} \n")
            return descricao
    return texto[:1000]