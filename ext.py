import json
import os
import textwrap
import time
from tqdm import tqdm
import requests


# ============================================================
# Função para chamar o modelo 
# ============================================================
def get_llm_answer(message: str,
                    system_prompt: str,
                    api_url = 'http://localhost:44000',
                    model: str = 'llama3.3:latest'):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message}
        ],
        "format": "json",
        "seed": 42
    }

    s_time = time.time()
    resp = requests.post(
        f"{api_url}/v1/chat/completions",
        json=payload,
        timeout=360
    )
    elapsed = time.time() - s_time

    response = resp.json()
    answer = response["choices"][0]["message"]["content"].strip()
    return answer, elapsed


# ============================================================
# Carregar config_top200.json
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config_top200.json")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    documents = json.load(f)  # lista


# ============================================================
# Prompt e exemplo
# ============================================================
SYSTEM_PROMPT = textwrap.dedent("""
Você é um sistema de reconhecimento de entidades nomeadas seguindo o esquema do corpus PPORTAL_NER.

Sua tarefa é extrair entidades exatamente nas seguintes categorias:
PER — pessoas
LOC — locais físicos naturais
GPE — entidades geopolíticas
ORG — organizações
DATE — datas explícitas

Regras:
1.Sempre responda somente em JSON válido.
2.Todas as entidades a serem extraidas são do tipo texto e devem começar e finalizar com '"'
3.Nunca escreva nada fora do JSON.
4.Não invente entidades.
5.A resposta deve ter exatamente esta estrutura:

{
  "PER": [],
  "LOC": [],
  "GPE": [],
  "ORG": [],
  "DATE": []
}
Exemplos:
                                
Entrada:
Eu sou um cérebro, Watson. O resto é mero apêndice.
Saída:
 {
    "PER": [Watson]   
    "LOC": [],
    "GPE": [],
    "ORG": [],
    "DATE": []                                                       
}

Entrada:
ET... Telefone... Minha casa.
Saída:
{
    "PER": []
    "LOC": [Minha casa]
    "GPE": [],
    "ORG": [],
    "DATE": []
                          
}

Entrada:
Totó, acho que não estamos mais no Kansas.
Saída:
{
    "PER": [],
    "LOC": [],
    "GPE": [Kansas]
    "ORG": [],
    "DATE": []                            
}

Entrada:
A última vez que a vi foi em 1889.Linda como nunca.
Saída:
{
    "PER": [],
    "LOC": [],
    "GPE": [],
    "ORG": [],
    "DATE": [1889]                         
}
                                
Entrada:
Vi no jornal uma notícia sobre os furtos dos Capitães da Areia.
Saída:
{
    "PER": [],
    "LOC": [],
    "GPE": [],
    "ORG": [Capitães de Areia]
    "DATE": []
}

""")

# ============================================================
# Arquivo de saída JSONL
# ============================================================
OUTPUT_JSONL = os.path.join(BASE_DIR, "extractions_top200.jsonl")
open(OUTPUT_JSONL, "w").close()  # limpar


# ============================================================
# TIMER TOTAL
# ============================================================
start_time = time.time()


# ============================================================
# Loop principal com retry
# ============================================================
for doc in tqdm(documents, desc="Extraindo entidades", unit="doc"):
    text = doc.get("doc_text", "")

    if not text or not text.strip():
        print(f"doc_id {doc.get('doc_id')} ignorado — texto vazio.")
        continue

    # Tentativas automáticas
    max_attempts = 5
    result_json = None

    for attempt in range(max_attempts):
        answer = None
        try:

            # Mensagem enviada ao modelo = texto do documento
            full_message = text

            answer, elapsed = get_llm_answer(
                message=full_message,
                system_prompt=SYSTEM_PROMPT,
            )
            print(answer)
            # Tentar decodificar JSON
            result_json = json.loads(answer)
            print(result_json)
            break

        except Exception as e:
            print("\nErro ao chamar modelo!")
            print(f"Tentativa {attempt+1}/{max_attempts}")
            print("Motivo:", str(e))
            print(f'model_answer {answer}')
            print("-" * 60)
            print(text[:500] + ("..." if len(text) > 500 else ""))
            print("-" * 60)
            time.sleep(3)

    else:
        print(f" Falha permanente ao processar doc_id {doc.get('doc_id')}. Pulando.")
        continue

    # ============================================================
    # Extrair entidades
    # ============================================================
    entities = []
    print(result_json)
    if result_json:
        for label,texts in result_json.items():
            for texts in texts:
                entities.append({
                    "label": label,
                    "text": texts
    })
    else:
        print(f" doc_id {doc.get('doc_id')}: resposta do modelo sem campo 'entities'.")

    # ============================================================
    # Salvar no JSONL
    # ============================================================
    with open(OUTPUT_JSONL, "a", encoding="utf-8") as out:
        out.write(json.dumps({
            "doc_id": doc.get("doc_id"),
            "text": text,
            "entities": entities
        }, ensure_ascii=False) + "\n")

print("Arquivo salvo em:", OUTPUT_JSONL)

# ============================================================
# FIM — CALCULAR TEMPO TOTAL
# ============================================================
end_time = time.time()
total_seconds = end_time - start_time
total_minutes = total_seconds / 60

OUTPUT_TIME = os.path.join(BASE_DIR, "tempo_extracao.txt")
with open(OUTPUT_TIME, "w", encoding="utf-8") as f:
    f.write(f"Tempo total de extração: {total_seconds:.2f} segundos ({total_minutes:.2f} minutos)\n")

print("\nFinalizado com sucesso!")
print("Arquivo salvo em:", OUTPUT_JSONL)
print(f"Tempo total: {total_seconds:.2f} segundos ({total_minutes:.2f} minutos)")
print("Tempo registrado em:", OUTPUT_TIME)
