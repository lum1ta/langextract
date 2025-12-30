import json
import os
import textwrap
import time
from tqdm import tqdm
import langextract as lx

# -------------------------------------------
# Load config_top200.json (lista na raiz)
# -------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config_top200.json")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    documents = json.load(f)  # JSON é lista diretamente

# -----------------------------
# Prompt e exemplo
# -----------------------------
prompt = textwrap.dedent("""
Você é um sistema de reconhecimento de entidades nomeadas seguindo o esquema do corpus PPORTAL_NER.

Sua tarefa é extrair entidades exatamente nas seguintes categorias:
PER: pessoas
LOC: locais físicos naturais
GPE: entidades geopolíticas
ORG: organizações
DATE: datas explícitas
""")

examples = [
    lx.data.ExampleData(
        text=(
            "Eu sou um cérebro, Watson. O resto é mero apêndice."
            "ET... Telefone...Minha casa."
            "Totó, acho que não estamos mais no Kansas."
            "A última vez que a vi foi em 1889.Linda como nunca."
            "Vi no jornal uma notícia sobre os furtos dos Capitães da Areia"
        ),
        extractions=[
            lx.data.Extraction(extraction_class="PER", extraction_text="Watson"),
            lx.data.Extraction(extraction_class="LOC", extraction_text="casa"),
            lx.data.Extraction(extraction_class="GPE", extraction_text="Kansas"),
            lx.data.Extraction(extraction_class="DATE", extraction_text="1889"),
            lx.data.Extraction(extraction_class="ORG", extraction_text="Capitães de Areia"),
        ]
    )
]

# -----------------------------
# Arquivo de saída
# -----------------------------
OUTPUT_JSONL = os.path.join(BASE_DIR, "extractions_top200.jsonl")
open(OUTPUT_JSONL, "w").close()  # limpar arquivo

# -----------------------------
# Timer total
# -----------------------------
start_time = time.time()

# -----------------------------
# Loop com tqdm + RETRY
# -----------------------------
for doc in tqdm(documents, desc="Extraindo entidades", unit="doc"):

    text = doc.get("doc_text", "")

    # Ignorar documentos vazios
    if not text or not text.strip():
        print(f"doc_id {doc.get('doc_id')} ignorado — texto vazio.")
        continue

    max_attempts = 5
    result = None

    for attempt in range(max_attempts):
        try:
            result = lx.extract(
                text_or_documents=text,
                prompt_description=prompt,
                examples=examples,
                model_id="llama3.3:latest",
                model_url="http://localhost:44000/",
            )
            break

        except Exception as e:
            print("\nErro de conexão com Ollama!")
            print(f"Tentativa {attempt+1}/{max_attempts}")
            print(f"Motivo: {str(e)}")
            print("-" * 60)
            print(text[:500] + ("..." if len(text) > 500 else ""))
            print("-" * 60)
            time.sleep(3)

    else:
        print(f" Falha permanente ao processar doc_id {doc.get('doc_id')}. Pulando.")
        continue

    # -----------------------------
    # Extrair entidades
    # -----------------------------
    entities = []

    if result and result.extractions:
        for ext in result.extractions:
            if ext.extraction_text and ext.extraction_text.strip():
                entities.append({
                    "label": ext.extraction_class,
                    "text": ext.extraction_text
                })
    else:
        print(f"⚠ doc_id {doc.get('doc_id')}: modelo retornou 0 entidades.")

    # -----------------------------
    # salvar resultado
    # -----------------------------
    with open(OUTPUT_JSONL, "a", encoding="utf-8") as out:
        out.write(json.dumps({
            "doc_id": doc.get("doc_id"),
            "text": text,
            "entities": entities
        }, ensure_ascii=False) + "\n")

# -----------------------------
# Fim: calcular tempo total
# -----------------------------
end_time = time.time()
total_seconds = end_time - start_time
total_minutes = total_seconds / 60

# Salvar tempo em arquivo
OUTPUT_TIME = os.path.join(BASE_DIR, "tempo_extracao.txt")
with open(OUTPUT_TIME, "w", encoding="utf-8") as f:
    f.write(f"Tempo total de extração: {total_seconds:.2f} segundos ({total_minutes:.2f} minutos)\n")

print("\n Finalizado com sucesso!")
print(f"Arquivo salvo em: {OUTPUT_JSONL}")
print(f"Tempo total: {total_seconds:.2f} segundos ({total_minutes:.2f} minutos)")
print(f"Tempo registrado em: {OUTPUT_TIME}")
