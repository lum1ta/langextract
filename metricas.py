import json
import jsonlines
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ---------------------------------------------------------
# Função para carregar entidades (JSON)
# ---------------------------------------------------------
def load_entities_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    result = {}
    for item in data:
        doc_id = item["doc_id"]
        ents = {(e["text"], e["label"]) for e in item["entities"]}
        result[doc_id] = ents
    return result


# ---------------------------------------------------------
# Função para carregar entidades (JSONL)
# ---------------------------------------------------------
def load_entities_jsonl(jsonl_path):
    result = {}
    with jsonlines.open(jsonl_path) as reader:
        for obj in reader:
            doc_id = obj["doc_id"]
            ents = {(e["text"], e["label"]) for e in obj["entities"]}
            result[doc_id] = ents
    return result


# ---------------------------------------------------------
# Função para calcular métricas
# ---------------------------------------------------------
def compute_metrics(gold, pred, tempo_total):
    total = 0
    correct = 0

    for doc_id in gold:
        gold_set = gold.get(doc_id, set())
        pred_set = pred.get(doc_id, set())

        total += len(gold_set)
        correct += len(gold_set.intersection(pred_set))

    accuracy = correct / total if total > 0 else 0
    docs_per_second = len(pred) / tempo_total

    return accuracy, docs_per_second


# ---------------------------------------------------------
# 1. Carregar arquivos
# ---------------------------------------------------------
gold = load_entities_json("config_top200.json")

pred_A = load_entities_jsonl("extractions_runA.jsonl")
pred_B = load_entities_jsonl("extractions_runB.jsonl")

# Tempos de execução (em segundos)
tempo_A = 524.52
tempo_B = 2085.74

# ---------------------------------------------------------
# 2. Calcular métricas (sem error rate)
# ---------------------------------------------------------
acc_A, vel_A = compute_metrics(gold, pred_A, tempo_A)
acc_B, vel_B = compute_metrics(gold, pred_B, tempo_B)

# ---------------------------------------------------------
# 3. Preparar DataFrame SEM Error Rate
# ---------------------------------------------------------
data = {
    "Métrica": ["Accuracy", "Docs/s", "Accuracy", "Docs/s"],
    "Valor": [acc_A, vel_A, acc_B, vel_B],
    "Modelo": ["Prompt mais detalhado", "Prompt mais detalhado",
               "Prompt simples", "Prompt simples"],
}

df = pd.DataFrame(data)

# ---------------------------------------------------------
# 4. Gráfico comparativo
# ---------------------------------------------------------
sns.set(style="whitegrid")

palette = {
    "Prompt mais detalhado": "#D862C4",
    "Prompt simples": "#0F78F1"
}

plt.figure(figsize=(10, 6))
sns.barplot(
    data=df,
    x="Métrica",
    y="Valor",
    hue="Modelo",
    palette=palette
)

plt.title("Comparação – Prompt Detalhado vs Prompt Simples", fontsize=12)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()

plt.savefig("comparacao_metricas.png", dpi=300)
print("Gráfico salvo como comparacao_metricas.png")
