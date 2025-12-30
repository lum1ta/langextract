import json
import jsonlines
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# 1. Ler gabarito
# ---------------------------------------------------------
with open("config_top200.json", "r", encoding="utf-8") as f:
    gold_data = json.load(f)

gold_entities = {}
for item in gold_data:
    doc_id = item["doc_id"]
    ents = {(e["text"], e["label"]) for e in item["entities"]}
    gold_entities[doc_id] = ents

# ---------------------------------------------------------
# 2. Ler predições extractions_top200.jsonl
# ---------------------------------------------------------
pred_entities = {}
with jsonlines.open("extractions_top200.jsonl") as reader:
    for obj in reader:
        doc_id = obj["doc_id"]
        ents = {(e["text"], e["label"]) for e in obj["entities"]}
        pred_entities[doc_id] = ents

# ---------------------------------------------------------
# 3. Calcular accuracy e error rate
# ---------------------------------------------------------
total = 0
correct = 0

for doc_id in gold_entities:
    gold = gold_entities.get(doc_id, set())
    pred = pred_entities.get(doc_id, set())

    total += len(gold)
    correct += len(gold.intersection(pred))

accuracy = correct / total if total > 0 else 0
error_rate = 1 - accuracy

# ---------------------------------------------------------
# 4. Calcular velocidade (docs/segundo)
# ---------------------------------------------------------
num_docs = len(pred_entities)
tempo_total = 524.52  # segundos
docs_per_second = num_docs / tempo_total

# ---------------------------------------------------------
# 5. Mostrar métricas
# ---------------------------------------------------------
print("Total docs:", num_docs)
print(f"Accuracy: {accuracy:.4f}")
print(f"Error Rate: {error_rate:.4f}")
print(f"Velocidade: {docs_per_second:.2f} docs/s")

# ---------------------------------------------------------
# 6. Gráfico usando Seaborn
# ---------------------------------------------------------
metric_names = ["Accuracy", "Error Rate", "Docs/s"]
metric_values = [accuracy, error_rate, docs_per_second]

sns.set(style="whitegrid")

# Cor vibrante para todas as barras
vibrant_color = ["#6D0FE7"] * len(metric_values)

plt.figure(figsize=(8, 6))
sns.barplot(
    x=metric_names,
    y=metric_values,
    palette=vibrant_color
)

plt.title("Métricas do Modelo", fontsize=14)
plt.ylabel("Valor", fontsize=12)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("metricas.png", dpi=300)
print("Gráfico salvo como metricas.png")
