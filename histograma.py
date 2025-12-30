import json
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Ler dataset
# ---------------------------------------------------------
with open("config_top200.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# ---------------------------------------------------------
# 2. Contar palavras de cada doc_text
# ---------------------------------------------------------
word_counts = [len(item["doc_text"].split()) for item in data]

# ---------------------------------------------------------
# 3. Plotar histograma
# ---------------------------------------------------------
plt.figure(figsize=(8, 6))
plt.hist(word_counts, bins=20, edgecolor="black")
plt.xlabel("Word Count")
plt.ylabel("Frequency")
plt.title("Histogram of Word Counts per Example")
plt.tight_layout()

# ---------------------------------------------------------
# 4. Salvar
# ---------------------------------------------------------
plt.savefig("histograma_palavras.png", dpi=300)
print("Histograma salvo como histograma_palavras.png")
