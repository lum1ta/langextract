import json

INPUT = "config.json"
OUTPUT = "config_top200.json"

KEY = "prompt"  # campo usado para medir tamanho

# 1. Carregar lista do JSON
with open(INPUT, "r", encoding="utf-8") as f:
    items = json.load(f)

# 2. Ordenar por tamanho do campo escolhido
items_sorted = sorted(
    items,
    key=lambda x: len(json.dumps(x.get(KEY, ""))),
    reverse=True
)

# 3. Pegar os 200 maiores
top200 = items_sorted[:200]

# 4. Salvar novo JSON
with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(top200, f, ensure_ascii=False, indent=2)

print("Pronto! Gerado:", OUTPUT)
