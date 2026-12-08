"""Quick sanity-check utility: prints category/difficulty/route distribution
for the locked golden_dataset.json. Handy to re-run whenever the dataset changes."""
import json
import os
from collections import Counter

path = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
with open(path, encoding="utf-8") as f:
    data = json.load(f)

print(f"Total questions: {len(data)}\n")
print("By category:", dict(Counter(d["category"] for d in data)))
print("By difficulty:", dict(Counter(d["difficulty"] for d in data)))
print("By expected_route:", dict(Counter(d["expected_route"] for d in data)))
print("By expects_plot:", dict(Counter(d["expects_plot"] for d in data)))

sql_count = sum(1 for d in data if d["reference_sql"])
print(f"\nQuestions with reference SQL: {sql_count}/{len(data)}")
print(f"Questions with captured reference result: {sum(1 for d in data if d['reference_result'] is not None)}/{len(data)}")
