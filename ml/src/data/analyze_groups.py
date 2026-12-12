import csv
from collections import Counter, defaultdict

with open("data/processed/manifest.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

parent = {}

def find(x):
    parent.setdefault(x, x)
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    parent[find(b)] = find(a)

for row in rows:
    ids = row["video_id"].split("_")
    for i in ids:
        union(ids[0], i)

groups = defaultdict(list)

for row in rows:
    group = find(row["video_id"].split("_")[0])
    groups[group].append(row)

print("Total videos:", len(rows))
print("Unique source IDs:", len(parent))
print("Independent groups:", len(groups))
print("Group size distribution:", dict(Counter(map(len, groups.values()))))

print("\nLargest groups:")

for group, videos in sorted(groups.items(), key=lambda x: len(x[1]), reverse=True)[:10]:
    print(group, "Videos:", len(videos), "Labels:", dict(Counter(v["label"] for v in videos)))

print("\nGroups containing real videos:", sum(any(v["label"] == "0" for v in videos) for videos in groups.values()))
print("Groups containing fake videos:", sum(any(v["label"] == "1" for v in videos) for videos in groups.values()))
