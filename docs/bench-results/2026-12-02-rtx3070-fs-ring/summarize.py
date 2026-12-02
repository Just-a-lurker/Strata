"""Summarize a bench_ram_lookahead.py run folder: per arm, medians over rounds, and what the engine logs said."""
import json
import re
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])
rows = [json.loads(l) for l in (d / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
logs = [json.loads(l) for l in (d / "logs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
arms = list(dict.fromkeys(r["arm"] for r in rows))


def med(xs):
    xs = [x for x in xs if x]
    return statistics.median(xs) if xs else float("nan")


def spread(xs):
    xs = [x for x in xs if x]
    return (min(xs), max(xs)) if xs else (float("nan"), float("nan"))


base = None
print(f"{'arm':10} {'chat decode':>12} {'(min-max)':>13} {'long decode':>12} {'long prompt':>12} {'ready s':>8} {'free RAM':>9}  rounds")
for a in arms:
    rr = [r for r in rows if r["arm"] == a]
    # per round: the median of the three chat replies' decode speeds; then the median over rounds
    per_round = [med([r["decode"] for r in rr if r["round"] == k and r["req"].startswith("chat")]) for k in sorted({r["round"] for r in rr})]
    chat = med(per_round)
    lo, hi = spread(per_round)
    long_d = med([r["decode"] for r in rr if r["req"] == "long"])
    long_p = med([r["prompt"] for r in rr if r["req"] == "long"])
    ready = med([r["ready_s"] for r in rr])
    free = med([r["free_ram_start"] for r in rr])
    if base is None:
        base = chat
    print(f"{a:10} {chat:12.2f} {f'({lo:.1f}-{hi:.1f})':>13} {long_d:12.2f} {long_p:12.1f} {ready:8.0f} {free:8.1f}G  {len(per_round)}"
          f"   x{chat / base:.3f} vs {arms[0]}")

print("\nengine logs (per arm, all rounds):")
for a in arms:
    ll = [x for x in logs if x["arm"] == a]
    hits = [float(h) for x in ll for h in x.get("hit", [])[1:]]          # skip each start's 1-token warm-up request
    pcie = [float(p) for x in ll for p in x.get("pcie", [])[1:]]
    ram = sorted({v for x in ll for v in x.get("ramcopy", [])})
    pinned = sorted({v for x in ll for v in x.get("pinned", [])})
    slots = sorted({v for x in ll for v in x.get("slots", [])})
    print(f"  {a:10} hit rate median {med(hits):5.1f}%  GPU-over-PCIe median {med(pcie):5.1f}%  RAM copy {ram} GiB  "
          f"pinned {pinned} GiB  VRAM slots {slots}")
    for x in ll:
        for k in ("fs", "l3", "la"):
            if x.get(k):
                print(f"      r{x['round']} {x[k][:260]}")

print("\nidentical reply texts across arms (per request, round 0):")
for tag in dict.fromkeys(r["req"] for r in rows):
    texts = {a: next((r["text"] for r in rows if r["arm"] == a and r["req"] == tag and r["round"] == 0), None) for a in arms}
    ref = texts[arms[0]]
    same = [a for a in arms if texts[a] == ref]
    print(f"  {tag:6} same as {arms[0]}: {', '.join(same)}")
