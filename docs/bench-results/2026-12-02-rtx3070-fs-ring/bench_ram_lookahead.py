"""A/B the RAM look-ahead arms on one Strata config (Windows): restart the server per arm, alternate the arm order each round.

Based on terminal/tools/ab_engine.py (same prompts, greedy, same timings), with what Windows needs and what this A/B reads:
  - the server is stopped with its whole process tree (taskkill /T), and the next arm waits until no strata.exe is left;
  - every reply's full text is kept (an output-identity check between arms);
  - each arm's engine log is read afterwards: decode hit rate, GPU-over-PCIe share, the foresight ring's report,
    L3 prefetch and page-locking lines, the RAM copy size and the VRAM expert slots.

    python bench_ram_lookahead.py CONFIG.json ARM [ARM ...] [--rounds 3] [--out DIR]
    ARM = NAME:key=value,...   exe=PATH replaces the engine; every other key goes into the engine's environment.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

TERMINAL = Path(r"D:\Tools\Projects\Strata\terminal")
PORTABLE = Path(r"D:\Tools\Projects\StrataData")   # strata.cmd's LOCALAPPDATA / APPDATA, so component:strata-engine resolves
PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "List ten practical tips for learning a new language as an adult, one sentence each.",
)


def long_prompt(words: int) -> str:
    rng = random.Random(7)
    vocab = ("river stone market lantern copper winter garden signal harbor needle orbit velvet canyon ember "
             "ledger quartz meadow anchor violet thunder").split()
    body = " ".join(rng.choice(vocab) for _ in range(words))
    return f"Here is a list of words:\n{body}\n\nSummarize what kinds of words appear in the list, in five sentences."


def free_ram_gib() -> float:
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def engines_running() -> int:
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq strata.exe", "/NH"], capture_output=True, text=True).stdout
    return sum(1 for line in out.splitlines() if line.lower().startswith("strata.exe"))


def wait_no_engine(limit_s: float = 120) -> None:
    t0 = time.time()
    while engines_running() and time.time() - t0 < limit_s:
        time.sleep(2)
    time.sleep(5)   # the OS hands the pinned and locked pages back


def post(port: int, prompt: str, max_tokens: int) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                         "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 1800) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                if r.status == 200:
                    post(port, "Say hi.", 8)
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError("server not ready")


def stop_tree(proc: subprocess.Popen) -> None:
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        pass
    wait_no_engine()


PAT = {
    "hit": re.compile(r"decode expert cache hit rate: ([\d.]+)%"),
    "pcie": re.compile(r"more read by the GPU over PCIe[^(]*\(([\d.]+)% of all"),
    "ramcopy": re.compile(r"resident RAM mode: ([\d.]+) GiB of experts in RAM"),
    "pinned": re.compile(r"pinned ([\d.]+) GiB"),
    "slots": re.compile(r"expert cache (\d+) slots"),
    "fs": re.compile(r"(foresight (?:swap|ring)[^\n]*)"),
    "l3": re.compile(r"(L3 prefetch on[^\n]*)"),
    "partial": re.compile(r"(FileExpertSource: [^\n]*(?:prefix|page-lock)[^\n]*)"),
    "la": re.compile(r"(strata lookahead stats:[^\n]*)"),
}


def read_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    out: dict = {}
    for k, p in PAT.items():
        vals = p.findall(text)
        out[k] = vals[-1] if k in ("fs", "l3", "la") and vals else vals
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--long-words", type=int, default=6000)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "runs"))
    a = ap.parse_args()
    outdir = Path(a.out).resolve()   # absolute: the server runs in the terminal folder
    outdir.mkdir(parents=True, exist_ok=True)
    base = json.loads(Path(a.config).read_text(encoding="utf-8"))
    arms = []
    for s in a.arms:
        name, _, kv = s.partition(":")
        arms.append((name, dict(x.split("=", 1) for x in kv.split(",") if x)))
    reqs = [(f"chat{i}", p) for i, p in enumerate(PROMPTS)] + [("long", long_prompt(a.long_words))]
    rows_path = outdir / "rows.jsonl"
    res: dict = {n: [] for n, _ in arms}
    wait_no_engine()
    for rnd in range(a.rounds):
        order = arms if rnd % 2 == 0 else arms[::-1]
        for name, env in order:
            cfg = dict(base)
            e = dict(env)
            if "exe" in e:
                cfg["exe"] = e.pop("exe")
            cfg["port"] = a.port
            log = outdir / f"engine_{name}_r{rnd}.log"
            log.write_text("", encoding="utf-8")
            cfg["log"] = str(log)
            cpath = outdir / f"cfg_{name}.json"
            cpath.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
            penv = dict(os.environ, LOCALAPPDATA=str(PORTABLE / "Local"), APPDATA=str(PORTABLE / "Roaming"), **e)
            free0 = free_ram_gib()
            srv_log = open(outdir / f"server_{name}_r{rnd}.log", "w", encoding="utf-8", errors="replace")
            proc = subprocess.Popen([sys.executable, str(TERMINAL / "serve" / "server.py"), "--engine", "strata", "--config",
                                     str(cpath), "--port", str(a.port)], cwd=str(TERMINAL), env=penv, stdout=srv_log,
                                    stderr=subprocess.STDOUT)
            try:
                t0 = time.time()
                wait_ready(a.port, proc)
                ready = time.time() - t0
                print(f"round {rnd} {name}: ready in {ready:.0f} s (free RAM at start {free0:.1f} GiB)", flush=True)
                for tag, p in reqs:
                    r = post(a.port, p, a.max_new)
                    t = r.get("timings", {})
                    row = {"round": rnd, "arm": name, "req": tag, "decode": t.get("predicted_per_second"),
                           "prompt": t.get("prompt_per_second"), "prompt_n": t.get("prompt_n"),
                           "n": r.get("usage", {}).get("completion_tokens"), "ready_s": round(ready, 1),
                           "free_ram_start": round(free0, 2), "text": r["choices"][0]["message"].get("content", "")}
                    res[name].append(row)
                    with open(rows_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                    print(f"  {tag:6s} decode {row['decode']} tok/s  prompt {row['prompt']} tok/s ({row['prompt_n']})  "
                          f"n {row['n']}", flush=True)
            except Exception as ex:
                print(f"round {rnd} {name}: FAILED: {ex}", flush=True)
            finally:
                stop_tree(proc)
                srv_log.close()
            info = read_log(log)
            info.update({"round": rnd, "arm": name})
            with open(outdir / "logs.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(info) + "\n")
            print(f"  log: hit {info['hit'][-4:]} pcie {info['pcie'][-4:]} ram {info['ramcopy']} pinned {info['pinned']} "
                  f"slots {info['slots']}", flush=True)
            for k in ("fs", "l3", "la"):
                if info[k]:
                    print(f"  {info[k][:300]}", flush=True)
    print("\nmedians over rounds (decode tok/s | prompt tok/s):")
    for tag, _ in reqs:
        cells = []
        for name, _ in arms:
            rows = [x for x in res[name] if x["req"] == tag]
            d = statistics.median([x["decode"] for x in rows if x["decode"]]) if rows else float("nan")
            pr = statistics.median([x["prompt"] for x in rows if x["prompt"]]) if rows else float("nan")
            cells.append(f"{name}: {d:5.1f} | {pr:6.1f}")
        print(f"  {tag:6s} " + "   ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
