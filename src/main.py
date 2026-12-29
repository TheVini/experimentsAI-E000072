"""E000072: length of the initial plan in a simulated tool loop: accuracy and input tokens of a local 7B model."""
import argparse, json, time
from pathlib import Path

import yaml

from . import runlog
from .rules import correct, final_answer, run_tool, system, tasks

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml"))


def run(stage):
    from .llm import load, chat_msgs
    info = runlog.start_info(); t0 = time.time()
    T = tasks(CFG["probe_seed"], CFG["n_per_type"] if stage == "final" else 2)
    llm = load(max_len=CFG["max_len"]); tk = llm.get_tokenizer()
    loops = [{"id": t["id"], "type": t["type"], "arm": a, "task": t, "msgs": [{"role": "system", "content": system(a)}, {"role": "user", "content": t["question"]}],
              "in_tokens": 0, "out_tokens": 0, "steps": 0, "calls": [], "ans": None, "done": False} for a in CFG["arms"] for t in T]
    for step in range(CFG["max_steps"]):
        act = [l for l in loops if not l["done"]]
        if not act: break
        for l in act: l["in_tokens"] += sum(len(tk.encode(m["content"])) for m in l["msgs"])
        outs = chat_msgs(llm, [l["msgs"] for l in act], CFG["max_new_tokens"])
        for l, o in zip(act, outs):
            l["steps"] += 1; l["out_tokens"] += len(tk.encode(o)); l["msgs"].append({"role": "assistant", "content": o})
            res, call = run_tool(l["task"], o)
            if res is not None: l["calls"].append(call); l["msgs"].append({"role": "user", "content": res})
            else: l["ans"] = final_answer(o); l["done"] = True
        print("step", step + 1, len(act), round(time.time() - t0), "s", flush=True)
    for l in loops: l["ok"] = bool(correct(l["task"], l["ans"]))
    out = ROOT / "results" / ("smoke.json" if stage == "smoke" else "raw.json"); out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps([{k: v for k, v in l.items() if k not in ("msgs", "task")} | {"expected": l["task"]["expected"], "n_needed": l["task"]["n_needed"], "last": l["msgs"][-1]["content"][:200]} for l in loops]), encoding="utf-8")
    runlog.write({**info, "stage": stage, "prompts": len(loops), "duration_s": round(time.time() - t0, 1), "model": "Qwen/Qwen2.5-7B-Instruct-AWQ"})
    for a in CFG["arms"]:
        s = [l for l in loops if l["arm"] == a]
        print(a, "accuracy", round(100 * sum(l["ok"] for l in s) / len(s), 1), "input tokens", round(sum(l["in_tokens"] for l in s) / len(s)), "steps", round(sum(l["steps"] for l in s) / len(s), 1))
    print("done", stage, round(time.time() - t0), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["smoke", "final"], required=True)
    run(ap.parse_args().stage)
