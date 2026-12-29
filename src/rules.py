"""Simulated catalogue tool loop. Tools: price(item), stock(item). Four task types with checkable answers; arms differ in the length cap of the plan written before the first tool call."""
import random
import re

ITEMS = ["apple", "bread", "candle", "drill", "eraser", "flask", "glue", "hammer", "ink", "jar", "kettle", "lamp"]
TYPES = ["total", "cheapest", "instock", "diff"]
ARMS = {"noplan": 0, "plan2": 2, "plan5": 5, "plan15": 15}
MAX_STEPS = 10


def make_task(seed, t, j):
    rng = random.Random(f"{seed}-{t}-{j}")
    for _ in range(200):
        price = {i: rng.randrange(2, 60) for i in ITEMS}; stock = {i: rng.choice([0, 0, 3, 5, 8, 12, 20]) for i in ITEMS}
        if t == "total":
            its = rng.sample(ITEMS, 3); qs = [rng.randrange(2, 6) for _ in its]
            q = "What is the total cost of " + ", ".join(f"{n} {i}" for n, i in zip(qs, its[:-1])) + f" and {qs[-1]} {its[-1]}? Answer with the number only."
            ans = str(sum(n * price[i] for n, i in zip(qs, its))); need = its
        elif t == "cheapest":
            its = rng.sample(ITEMS, 4)
            if len({price[i] for i in its}) < 4: continue
            q = "Which of these items is the cheapest: " + ", ".join(its) + "? Answer with the item name only."; ans = min(its, key=lambda i: price[i]); need = its
        elif t == "instock":
            its = rng.sample(ITEMS, 4); q = "How many of these items have stock greater than zero: " + ", ".join(its) + "? Answer with the number only."
            ans = str(sum(stock[i] > 0 for i in its)); need = its
        elif t == "diff":
            a, b = rng.sample(ITEMS, 2)
            if price[a] <= price[b]: a, b = b, a
            if price[a] == price[b]: continue
            n = rng.randrange(2, 6); q = f"How much more does {a} cost than {b}, multiplied by {n}? Answer with the number only."; ans = str((price[a] - price[b]) * n); need = [a, b]
        else: raise ValueError(t)
        return {"type": t, "j": j, "price": price, "stock": stock, "question": q, "expected": ans, "n_needed": len(need)}
    raise RuntimeError("no task")


def system(arm):
    k = ARMS[arm]
    s = ("You answer questions about a shop catalogue using two tools: price(item) returns the price of an item and stock(item) returns how many units are in stock. "
         "To use a tool write one line exactly like `TOOL: price(apple)`; use one tool call per message and wait for the result, which comes back as `RESULT: ...`. "
         "When you have everything you need, write `ANSWER: ` followed by the answer.")
    if k == 0: s += " Do not write a plan; go straight to the first tool call."
    else: s += f" Before the first tool call write a plan of at most {k} numbered lines."
    return s


def run_tool(task, text):
    m = re.search(r"TOOL:\s*(price|stock)\(\s*([A-Za-z]+)\s*\)", text)
    a = re.search(r"ANSWER:\s*(.+)", text)
    if m and (not a or m.start() < a.start()):
        item = m.group(2).lower(); tab = task["price"] if m.group(1) == "price" else task["stock"]
        return ("RESULT: " + str(tab[item])) if item in tab else "RESULT: unknown item", m.group(1) + "(" + item + ")"
    return None, None


def final_answer(text):
    m = re.search(r"ANSWER:\s*(.+)", text)
    return m.group(1).strip() if m else None


def correct(task, ans):
    if ans is None: return False
    if task["type"] == "cheapest": return ans.strip(" .`'\"").lower() == task["expected"]
    nums = re.findall(r"-?\d+", ans.replace(",", "")); return bool(nums) and nums[0] == task["expected"]


def tasks(seed, n):
    out = []
    for t in TYPES:
        for j in range(n):
            p = make_task(seed, t, j); p["id"] = len(out); out.append(p)
    return out
