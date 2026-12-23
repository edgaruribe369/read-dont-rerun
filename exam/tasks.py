"""Short tasks a program can grade. make(seed, n) gives n tasks of each of 5 kinds; grade(task, text) gives 0 or 1."""
import random, re

NAMES = ["Ana", "Ben", "Chloe", "Dan", "Eva", "Finn", "Grace", "Hugo", "Ivy", "Jack", "Kira", "Leo", "Mia", "Noah", "Olga", "Paul"]
THINGS = ["apples", "pencils", "marbles", "stickers", "cookies", "stamps", "shells", "buttons", "cards", "coins"]
TOPICS = ["rain", "a lighthouse", "bread", "the moon", "a train", "winter", "a library", "honey", "a bicycle", "the ocean", "a garden", "music", "a bridge", "tea", "a mountain", "an old clock", "a market", "a river", "snow", "a violin", "a cat", "a kite", "the desert", "a map", "fireworks"]
CATS = ["animals", "foods", "cities", "first names", "objects in a house"]

def num(s):
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", s)
    return float(m[-1].replace(",", "")) if m else None

def make(seed, n):
    r = random.Random(seed); out = []
    for _ in range(n):
        a, b, c = r.randint(5, 40), r.randint(3, 15), r.randint(2, 9)
        out.append(dict(kind="sum", ans=a + b * c, q=f"Compute {a} + {b} * {c}. Show the work in one short line, then write 'Answer:' and the number."))
    for _ in range(n):
        x, th = r.choice(NAMES), r.choice(THINGS); a, k, m, g = r.randint(5, 20), r.randint(2, 4), r.randint(2, 6), r.randint(2, 5)
        t = r.choice([(f"{x} has {a} {th}, buys {k} bags with {m} {th} each and gives away {g}. How many {th} are left?", a + k * m - g),
                      (f"{x} packs {k * m} {th} into bags of {m}. Each bag is sold for {g} dollars. How many dollars does {x} get?", k * g),
                      (f"{x} has {a} {th}. A friend has {k} times as many. How many {th} do they have together?", a * (k + 1))])
        out.append(dict(kind="word", ans=t[1], q=t[0] + " Reply with one short sentence of work, then write 'Answer:' and the number."))
    for _ in range(n):
        w = r.randint(6, 8); out.append(dict(kind="count", ans=w, q=f"Write one short sentence about {r.choice(TOPICS)}. Use at most {w} words. Reply with the sentence only."))
    for _ in range(n):
        w = r.randint(3, 5); L = r.choice("ABCDFGHLMPRST"); out.append(dict(kind="list", ans=(w, L), q=f"Name {w} different {r.choice(CATS)} that start with the letter {L}. Reply with one line, separated by commas, nothing else."))
    for _ in range(n):
        xs = r.sample(range(2, 100), r.randint(5, 7)); out.append(dict(kind="sort", ans=sorted(xs), q="Sort these numbers from smallest to largest: " + ", ".join(map(str, xs)) + ". Reply with the sorted numbers only, separated by commas."))
    return out

def gsm(path, n):
    """the first n questions of the public GSM8K test set (openai/grade-school-math, MIT license)"""
    import json; out = []
    for line in list(open(path))[:n]:
        d = json.loads(line); out.append(dict(kind="gsm", ans=float(d["answer"].split("####")[1].strip().replace(",", "")), q=d["question"] + "\nThink step by step, then write 'Answer:' and the number."))
    return out

def grade(t, s):
    s = s.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip(); k = t["kind"]
    if k in ("sum", "word", "gsm"):
        i = s.lower().rfind("answer"); v = num(s[i:] if i >= 0 else s); return int(v is not None and abs(v - t["ans"]) < 1e-9)
    if k == "count": return int("\n" not in s and 1 <= len(re.findall(r"[A-Za-z0-9'’\-]+", s)) <= t["ans"])
    if k == "list":
        x = [y.strip(" .") for y in s.split(",")]; w, L = t["ans"]
        return int("\n" not in s and len(x) == w and len({y.lower() for y in x}) == w and all(y[:1].upper() == L for y in x))
    if k == "sort": return int([int(y) for y in re.findall(r"\d+", s)] == t["ans"])

if __name__ == "__main__":
    T = dict(kind="sum", ans=12); assert grade(T, "3*4 = 12\nAnswer: 12") and not grade(T, "Answer: 13") and grade(T, "answer: 12.")
    assert grade(dict(kind="count", ans=5), "Rain falls on the roof.") and not grade(dict(kind="count", ans=5), "Rain falls on the old roof.")
    assert grade(dict(kind="list", ans=(3, "B")), "Bear, Bat, Bison") and not grade(dict(kind="list", ans=(3, "B")), "Bear, Bear, Bison") and not grade(dict(kind="list", ans=(3, "B")), "Bear, Cat, Bison")
    assert grade(dict(kind="sort", ans=[1, 5, 9]), "1, 5, 9") and not grade(dict(kind="sort", ans=[1, 5, 9]), "1, 9, 5")
    print("graders fine"); [print(x["kind"], "|", x["q"], "|", x["ans"]) for x in make(1, 1)]
