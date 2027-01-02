import sys, re

IDEA_KEYS = {
    "резервуар": 3, "reservoir": 3, "солитон": 3, "soliton": 3,
    "осциллятор": 2, "oscillator": 2, "эхо": 1, "echo": 1,
    "сеть": 1, "network": 1, "динамика": 2, "dynamics": 2,
    "квант": 2, "quantum": 2, "симуляц": 2, "simulation": 2,
    "плазм": 2, "plasma": 2, "нелиней": 2, "nonlinear": 2,
    "стохаст": 1, "forecast": 1, "обучен": 1, "learning": 1,
}

def tokens(t):
    return re.findall(r"[a-zа-яё]+", t.lower())

def score(idea, abstract):
    it, at = tokens(idea), tokens(abstract)
    if not at: return 0.0
    hits = sum(w for k, w in IDEA_KEYS.items()
               if any(k in tok for tok in at))
    stem = lambda ts: {t[:5] for t in ts}
    common = len(stem(it) & stem(at)) * 0.5
    return min(10, round(hits + common, 1))

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("0.0"); sys.exit(0)
    print(score(sys.argv[1], sys.argv[2]))
