#!/usr/bin/env python3
# сравнение.py — контроль (run_ng400.log) против опыта (run_sleep.log)
import re, os, datetime

HOME = os.path.expanduser("~")
DIR = os.path.join(HOME, "physics-series")
KONTR = os.path.join(DIR, "run_ng400.log")
OPYT  = os.path.join(DIR, "run_sleep.log")

def vytaska(path):
    """Вытаскивает gain/цель2 из блока 'один прогон -> два выхода'."""
    if not os.path.exists(path):
        return None
    text = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"(?:->|->|—)\s*два выхода[^=]*==\s*\n\s*gain:\s*([\d.]+)\s*±\s*([\d.]+)\s*цель2:\s*([\d.]+)\s*±\s*([\d.]+)", text)
    if not m:
        return None
    g, ge, t, te = map(float, m.groups())
    return {"gain": g, "gain_err": ge, "цель2": t, "цель2_err": te}

k, o = vytaska(KONTR), vytaska(OPYT)
print("=" * 52)
print("СРАВНЕНИЕ: контроль (без сна) vs опыт (10% сна)")
print("=" * 52)

if k is None:
    print(f"Контроль не найден или блок не распознан: {KONTR}")
if o is None:
    print(f"Опыт не найден или прогон ещё не дописан: {OPYT}")
    print("Ждём финал (ожидание ~12:00), потом перезапустить.")
else:
    print(f"\n{'метрика':<8}{'контроль':>14}{'опыт':>14}{'деградация':>13}{'порог 3%':>10}")
    print("-" * 52)
    verdikty = {}
    for met in ("gain", "цель2"):
        degr = (k[met] - o[met]) / k[met] * 100
        flag = "в норме" if degr <= 3 else "ПРЕВЫШЕН"
        verdikty[met] = flag
        print(f"{met:<8}{k[met]:>8.3f}±{k[met+'_err']:.3f}{o[met]:>8.3f}±{o[met+'_err']:.3f}{degr:>11.1f}%{flag:>11}")
    print("-" * 52)
    if all(v == "в норме" for v in verdikty.values()):
        print("ВЕРДИКТ: гипотеза №1 ПОДТВЕРЖДАЕТСЯ —")
        print("сон 10% кубов деградирует вычислитель умеренно (≤3%),")
        print("резервуар избыточен. Прецедент DropIn согласуется.")
    else:
        print("ВЕРДИКТ: эффект ПРЕВЫШАЕТ порог — деградация выше 3%,")
        print("потеря сонных кубов ощутима: избыточность слабее ожиданий.")
        # запись в журнал в любом случае
    with open(os.path.join(DIR, "hypotheses.md"), "a", encoding="utf-8") as f:
        now = datetime.datetime.now().strftime("%H:%M")
        f.write(f"\nВЕРДИКТ №1 (01.01 {now}): ")
        f.write("; ".join(f"{m}: дегр {(k[m]-o[m])/k[m]*100:.1f}% ({v})" for m, v in verdikty.items()))
        f.write("\n")
    print("\nвердикт дописан в hypotheses.md")
