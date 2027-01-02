import os, sys
sys.path.insert(0, os.path.expanduser('~/physics-series'))
from semantic_score import score

PAPKA = os.path.expanduser('~/physics-series')
idea = open(os.path.join(PAPKA, 'ideas.md'), encoding='utf-8').read().strip()
if not idea:
    idea = 'резервуарные вычисления солитоны квантовые симуляции'

lines = open(os.path.join(PAPKA, 'web_findings.md'), encoding='utf-8').read().splitlines()
blocks, cur = [], None
for line in lines:
    if line.startswith('- ['):
        if cur: blocks.append(cur)
        cur = [line]
    elif cur is not None:
        cur.append(line)
if cur: blocks.append(cur)

seen, ranked = set(), []
for b in blocks:
    url = next((l.strip() for l in b[1:] if l.strip().startswith('http')), '')
    if not url or url in seen:
        continue
    seen.add(url)
    title = b[0][2:].strip()
    body = ' '.join(b[2:])
    ranked.append((score(idea, title + ' ' + body), title, url))

ranked.sort(reverse=True)
out_path = os.path.join(PAPKA, 'ranked.md')
with open(out_path, 'w', encoding='utf-8') as f:
    for s, t, u in ranked:
        f.write(f'{s}/10 — {t}\n  {u}\n')
print(f'уникальных находок: {len(ranked)}')
print(open(out_path, encoding='utf-8').read())
