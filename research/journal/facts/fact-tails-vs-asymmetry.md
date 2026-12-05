---
id: FACT-tails-vs-asymmetry
type: fact
title: "Хвосты и асимметрии PSF — две разные популяции"
source_type: script
confidence: high
status: active
created: 2026-12-04
evidence: ["docs/psf-diversity.md", ".scratch/psf_diversity/rarity.json"]
---

# FACT-tails-vs-asymmetry

## Факт - короткая формулировка

Большие хвосты PSF даёт widefield с высоким z, а сильные асимметрии — confocal astigmatism; это разные популяции.

## Факт - полная формулировка

В 10k grid-датасете есть и большие хвосты, и сильные асимметрии, но это
разные популяции.

| метрика | значение |
|---|---:|
| `r99 > 60 px` | 1718 / 10 000 (17.2%) |
| >20% энергии вне `r=20 px` | 1379 (13.8%) |
| `anisotropy < 0.8` | 187 (1.9%), все confocal |
| средний `r99`: widefield / confocal | **53.5 / 7.4 px** |
| средний `tail20`: widefield / confocal | **0.124 / 0.002** |

**Хвосты** — это widefield + высокий `z` (дефокус), а не «хвостатое»
семейство: разбивка `tail20>0.2` по family почти плоская (150–185 PSF на
каждое семейство), средний `r99` по family 29–32 px. Pinhole режет хвосты,
глубина размазывает.

**Асимметрия** привязана к семейству: 187 PSF с `anisotropy<0.8` —
115 astigmatism, 44 mixed_low, 28 mixed_all; все confocal. Самые
анизотропные (0.60–0.62) — astigmatism severity 1.25. Доля «своих» среди
5 ближайших соседей: 57% в среднем по 10k (случайный baseline 12.5%),
80% у astigmatism severity 1.25, 91% при `anisotropy<0.8` (84% имеют все
5 соседей того же семейства). Coma даёт сдвиг центроида 0.10 → 0.53 px
при росте severity 0.25 → 1.25 (радиус Эйри ~3.4 px).

Распределение тяжёлое: медиана расстояния до средней PSF 0.158,
p90 0.354, p99 0.481; top 10% самых необычных PSF дают 40.9% дисперсии
(`.scratch/psf_diversity/rarity.json`). Но эти 10% — в основном widefield
high-z дефокус. Сильные визуально интересные формы редки:
`anisotropy<0.8` — 1.9%, `ring_score>2%` — 1.4%.

## Условия применимости

- Метрики `r99`, `tail20`, `anisotropy`, `ring_score` — из
  `scripts/psf_shape_stats.py`/`psf_diversity.py`.
- Выводы — для синтетического grid-дизайна.

## Как проверить

```bash
.venv/bin/python scripts/psf_diversity.py tails \
  --psf-dir data/processed/psf_micro_grid_10k
```
