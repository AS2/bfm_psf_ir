---
id: FACT-fisher-rank
type: fact
title: "Image-space Fisher имеет ~3 эффективные комбинации"
source_type: run
confidence: high
status: active
created: 2026-12-05
evidence: ["runs/fisher_identifiability/metrics.json", "scripts/fisher_identifiability.py", "docs/psf-research-log.md"]
---

# FACT-fisher-rank

## Факт - короткая формулировка

В image-space Fisher для Zernike-мод effective rank ≈2.9 при condition ≈2400, то есть тонкие моды плохо обусловлены.

## Факт - полная формулировка

Опорная точка: `water_60x`, z=0, confocal, pinhole 0.756 AU; случайная
ненулевая аберрация; производные PSF по 12 активным Zernike-модам (3..14),
±δ=0.05; derivative PSF → PCA-128; Fisher-матрица в code- и image-пространстве
(8 медицинских сцен; `runs/fisher_identifiability/metrics.json`).

| пространство | effective rank | condition number |
|---|---:|---:|
| code (PCA-128) | **5.07** | **84** |
| image | **2.93** | **2413** |

Собственные числа (code): 1062.6, 696.0, 549.9, 459.1, 215.1, 140.0, ...
(image): 5813.5, 3938.8, 2809.7, 161.9, 135.1, 37.1, ... — обрыв после
третьего.

Per-mode sensitivity (code): все моды 3..14 дают вклад, максимум у mode 7/8
(coma) 23.4/22.0, минимум у mode 11: 8.5. В image-space максимум у 7/8:
75.2/62.7; минимум у 8/9: 4.5/4.8.

Per-PC sensitivity (code, top-16): PC1/PC2 высокие (3.44/4.04), PC5 низкая
(0.50).

## Условия применимости

- Одна опорная точка (`water_60x`, z=0, confocal); для других objective/z
  ранг и condition могут отличаться — нужен sweep.
- Fisher считается по производной PSF, а не по полной модели изображения
  (без шума и сцены); это верхняя оценка идентифицируемости.

## Как проверить

```bash
.venv/bin/python scripts/fisher_identifiability.py \
  --out runs/fisher_identifiability
```
