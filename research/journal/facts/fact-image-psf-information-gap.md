---
id: FACT-image-psf-information-gap
type: fact
title: "В одной размытой картинке PSF есть, но отделить её от сцены линейно нельзя"
source_type: internal_run
confidence: high
status: active
created: 2026-12-04
evidence: [".scratch/psf_diversity/inverse_probe.json", ".scratch/psf_diversity/clip_probe.json", "docs/psf-diversity.md"]
---

# FACT-image-psf-information-gap

## Факт - короткая формулировка

Metadata объясняет 54% дисперсии PSF, картинка при неизвестной сцене — 2%, при фиксированной — 99.95%.

## Факт - полная формулировка

Ridge-probe на 3000 парах (случайная чистая картинка + случайная PSF,
как в обучении), target — 256-мерный функциональный эмбеддинг PSF
(`.scratch/psf_diversity/inverse_probe.json`):

| предиктор | test R² |
|---|---:|
| metadata (objective/NA/z/mode/pinhole/...) | **0.5358** |
| картинка, неизвестная сцена | **0.0188** |
| картинка, фиксированная сцена | **0.9995** |
| metadata + картинка на остатке | 0.5384 |
| картинка на остатке после metadata | **0.0057** |

CLIP ViT-B/32, 1000 пар, тот же target
(`.scratch/psf_diversity/clip_probe.json`):

| предиктор | test R² |
|---|---:|
| hand-crafted image features (unknown scene) | 0.019 |
| CLIP(blurred) | **0.1866** |
| CLIP(clean) — sanity check | −0.0231 |
| metadata | 0.4428 |
| CLIP на остатке metadata | 0.1504 |
| metadata + CLIP→residual (two-stage) | 0.5266 |

Интерпретация: информация о PSF в картинке есть (фиксированная сцена —
0.9995), но при неизвестной сцене линейный readout не отделяет PSF от
содержимого (0.019). Metadata объясняет 54%; картинка добавляет 0.6%
остатка. Поэтому модели рационально учат metadata-огибающую и игнорируют
image-ветку — ровно это видно в VAE (KL-collapse).

Редкость усиливает эффект: сильные аберрации ~2% данных, их вклад в
глобальный MSE мал; основной вклад дают дефокус/масштаб.

## Условия применимости

- Линейный probe — нижняя граница; CNN может выучить scene-invariant
  признаки лучше. Но разрыв fixed/random показывает, где лежит сложность.
- Выводы для одного изображения; при multi-image/phase diversity сцена
  перестаёт быть nuisance.

## Как проверить

```bash
.venv/bin/python scripts/psf_inverse_probe.py --n-pairs 3000
.venv/bin/python scripts/psf_clip_probe.py --n-pairs 1000
```
