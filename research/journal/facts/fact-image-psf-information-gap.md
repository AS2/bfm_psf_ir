# FACT-image-psf-information-gap — в одной размытой картинке PSF есть, но отделить её от сцены линейно нельзя

**Источник:** `docs/psf-diversity.md` §5.7, §5.9; `scripts/psf_inverse_probe.py`,
`scripts/psf_clip_probe.py`; `.scratch/psf_diversity/{inverse_probe,clip_probe}.json`.
**Уверенность:** high для направления, medium для абсолютных значений
(линейный readout — нижняя граница).

## Факт

Ridge-probe на 3000 парах (случайная чистая картинка + случайная PSF,
как в обучении), target — 256-мерный функциональный эмбеддинг PSF:

| предиктор | test R² |
|---|---:|
| metadata (objective/NA/z/mode/pinhole/...) | **0.536** |
| картинка, неизвестная сцена | **0.019** |
| картинка, фиксированная сцена | **0.9995** |
| metadata + картинка на остатке | 0.538 |
| картинка на остатке после metadata | **0.006** |

CLIP ViT-B/32, 1000 пар, тот же target:

| предиктор | test R² |
|---|---:|
| hand-crafted image features (unknown scene) | 0.019 |
| CLIP(blurred) | **0.187** |
| CLIP(clean) — sanity check | −0.023 |
| metadata | 0.443 |
| CLIP на остатке metadata | 0.150 |
| metadata + CLIP→residual (two-stage) | 0.527 |

Интерпретация: информация о PSF в картинке **есть** (фиксированная сцена —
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

## Где использовался

- [HYP-absolute-identifiable](../tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/hypothesis.md) —
  предпосылка, что абсолютная регрессия обречена на коллапс.
- [HYP-scene-nuisance](../tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/hypothesis.md) — почему
  relative-постановка должна помочь.
- [EXP-continuous-pca128](../tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/experiments/EXP-continuous-pca128/experiment.md) —
  объяснение отрицательного результата.
