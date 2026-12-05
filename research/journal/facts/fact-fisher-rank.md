# FACT-fisher-rank — image-space Fisher имеет ~3 эффективные комбинации

**Источник:** `runs/fisher_identifiability/metrics.json`;
`scripts/fisher_identifiability.py`; `docs/psf-research-log.md` §E3.
**Уверенность:** high для опорной точки, medium для переноса на другие
objective/z.

## Факт

Опорная точка: `water_60x`, z=0, confocal, pinhole 0.756 AU; случайная
ненулевая аберрация; производные PSF по 12 активным Zernike-модам (3..14),
±δ=0.05; derivative PSF → PCA-128; Fisher-матрица в code- и image-пространстве
(8 медицинских сцен).

| пространство | effective rank | condition number |
|---|---:|---:|
| code (PCA-128) | **5.07** | **84** |
| image | **2.93** | **2413** |

Собственные числа (code): 1062.6, 696.0, 549.9, 459.1, 215.1, 140.0, ...
(image): 5813.5, 3938.8, 2809.7, 161.9, 135.1, 37.1, ... — резкий обрыв
после третьего.

Per-mode sensitivity (code): все моды 3..14 дают вклад, максимум у 7/8
(coma): 23.4 и 22.0; минимум у mode 11: 8.5. В image-space максимум у 7/8:
75.2 и 62.7; минимум у 8/9: 4.5/4.8.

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

## Где использовался

- [HYP-absolute-identifiable](../tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/hypothesis.md) —
  объяснение, почему absolute-модель упирается в предел.
- [HYP-scene-nuisance](../tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/hypothesis.md) — relative
  повышает effective SNR, но не меняет Fisher-геометрию.
- [EXP-fisher-identifiability](../tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/experiments/EXP-fisher-identifiability/experiment.md).
