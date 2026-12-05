# EXP-relative-pixel — relative-постановка на пикселях: v1 → v4

**Гипотеза:** [HYP-scene-nuisance](../../hypothesis.md)
**Тип:** study
**Статус:** выполнен (исторический; в rkit не зарегистрирован)
**Дата:** 2026-12-04 — 2026-12-05, ночь

## Что проверяем

Даёт ли relative-лосс (предсказание разницы кодов для двух размытий одной
сцены) положительные тонкие PC, и что нужно, чтобы обучение было стабильным.

## Установка

Siamese CNN на пикселях; target — PCA-128; общая сцена в паре. Версии:

| версия | сцены | вход | ключевые изменения |
|---|---|---|---|
| v1 | 500/100/100 | 96×96 | 8 пар/сцену, `NLL + MSE(Δ)` |
| v2 | 500/100/100 | 96×96 | relative-only, fine×3, hard pairs |
| v3 | 500/100/100 | 96×96 | нормированный rel-loss, mix 50/50, anchor 0.01, fine 2.0, 50 эп. |
| v4 | 500/100/100 | 128×128 | width 64 |

Масштабирование 500 → 700/1000 сцен вынесено в отдельный эксперимент
[EXP-scaling-v5b](../../../HYP-data-scaling/experiments/EXP-scaling-v5b/experiment.md).

Нормированный loss: `err / (||Δt||² + 1e-2)`; anchor 0.01 для gauge/retrieval.

## Результаты

### v1 — первый relative

| | abs | rel |
|---|---:|---:|
| total R² | −0.043 | −0.020 |
| PC0 | 0.676 | **0.764** |
| PC1 | 0.113 | **0.186** |
| PC2 | 0.104 | **0.145** |
| PC3 | 0.450 | **0.468** |
| PC7 | 0.250 | **0.292** |

Впервые тонкие PC положительны, но слабо.

### v2 — relative-only + fine weights + hard pairs

Обучение нестабильно (best epoch 1, большой val_rel). Hard-пары:

| PC | hard rel R² | random rel R² |
|---|---:|---:|
| PC0 | 0.459 | 0.617 |
| PC1 | **0.606** | **0.543** |
| PC2 | 0.347 | 0.272 |
| PC3 | 0.449 | 0.347 |
| PC4 | 0.251 | 0.199 |
| PC6 | 0.028 | −0.002 |
| PC7 | 0.353 | 0.044 |

Сигнал есть на random-парах → не selection effect; total −0.039.

### v3 — стабилизированный loss

best epoch 5, val_rel ≈ 0.95 (в v2 было ~535). Eval на 100 тестовых
сценах (`n_test_scenes=100` в чекпоинте; в docs — пересчёт на 300):

| PC | rel R² (random) | abs R² (random) |
|---|---:|---:|
| PC0 | 0.766 | 0.410 |
| PC1 | **0.867** | 0.791 |
| PC2 | **0.876** | 0.745 |
| PC3 | 0.417 | 0.378 |
| PC4 | 0.410 | 0.392 |
| PC5 | 0.330 | 0.300 |
| PC6 | 0.459 | 0.438 |
| PC7 | 0.245 | 0.230 |

total rel −0.0008; abs −0.036.

### v4 — 128×128, width 64 (лучший)

best epoch 12:

| PC | rel R² random | rel R² hard | abs R² random |
|---|---:|---:|---:|
| PC0 | 0.856 | 0.874 | 0.784 |
| PC1 | **0.880** | 0.885 | 0.870 |
| PC2 | **0.910** | 0.923 | 0.889 |
| PC3 | 0.595 | 0.713 | 0.581 |
| PC4 | 0.640 | 0.751 | 0.646 |
| PC5 | 0.523 | 0.695 | 0.525 |
| PC6 | 0.412 | 0.474 | 0.391 |
| PC7 | 0.391 | 0.622 | 0.343 |

total rel −0.010; abs −0.035.

### v5 / v5b — data scaling

Вынесено в [EXP-scaling-v5b](../../../HYP-data-scaling/experiments/EXP-scaling-v5b/experiment.md):
700 сцен дают сопоставимый результат, 1000 — OOM. Скачка нет.

## Finding

Relative-постановка действительно вытаскивает тонкую PSF: PC1/PC2 растут с
0.15–0.19 (v1) до 0.88–0.91 (v4), при контроле coarse-параметров — до
0.94 (matched-pair). Стабилизация потребовала нормированного loss, mix
hard/easy и маленького absolute anchor; относительный-only режим без anchor
нестабилен. PC3–PC7 частично извлекаются (0.4–0.6), дальние PC (8+) — нет;
total R² остаётся отрицательным. Data scaling 500→700 не помогает
(см. [EXP-scaling-v5b](../../../HYP-data-scaling/experiments/EXP-scaling-v5b/experiment.md)).
OOM-уроки: 15 ГБ RAM, один тяжёлый процесс за раз, loader переписать на
выдачу пар батчами.

## Провенанс

- `runs/relative_pixel_deabe/metrics.json` (v1),
  `runs/relative_pixel_v2/metrics.json`,
  `runs/relative_pixel_v3/metrics.json`,
  `runs/relative_pixel_v4/metrics.json`.
- v5/v5b — см. `runs/relative_pixel_v5b/metrics.json` и
  [EXP-scaling-v5b](../../../HYP-data-scaling/experiments/EXP-scaling-v5b/experiment.md).
- `docs/psf-embedding-results.md` §9–12; `docs/psf-research-log.md` §E1–E4, E7.
- Скрипт: `scripts/train_relative_pixel.py`.
