# EXP-scaling-v5b — data scaling: 500 → 700/1000 сцен

**Гипотеза:** [HYP-data-scaling](../../hypothesis.md)
**Тип:** study
**Статус:** выполнен (исторический; в rkit не зарегистрирован)
**Дата:** 2026-12-05, ночь

## Что проверяем

Растёт ли качество тонких PC (PC1–PC7), если увеличить число сцен при той же
архитектуре v4 (128×128, width 64). Проверка гипотезы «данных не хватает».

## Установка

- v5: 1000/150/200 сцен, 128×128, width 64 — **OOM/SIGKILL** (15 ГБ RAM):
  `train_relative_pixel.py` держит `imgs` и копии пар.
- v5b: 700/150/200 сцен, 128×128, width 64, 40 эпох; best epoch 6.
- Eval: `n_test_scenes=200` в чекпоинте (в docs — пересчёт на 300);
  random/hard-пары, те же метрики per-PC, что и v4.

## Результаты

Сравнение с v4 (500 сцен) на одинаковых eval-сценах:

| PC | v4 (500) | v5b (700) | Δ |
|---|---:|---:|---:|
| PC0 | 0.856 | 0.858 | +0.002 |
| PC1 | 0.880 | 0.899 | +0.019 |
| PC2 | 0.910 | 0.908 | −0.002 |
| PC3 | 0.595 | 0.536 | −0.059 |
| PC4 | 0.640 | 0.581 | −0.059 |
| PC5 | 0.523 | 0.455 | −0.068 |
| PC6 | 0.412 | 0.397 | −0.015 |
| PC7 | 0.391 | 0.366 | −0.025 |

Среднее PC1–PC7: v4 **0.622**, v5b **0.592**; total rel −0.010 vs −0.002.

## Finding

Скачка нет: PC1 немного растёт, но PC3–PC5 деградируют, среднее падает.
Предел в диапазоне 500–700 сцен — не объём данных, а обусловленность/
информация (см. [FACT-fisher-rank](../../../../../../facts/fact-fisher-rank.md)
и [EXP-fisher-identifiability](../../../HYP-absolute-identifiable/experiments/EXP-fisher-identifiability/experiment.md)).
1000 сцен не влезают в память; вывод — масштабировать не число сцен, а
разнообразие PSF (страты), либо переходить к multi-image/phase diversity.

Уроки по памяти: один тяжёлый процесс за раз; параллельный covariance sweep
тоже был убит OOM (exit 137); loader переписать на выдачу пар батчами.

## Провенанс

- `runs/relative_pixel_v5b/metrics.json`; `runs/relative_pixel_v5/` — пусто
  (прогон убит OOM до записи метрик).
- `docs/psf-embedding-results.md` §12; `docs/psf-research-log.md` §E7.
- Скрипт: `scripts/train_relative_pixel.py`.
