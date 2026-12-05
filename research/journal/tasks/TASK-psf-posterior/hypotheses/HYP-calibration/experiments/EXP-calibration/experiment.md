# EXP-calibration — калибровка posterior: diagonal vs post-hoc vs full covariance

**Гипотеза:** [HYP-calibration](../../hypothesis.md)
**Тип:** study
**Статус:** выполнен (исторический; в rkit не зарегистрирован)
**Дата:** 2026-12-05, ночь

## Что проверяем

Достаточно ли диагональной per-PC дисперсии для адекватного posterior,
и можно ли дотянуть joint-калибровку post-hoc scaling'ом или полной
ковариацией.

## Установка

- Модель v3 (relative, diagonal Gaussian): `var_diff = exp(lv1) + exp(lv2)`.
- Оценка на тестовых сценах v3 (`n_test_scenes=100` в чекпоинте;
  в docs указано 300): coverage@90%, NLL.
- Post-hoc per-PC temperature scaling на val.
- Полная ковариация (shrinkage 0.1) и low-rank 16 + diagonal на 800 val-парах.

## Результаты

| вариант | coverage@90% | NLL |
|---|---:|---:|
| diagonal (модель) | 0.674 | 0.806 |
| diagonal + per-PC post-hoc | 0.6225 (joint) | 0.829 |
| full covariance (800 val) | 0.114 | 426.8 |
| low-rank 16 + diagonal | 0.171 | — |
| constant-variance baseline | 0.606 | — |

Per-PC coverage@90% первых 8 после post-hoc scaling — 0.875–0.916
(`calibration_posthoc.json`); в docs для модели указан диапазон 0.88–1.00.

## Finding

Диагональ адекватна **маргинально** для ранних PC, но не для joint 128-d:
coverage 0.674 при NLL 0.806. Post-hoc per-PC scaling не исправляет joint
(0.6225). Полная и low-rank ковариации на 800 val неустойчивы (coverage
0.11–0.17, NLL 427) — 800 сэмплов мало для 128-d. Для joint-калибровки
нужен flow / структурированный prior / больше калибровочных данных.

## Провенанс

- `runs/relative_pixel_v3/calibration_cov.json`,
  `runs/relative_pixel_v3/calibration_posthoc.json`.
- `docs/psf-research-log.md` §E5–E6; `docs/psf-embedding-results.md` §12.
- Скрипт: `scripts/train_relative_pixel.py` (calibration-часть).
