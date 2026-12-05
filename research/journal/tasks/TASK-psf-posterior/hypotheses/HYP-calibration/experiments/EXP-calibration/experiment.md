---
id: EXP-calibration
type: experiment
title: "Калибровка posterior: diagonal vs post-hoc vs full covariance"
hypothesis: HYP-calibration
kind: study
status: done
created: 2026-12-05
git: null
config: null
also_tests: []
---

# EXP-calibration

**Гипотеза:** [[HYP-calibration]]

## Что проверяем

Достаточно ли диагональной per-PC дисперсии для адекватного posterior,
и можно ли дотянуть joint-калибровку post-hoc scaling'ом или полной
ковариацией.

## Установка

- Модель v3 (relative, diagonal Gaussian): `var_diff = exp(lv1) + exp(lv2)`.
- Оценка на тестовых сценах v3 (`n_test_scenes=100` в чекпоинте;
  в docs указано 300).
- Post-hoc per-PC temperature scaling на val.
- Полная ковариация (shrinkage 0.1) и low-rank 16 + diagonal на 800 val-парах.

## Методология

- Coverage@90% и NLL для joint 128-d и для первых 8 PC.
- Post-hoc scaling: отдельный коэффициент на PC, подобранный на val.
- Full/low-rank ковариация остатков разницы `t1 − t2 − (mu1 − mu2)`.

## Методология в наблюдениях и анализе

- Сравнение joint vs per-PC — где именно ломается калибровка.
- Проверка устойчивости ковариации при 800 val-сэмплах (128-d).
- Контроль baseline: constant-variance NLL.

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

Диагональ адекватна маргинально для ранних PC, но не для joint 128-d:
coverage 0.674 при NLL 0.806. Post-hoc per-PC scaling не исправляет joint
(0.6225). Полная и low-rank ковариации на 800 val неустойчивы
(0.11–0.17, NLL 427) — 800 сэмплов мало для 128-d. Для joint-калибровки
нужен flow / структурированный prior / больше данных.

## Ссылки

- `runs/relative_pixel_v3/calibration_cov.json`
- `runs/relative_pixel_v3/calibration_posthoc.json`
- `docs/psf-research-log.md` §E5–E6; `docs/psf-embedding-results.md` §12
