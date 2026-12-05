# HYP-calibration — диагональная per-PC калибровка достаточна для posterior

**Задача:** [TASK-psf-posterior](../task-psf-posterior.md)
**Статус:** inconclusive (неубедительно)
**Дата:** 2026-12-05

## Идея решения

Для probabilistic-цели не обязательно моделировать полную 128×128
ковариацию: можно выдавать диагональную `Sigma` по PC и, при необходимости,
докалибровать её per-PC temperature scaling на validation. Если joint coverage
при этом близок к 0.9 — модель адекватна.

## Предпосылки

- [HYP-scene-nuisance](hyp-scene-nuisance.md): per-PC R² тонких компонент
  различается на порядок — дисперсия тоже должна быть per-PC.
- Протокол (§3, §5) требует coverage@90%, NLL и sharpness.

## Ожидаемый эффект

- per-PC coverage@90% первых 8 PC в диапазоне 0.8–0.95;
- joint coverage@90% (128-d) в 0.85–0.95 без post-hoc;
- full covariance не нужна.

## Как проверяли

v3, diagonal Gaussian: `var_diff = exp(lv1) + exp(lv2)` на 300 тестовых
сценах; coverage/NLL. Post-hoc per-PC temperature на val. Попытка полной
и low-rank ковариации на 800 val-парах (shrinkage 0.1, low-rank 16).

## Эксперименты

- [EXP-calibration](../experiments/exp-calibration.md)

## Вердикт: неубедительно

| вариант | coverage@90% | NLL |
|---|---:|---:|
| diagonal (модель) | 0.674 | 0.806 |
| diagonal + per-PC post-hoc | 0.6225 (joint) | 0.829 |
| full covariance (800 val) | 0.114 | 426.8 |
| low-rank 16 + diagonal | 0.171 | — |
| constant-variance baseline | 0.606 | — |

Per-PC coverage@90% первых 8 — 0.88–0.92 (маргинально адекватно), но joint
128-d — 0.674; post-hoc per-PC scaling улучшает маргинальные, но ухудшает
joint (0.6225). Полная ковариация на 800 val неустойчива.

Вывод: диагональ достаточна для маргинальных per-PC, но **не** для joint;
утверждение «достаточна» не подтверждено.

## Что дальше

- Flow или low-rank + сильная регуляризация для joint-ковариации.
- Больше калибровочных данных (800 val мало для 128-d).
- Variance floor / β-NLL против переуверенности (coverage 0.43 у CLIP-модели).
- Оценивать sharpness вместе с coverage, чтобы не «калибровать» широкой Sigma.
