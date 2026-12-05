---
id: HYP-calibration
type: hypothesis
title: "Диагональная per-PC калибровка достаточна для posterior"
task: TASK-psf-posterior
status: inconclusive
created: 2026-12-05
---

# HYP-calibration

**Задача:** [[TASK-psf-posterior]]

## Идея решения

Для probabilistic-цели не обязательно моделировать полную 128×128
ковариацию: можно выдавать диагональную `Sigma` по PC и, при необходимости,
докалибровать её per-PC temperature scaling на validation. Если joint coverage
при этом близок к 0.9 — модель адекватна.

## Предпосылки

- per-PC R² тонких компонент различается на порядок — дисперсия тоже
  должна быть per-PC (`docs/psf-embedding-results.md` §3).
- Протокол требует coverage@90%, NLL и sharpness
  (`docs/psf-embedding-protocol.md` §5, тест #7).
- CLIP-модель переуверена: coverage@90% 0.43 при NLL 0.646
  (`docs/psf-embedding-results.md` §2).

## Ожидаемый эффект

- per-PC coverage@90% первых 8 PC в диапазоне 0.8–0.95;
- joint coverage@90% (128-d) в 0.85–0.95 без post-hoc;
- full covariance не нужна.

## Как проверяем

v3, diagonal Gaussian: `var_diff = exp(lv1) + exp(lv2)` на тестовых сценах
v3 (`n_test_scenes=100` в чекпоинте; в docs указано 300); coverage/NLL.
Post-hoc per-PC temperature на val. Попытка полной и low-rank ковариации
на 800 val-парах (shrinkage 0.1, low-rank 16).
