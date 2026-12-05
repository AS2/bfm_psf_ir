---
type: verdict
hypothesis: HYP-calibration
status: inconclusive
created: 2026-12-05
---

# Вердикт: HYP-calibration

**Статус:** inconclusive

## Что подтвердилось

- Маргинальная per-PC калибровка после post-hoc scaling работает:
  coverage@90% первых 8 PC = 0.875–0.916 (`calibration_posthoc.json`;
  в docs для модели указано 0.88–1.00).
- Диагональ лучше constant-variance baseline по joint coverage:
  0.674 против 0.606.

## Что не подтвердилось

| вариант | coverage@90% | NLL |
|---|---:|---:|
| diagonal (модель) | 0.674 | 0.806 |
| diagonal + per-PC post-hoc | 0.6225 (joint) | 0.829 |
| full covariance (800 val) | 0.114 | 426.8 |
| low-rank 16 + diagonal | 0.171 | — |
| constant-variance baseline | 0.606 | — |

Joint 128-d не дотягивает до 0.85–0.95; post-hoc per-PC scaling ухудшает
joint; полная ковариация на 800 val неустойчива (800 сэмплов мало для 128-d).

## Что делаем дальше

- Flow или low-rank + сильная регуляризация для joint-ковариации.
- Больше калибровочных данных.
- Variance floor / β-NLL против переуверенности.
- Оценивать sharpness вместе с coverage, чтобы не «калибровать» широкой Sigma.
