# HYP-scene-nuisance — scene nuisance — главное препятствие; relative-постановка вытаскивает тонкую PSF

**Задача:** [TASK-psf-posterior](../../task.md)
**Статус:** supported (подтверждена в заявленных границах)
**Дата:** 2026-12-04

## Идея решения

Подавать модели не одну картинку, а **пару размытий одной сцены** двумя
разными PSF; предсказывать разницу кодов `t1 − t2`, а не абсолютный код.
Сцена общая и сокращается в разности; остаётся сигнал PSF.

Формулировка: `q(Δt | y1, y2, m)`, loss = NLL + MSE(mu1−mu2, t1−t2),
плюс маленький absolute anchor (0.01) для gauge/retrieval.

## Предпосылки

- [FACT-image-psf-information-gap](../../../../facts/fact-image-psf-information-gap.md):
  fixed-scene R²=0.9995 vs random-scene 0.019 — цена неизвестной сцены.
- [FACT-nuisance-dominance](../../../../facts/fact-nuisance-dominance.md): глобально
  расстояние задают режим/масштаб/дефокус, а не аберрации.
- [FACT-psf-functional-distance](../../../../facts/fact-psf-functional-distance.md):
  метрика на откликах, а не на пикселях PSF.
- Литература: diversity делает wavefront идентифицируемым
  (arXiv:2006.01438, 2210.00632, 2211.05242).

## Ожидаемый эффект

Relative per-PC R² для PC1/PC2 заметно > absolute (≥0.5), при контроле
coarse-параметров — не ниже; дальние PC могут остаться широкими.

## Как проверяли

1. Relative на CLIP-признаках (12k пар) — проверка, хватает ли семантического
   энкодера.
2. Relative на пикселях (Siamese CNN): v1 → v2 → v3 (стабилизация loss) →
   v4 (128×128, width 64) → v5b (700 сцен).
3. Matched-pair контроль: одинаковые objective/z/pinhole/PC0/PC3,
   максимально разная тонкая часть.

## Эксперименты

- [EXP-relative-clip](experiments/EXP-relative-clip/experiment.md) — отрицательный.
- [EXP-relative-pixel](experiments/EXP-relative-pixel/experiment.md) — основной.
- [EXP-matched-pair](experiments/EXP-matched-pair/experiment.md) — контроль.

## Вердикт: подтверждена (PC1/PC2), частично (PC3–PC7), нет (PC8+)

Лучшая модель v4 (128×128, width 64), eval на 100 тестовых сценах
(`n_test_scenes=100` в чекпоинте; в docs — пересчёт на 300), random-пары:

| PC | rel R² | abs R² |
|---|---:|---:|
| PC0 | 0.856 | 0.784 |
| PC1 | **0.880** | 0.870 |
| PC2 | **0.910** | 0.889 |
| PC3 | 0.595 | 0.581 |
| PC4 | 0.640 | 0.646 |
| PC5 | 0.523 | 0.525 |
| PC6 | 0.412 | 0.391 |
| PC7 | 0.391 | 0.343 |

Matched-pair: rel PC1 0.944, PC2 0.943, PC4 0.587, PC5 0.606 — тонкий
сигнал не объясняется coarse-конфаундингом.

Оговорки: total rel R² отрицательный (−0.010) из-за дальних PC (8+);
CLIP-признаки relative не вытягивают (PC1 −0.052) — нужен low-level вход;
v2 был нестабилен, стабилизация потребовала нормированного loss.

## Что дальше

- Matched-pair training/fine-tune для PC4–PC7.
- Difference logvar + NLL на Δ — калибровка ([HYP-calibration](../HYP-calibration/hypothesis.md)).
- Multi-image/phase diversity как следующий уровень.
- Relative на Zernike-target — ablation интерпретируемости.
