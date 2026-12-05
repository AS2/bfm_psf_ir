---
type: verdict
hypothesis: HYP-scene-nuisance
status: supported
created: 2026-12-05
---

# Вердикт: HYP-scene-nuisance

**Статус:** supported (PC1/PC2), частично (PC3–PC7), нет (PC8+)

## Что подтвердилось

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

## Что не подтвердилось

- Total rel R² отрицательный (−0.010) из-за дальних PC (8+).
- CLIP-признаки relative не вытягивают (PC1 −0.052) — нужен low-level вход.
- v2 был нестабилен; стабилизация потребовала нормированного loss.

## Что делаем дальше

- Matched-pair training/fine-tune для PC4–PC7.
- Difference logvar + NLL на Δ — калибровка ([[HYP-calibration]]).
- Multi-image/phase diversity как следующий уровень.
- Relative на Zernike-target — ablation интерпретируемости.
