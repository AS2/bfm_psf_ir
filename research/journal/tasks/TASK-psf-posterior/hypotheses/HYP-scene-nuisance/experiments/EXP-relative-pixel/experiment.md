---
id: EXP-relative-pixel
type: experiment
title: "Relative-постановка на пикселях: v1 → v4"
hypothesis: HYP-scene-nuisance
kind: study
status: done
created: 2026-12-04
git: null
config: null
also_tests: []
---

# EXP-relative-pixel

**Гипотеза:** [[HYP-scene-nuisance]]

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
`EXP-scaling-v5b`.

## Методология

- Siamese CNN с общей головой; вход — два размытия одной сцены.
- Нормированный relative loss: `err / (||Δt||² + 1e-2)`, чтобы экстремальные
  пары не доминировали.
- Mix hard/easy 50/50 (hard — по разнице тонких PC).
- Маленький absolute anchor (0.01) для gauge/retrieval.
- fine weight 2.0, 50 эпох (v4 — 40), early stop.

## Методология в наблюдениях и анализе

- Per-PC relative и absolute R² на random-парах — основная метрика.
- Hard-пары — отдельная проверка, что сигнал не selection effect.
- Мониторинг стабильности: best epoch, val_rel (в v2 loss взрывался).
- Сравнение v1→v4 по PC1–PC7 — где именно помогает ёмкость/разрешение.

## Результаты

### v1

| | abs | rel |
|---|---:|---:|
| total R² | −0.043 | −0.020 |
| PC0 | 0.676 | **0.764** |
| PC1 | 0.113 | **0.186** |
| PC2 | 0.104 | **0.145** |
| PC3 | 0.450 | **0.468** |
| PC7 | 0.250 | **0.292** |

### v2 — relative-only + fine weights + hard pairs

Обучение нестабильно (best epoch 1). Hard-пары:

| PC | hard rel R² | random rel R² |
|---|---:|---:|
| PC0 | 0.459 | 0.617 |
| PC1 | **0.606** | **0.543** |
| PC2 | 0.347 | 0.272 |
| PC3 | 0.449 | 0.347 |
| PC4 | 0.251 | 0.199 |
| PC6 | 0.028 | −0.002 |
| PC7 | 0.353 | 0.044 |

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

## Finding

Relative-постановка вытаскивает тонкую PSF: PC1/PC2 растут с 0.15–0.19 (v1)
до 0.88–0.91 (v4); при контроле coarse-параметров — до 0.94. Стабилизация
потребовала нормированного loss, mix hard/easy и маленького anchor;
relative-only режим нестабилен. PC3–PC7 частично извлекаются (0.4–0.6),
дальние PC (8+) — нет; total R² остаётся отрицательным.

## Ссылки

- `runs/relative_pixel_deabe/metrics.json` (v1)
- `runs/relative_pixel_v2/metrics.json`
- `runs/relative_pixel_v3/metrics.json`
- `runs/relative_pixel_v4/metrics.json`
- `docs/psf-embedding-results.md` §9–12; `docs/psf-research-log.md` §E1–E4
- `scripts/train_relative_pixel.py`
