---
id: FACT-psf-functional-distance
type: fact
title: "«Разница влияния» PSF считается спектральной формулой"
source_type: script
confidence: high
status: active
created: 2026-12-04
evidence: ["scripts/psf_diversity.py", "docs/psf-diversity.md", ".scratch/psf_diversity/validation_kernel_mse_all.json"]
---

# FACT-psf-functional-distance

## Факт - короткая формулировка

MSE разницы размытий двух PSF равен спектральной свёртке `S_x·|ΔH|²` и воспроизводит реальный RMSE со Spearman 0.998.

## Факт - полная формулировка

Для двух PSF `h_i`, `h_j` (сумма 1) и пробных изображений `x` средний MSE
размытий выражается через спектры:

```
E_x || y_i − y_j ||² = (1/N²) Σ_ω S_x(ω) · |H_i(ω) − H_j(ω)|²,
```

где `H = DFT(h)`, `S_x(ω) = E|X(ω)|²`. Это позволяет считать расстояние
одним FFT на PSF, без свёртки каждой картинки.

Валидация на 60 парах PSF и 47 пробных изображениях 256×256
(`.scratch/psf_diversity/validation_kernel_mse_all.json`):

| проверка | Spearman | median(факт / предсказание) |
|---|---:|---:|
| `mse`-метрика vs фактический RMSE | **0.9982** | **0.9134** |
| спектральная формула на сетке 256 vs факт | 0.9994 | 1.0443 |
| `grad`-метрика (|ω|¹) vs обычный RMSE | 0.971 | 0.793 |

Семейство метрик: вес `W(ω) = S_x(ω)·|ω|^β`, β=0 — `mse` (основная),
β=1 — `grad` (detail-weighted), β=2 — `lap`. MSE- и grad-метрики дают
Spearman 0.944 по расстояниям, но Jaccard множеств 64 экстремальных якорей
всего 0.076 — геометрия устойчива, конкретные крайние точки — нет.

## Условия применимости

- Линейная модель формирования изображения (без шума/насыщения); PSF
  центрированы генератором.
- `S_x` — средний спектр пробных изображений; при смене корпуса метрика
  пересчитывается.
- Абсолютное значение `grad` не равно MSE (это перевзвешенная метрика).

## Как проверить

```bash
.venv/bin/python scripts/psf_diversity.py validate \
  --psf-dir data/processed/psf_micro_grid_10k \
  --corpus data/processed/image_corpus_256
```
