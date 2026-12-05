---
id: EXP-relative-clip
type: experiment
title: "Relative-постановка на CLIP-признаках"
hypothesis: HYP-scene-nuisance
kind: probe
status: done
created: 2026-12-05
git: null
config: null
also_tests: []
---

# EXP-relative-clip

**Гипотеза:** [[HYP-scene-nuisance]]

## Что проверяем

Достаточно ли семантического CLIP-энкодера, чтобы relative-лосс вытащил
тонкую разницу PSF (без low-level входа).

## Установка

- 12k пар (1500 сцен × 8 пар), общая сцена, разные PSF.
- Target — PCA-128; сплиты те же, что в continuous-протоколе.

## Методология

- Признаки: CLIP ViT-B/32 (frozen), shared MLP.
- Loss: NLL + `MSE(mu1−mu2, t1−t2)`; absolute anchor отсутствует.

## Методология в наблюдениях и анализе

- Relative R² по всем PC и total.
- Absolute R² — не ломается ли gauge.
- Retrieval top-1 — выравнивается ли `mu` с истинным кодом.
- Сравнение с pixel-relative — где теряется сигнал.

## Результаты

| метрика | значение |
|---|---:|
| abs R² | −0.048 |
| rel R² | −0.028 |
| rel PC0 | 0.600 |
| rel PC1 | −0.052 |
| rel PC2 | −0.099 |
| retrieval top-1 | 0.003 |

## Finding

CLIP-признаки не содержат тонкой разницы: relative-лосс вытаскивает только
PC0 (масштаб). Семантический энкодер выбрасывает low-level информацию;
для тонкой PSF нужен пиксельный вход.

## Ссылки

- `runs/relative_clip_deabe/metrics.json`
- `docs/psf-embedding-results.md` §9
- `scripts/train_relative_clip.py`
