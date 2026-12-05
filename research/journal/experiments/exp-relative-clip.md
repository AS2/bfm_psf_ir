# EXP-relative-clip — relative-постановка на CLIP-признаках

**Гипотеза:** [HYP-scene-nuisance](../hypotheses/hyp-scene-nuisance.md)
**Тип:** probe
**Статус:** выполнен (исторический; в rkit не зарегистрирован)
**Дата:** 2026-12-05, ночь

## Что проверяем

Достаточно ли семантического CLIP-энкодера, чтобы relative-лосс вытащил
тонкую разницу PSF (без low-level входа).

## Установка

- 12k пар (1500 сцен × 8 пар), общая сцена, разные PSF.
- Признаки: CLIP ViT-B/32 (frozen); shared MLP.
- Loss: NLL + `MSE(mu1−mu2, t1−t2)`; target — PCA-128.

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
PC0 (масштаб). Значит, семантический энкодер выбрасывает low-level
информацию, и для тонкой PSF нужен пиксельный вход. Это отрицательный
результат для HYP-scene-nuisance в части «достаточно любого энкодера», но
не для самой relative-идеи.

## Провенанс

- `runs/relative_clip_deabe/metrics.json`.
- `docs/psf-embedding-results.md` §9.
- Скрипт: `scripts/train_relative_clip.py`.
