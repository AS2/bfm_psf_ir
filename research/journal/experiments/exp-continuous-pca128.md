# EXP-continuous-pca128 — непрерывный posterior по PCA-128: абсолютный прогон

**Гипотеза:** [HYP-absolute-identifiable](../hypotheses/hyp-absolute-identifiable.md)
**Тип:** study
**Статус:** выполнен (исторический; в rkit не зарегистрирован)
**Дата:** 2026-12-04 — 2026-12-05, ночь

## Что проверяем

Можно ли обучить `q(z | y, m) = N(mu, Sigma)` для тонкой PSF, если target —
непрерывный PCA-128, а split — честный по PSF.

## Установка

- PSF: `psf_micro_confocal_deabe_10k`; target — PCA-128 центрированных PSF
  64×64, `evr=0.99999`.
- PSF-split: пул 512 → train/val/test **358/77/77**.
- Scene-split: **1500/300/300** медицинских сцен; K=16 PSF на сцену;
  пары 24k/4.8k/4.8k.
- Модель: `[CLIP ViT-B/32; metadata] → mu, logvar` (128-d), Gaussian NLL,
  early stopping по val NLL; 100 эпох.

## Результаты

| метрика | значение |
|---|---:|
| best epoch | **1** |
| val NLL | 0.49 → 9.27 (взрыв) |
| test NLL | 0.646 |
| test R² (total) | **−0.039** |
| retrieval top-1 (77 held-out PSF) | 0.021 (chance 0.013) |
| retrieval top-5 | 0.071 |
| coverage@90% | 0.4275 |
| OOD AUROC | 0.786 |
| reconstruction NCC (mean) | 0.899 |

Per-PC R²:

| PC | доля дисперсии | R² модели | R² Ridge `[CLIP;meta]` |
|---|---:|---:|---:|
| PC0 | 0.58 | **0.607** | **0.862** |
| PC1 | 0.13 | −0.109 | −0.160 |
| PC2 | 0.13 | −0.104 | −0.027 |
| PC3 | 0.05 | 0.241 | **0.640** |
| PC4 | 0.016 | −0.220 | −0.106 |
| PC5 | 0.012 | −0.048 | 0.033 |
| PC6 | 0.010 | −0.131 | −0.093 |
| PC7 | 0.007 | 0.045 | **0.325** |

Ridge-проба (проверка, что провал не в MLP):

| features | total R² | PC0 | PC3 |
|---|---:|---:|---:|
| CLIP + metadata | −0.083 | 0.862 | 0.640 |
| CLIP | −0.054 | 0.847 | 0.636 |
| metadata | −0.041 | 0.340 | −0.100 |

16-d target (проверка, что провал не в размерности): test R² **−0.062**,
top-1 0.038, coverage 0.155, best epoch 1.

## Finding

Модель переобучается с первой эпохи и коллапсирует к среднему. Крупный
масштаб/NA/дефокус (PC0/PC3) частично предсказуем — и metadata, и CLIP
дают PC0 0.86/PC3 0.64. Тонкая форма (PC1/PC2/PC4+) не предсказывается:
R² ≤ 0 у MLP и у Ridge. Значит, проблема не в ёмкости/оптимизации, а в
информации: одна размытая картинка с неизвестной сценой не определяет
тонкую PSF. Total R² — неправильная метрика; нужны per-PC + калибровка.

## Провенанс

- `runs/psf_embedding_deabe/metrics.json`;
  `runs/psf_embedding_deabe_16d/metrics.json`.
- `docs/psf-embedding-results.md` §1–5.
- Скрипты: `scripts/build_psf_targets.py`, `scripts/build_continuous_pairs.py`,
  `scripts/train_psf_embedding.py`.
