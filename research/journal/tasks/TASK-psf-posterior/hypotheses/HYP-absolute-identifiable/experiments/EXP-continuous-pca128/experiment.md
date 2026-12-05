---
id: EXP-continuous-pca128
type: experiment
title: "Непрерывный posterior по PCA-128: абсолютный прогон"
hypothesis: HYP-absolute-identifiable
kind: study
status: done
created: 2026-12-04
git: null
config: null
also_tests: []
---

# EXP-continuous-pca128

**Гипотеза:** [[HYP-absolute-identifiable]]

## Что проверяем

Можно ли обучить `q(z | y, m) = N(mu, Sigma)` для тонкой PSF, если target —
непрерывный PCA-128, а split — честный по PSF.

## Установка

- PSF: `psf_micro_confocal_deabe_10k`; target — PCA-128 центрированных PSF
  64×64, `evr=0.99999`.
- PSF-split: пул 512 → train/val/test **358/77/77**.
- Scene-split: **1500/300/300** медицинских сцен; K=16 PSF на сцену;
  пары 24k/4.8k/4.8k.
- 100 эпох, early stopping по val NLL.

## Методология

- Вход: CLIP ViT-B/32 (frozen) + metadata.
- Голова: `[CLIP; metadata] → mu, logvar` (128-d).
- Loss: Gaussian NLL; dropout; early stopping.

## Методология в наблюдениях и анализе

- Per-PC R² — основная метрика; total R² фиксируется, но не используется
  как критерий.
- Ridge-проба на тех же признаках — отделяет информационный предел от
  ёмкости MLP.
- 16-d target — проверка, что провал не в размерности.
- Диагностика: coverage@90%, OOD AUROC, reconstruction NCC, кривая val NLL.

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

Ridge-проба:

| features | total R² | PC0 | PC3 |
|---|---:|---:|---:|
| CLIP + metadata | −0.083 | 0.862 | 0.640 |
| CLIP | −0.054 | 0.847 | 0.636 |
| metadata | −0.041 | 0.340 | −0.100 |

16-d target: test R² **−0.062**, top-1 0.038, coverage 0.155, best epoch 1.

## Finding

Модель переобучается с первой эпохи и коллапсирует к среднему. Крупный
масштаб/NA/дефокус (PC0/PC3) частично предсказуем; тонкая форма
(PC1/PC2/PC4+) не предсказывается ни MLP, ни Ridge. Проблема не в
ёмкости/оптимизации, а в информации: одна размытая картинка с неизвестной
сценой не определяет тонкую PSF. Total R² — неправильная метрика.

## Ссылки

- `runs/psf_embedding_deabe/metrics.json`
- `runs/psf_embedding_deabe_16d/metrics.json`
- `docs/psf-embedding-results.md` §1–5
- `scripts/build_psf_targets.py`, `scripts/build_continuous_pairs.py`,
  `scripts/train_psf_embedding.py`
