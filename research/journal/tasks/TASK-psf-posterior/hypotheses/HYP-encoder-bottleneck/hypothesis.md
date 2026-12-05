---
id: HYP-encoder-bottleneck
type: hypothesis
title: "Узкое место в энкодере: low-level/spectral вход вытащит тонкую PSF"
task: TASK-psf-posterior
status: refuted
created: 2026-12-04
---

# HYP-encoder-bottleneck

**Задача:** [[TASK-psf-posterior]]

## Идея решения

CLIP обучен быть blur-robust и выбрасывает low-level информацию. Заменить
энкодер на:

- DINO ViT-S/14 (другой семантический энкодер);
- маленькую CNN на пикселях, обученную на paired-данных (NLL + SupCon);
- spectral CNN (log-spectrum + OTF residual);
- hybrid pixel+spectral.

Если хотя бы один энкодер даёт положительные тонкие PC — проблема была
в CLIP, а не в данных.

## Предпосылки

- CLIP+meta даёт PC0 0.862/PC3 0.640, но тонкие PC ≤0
  (`docs/psf-embedding-results.md` §2–4).
- CLIP(blurred) объясняет 18.7% дисперсии PSF против 1.9% у ручных
  признаков — энкодер важен, но семантический (`docs/psf-diversity.md` §5.9).

## Ожидаемый эффект

Хотя бы один энкодер: fine PC1–16 R² > 0.1 и/или total R² > 0 при сохранении
PC0/PC3. Если все ≤0 — предел информационный, а не архитектурный.

## Как проверяем

Один и тот же протокол (PSF-split, scene-split, PCA-128 target, NLL),
меняется только энкодер; Ridge — как нижняя граница; метрики per-PC,
NLL, coverage, retrieval.
