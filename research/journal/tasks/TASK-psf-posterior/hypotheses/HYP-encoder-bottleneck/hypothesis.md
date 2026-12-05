# HYP-encoder-bottleneck — узкое место в энкодере: low-level/spectral вход вытащит тонкую PSF

**Задача:** [TASK-psf-posterior](../../task.md)
**Статус:** refuted (опровергнута)
**Дата:** 2026-12-04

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

- [EXP-continuous-pca128](../HYP-absolute-identifiable/experiments/EXP-continuous-pca128/experiment.md): CLIP+meta
  даёт PC0 0.862/PC3 0.640, тонкие ≤0.
- [FACT-image-psf-information-gap](../../../../facts/fact-image-psf-information-gap.md):
  CLIP(blurred) R²=0.187 против 0.019 у ручных признаков — энкодер важен.

## Ожидаемый эффект

Хотя бы один энкодер: fine PC1–16 R² > 0.1 и/или total R² > 0 при сохранении
PC0/PC3. Если все ≤0 — предел информационный, а не архитектурный.

## Как проверяли

Один и тот же протокол (PSF-split, scene-split, PCA-128 target, NLL),
меняется только энкодер; Ridge — как нижняя граница.

## Эксперименты

- [EXP-encoder-comparison](experiments/EXP-encoder-comparison/experiment.md)

## Вердикт: опровергнута

| энкодер | PC0 | PC3 | тонкие PC | NLL | coverage |
|---|---:|---:|---:|---:|---:|
| CLIP (Ridge) | 0.86 | 0.64 | ≤0 | — | — |
| DINO (Ridge) | 0.61 | 0.36 | ≤0 | — | — |
| custom pixel CNN | 0.30 | 0.10 | ≤0 | 0.366 | 0.674 |
| spectral CNN | 0.20 | −0.00 | ≤0 | 0.393 | 0.687 |
| hybrid | 0.30 | 0.14 | ≤0.04 | 0.354 | 0.673 |

Пять архитектур + Ridge дают один паттерн: крупный масштаб/NA/дефокус
учится, тонкая форма — нет. Spectral/hybrid улучшают NLL и калибровку,
но не тонкие PC; hybrid теряет retrieval (top-1 0.0).

## Что дальше

- Признать предел одной картинки и перейти к relative/multi-image.
- Low-level вход всё равно нужен: на CLIP relative не работает
  ([EXP-relative-clip](../HYP-scene-nuisance/experiments/EXP-relative-clip/experiment.md)), на пикселях —
  работает ([EXP-relative-pixel](../HYP-scene-nuisance/experiments/EXP-relative-pixel/experiment.md)).
