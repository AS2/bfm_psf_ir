# EXP-fisher-identifiability — Fisher-анализ: сколько информации о PSF в картинке

**Гипотеза:** [HYP-absolute-identifiable](../hypotheses/hyp-absolute-identifiable.md)
**Тип:** probe (диагностика)
**Статус:** выполнен (исторический; в rkit не зарегистрирован)
**Дата:** 2026-12-05, ночь

## Что проверяем

Независимая от модели оценка идентифицируемости: сколько эффективных
комбинаций Zernike-мод видно в пространстве кодов и в пространстве
изображений. Это должно объяснить, почему absolute-модель упирается в
предел, и почему relative помогает.

## Установка

- Опорная точка: `water_60x`, z=0, confocal, pinhole 0.756 AU.
- Случайная ненулевая аберрация; ±δ=0.05 по каждой Zernike-моде 3..14;
  derivative PSF → PCA-128.
- Fisher-матрица в code-space и image-space (8 медицинских сцен).
- Скрипт: `scripts/fisher_identifiability.py`.

## Результаты

| пространство | effective rank | condition |
|---|---:|---:|
| code (PCA-128) | **5.07** | **84** |
| image | **2.93** | **2413** |

Собственные числа (code): 1062.6, 696.0, 549.9, 459.1, 215.1, 140.0, 85.9, ...
(image): 5813.5, 3938.8, 2809.7, 161.9, 135.1, 37.1, ... — обрыв после
третьего.

Per-mode sensitivity (code): все моды 3..14 дают вклад, максимум у mode 7/8
(coma) 23.4/22.0, минимум у mode 11 (8.5). В image-space максимум у mode 7/8
(75.2/62.7), минимум у mode 8/9 (4.5/4.8).

Per-PC sensitivity (code, top-16): PC1/PC2 высокие (3.44/4.04), PC5 низкая
(0.50).

## Finding

В image-space всего ~3 эффективные комбинации, condition 2413; в code-space
5.07/84. Значит, тонкие моды плохо обусловлены, и абсолютная обратная
задача из одного изображения обречена на широкий posterior. Relative/shared
scene повышает effective SNR и позволяет вытащить PC1/PC2, но не меняет
Fisher-геометрию — дальние PC остаются широкими. Это количественное
объяснение результата EXP-continuous-pca128 и границ HYP-scene-nuisance.

## Провенанс

- `runs/fisher_identifiability/metrics.json`, `fisher.png`.
- `docs/psf-research-log.md` §E3; `docs/psf-embedding-results.md` §12.
