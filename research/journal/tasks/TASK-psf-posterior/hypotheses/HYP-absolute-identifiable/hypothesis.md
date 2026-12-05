# HYP-absolute-identifiable — абсолютный код PSF извлекается из одной размытой картинки

**Задача:** [TASK-psf-posterior](../../task.md)
**Статус:** refuted (опровергнута)
**Дата:** 2026-12-04

## Идея решения

Обучить голову `[CLIP(blurred); metadata] → mu, logvar` в пространстве
PCA-128 центрированных PSF; оценивать не только total R², но и per-PC R².
Если coarse-компоненты (PC0/PC3) учатся, а тонкие (PC1/PC2/PC4...) — нет,
проверить, не является ли это следствием ёмкости: сравнить MLP с Ridge
и с уменьшенным target (16-d).

## Предпосылки

- [FACT-psf-dataset-grid](../../../../facts/fact-psf-dataset-grid.md): 80% PSF имеют
  `z>0`, аберрации мягкие — глобальный MSE определяется дефокусом/масштабом.
- [FACT-image-psf-information-gap](../../../../facts/fact-image-psf-information-gap.md):
  при неизвестной сцене линейный readout по картинке объясняет 2% дисперсии,
  metadata — 54%.
- 16-way CLIP baseline: coarse scene-invariant признаки извлекаемы
  ([EXP-clip-contrastive-k16](experiments/EXP-clip-contrastive-k16/experiment.md)).

## Ожидаемый эффект

Если гипотеза верна — test total R² > 0, а per-PC R² тонких компонент
(PC1, PC2, PC4) заметно положительны и растут с ёмкостью/данными.
Если неверна — модель коллапсирует к среднему, total R² ≤ 0, тонкие PC ≤ 0,
и Ridge-проба даёт тот же паттерн (информационный предел, не оптимизация).

## Как проверяли

1. Полный continuous-прогон: PCA-128, PSF-split 358/77/77, сцены
   1500/300/300, K=16, 100 эпох.
2. Ridge-probe на тех же признаках — проверка, что провал не в MLP.
3. 16-d target — проверка, что провал не в размерности.
4. Fisher-анализ — независимая оценка обусловленности обратной задачи.

## Эксперименты

- [EXP-continuous-pca128](experiments/EXP-continuous-pca128/experiment.md) — основной, отрицательный.
- [EXP-fisher-identifiability](experiments/EXP-fisher-identifiability/experiment.md) — диагностика предела.

## Вердикт: опровергнута

- test R² = **−0.039**; best epoch 1; val NLL 0.49 → 9.27 (переобучение
  с первой эпохи).
- per-PC: PC0 R² 0.607 (Ridge 0.862), PC3 0.241 (Ridge 0.640);
  PC1 −0.109 (Ridge −0.160), PC2 −0.104 (−0.027), PC4 −0.220.
- Ridge даёт тот же паттерн: total −0.083/CLIP −0.054/metadata −0.041 при
  PC0 0.862 и PC3 0.640.
- 16-d target: R² −0.062, top-1 0.038, best epoch 1 — размерность не спасает.
- retrieval top-1 0.021 (chance 0.013), coverage@90% 0.4275, OOD AUROC 0.786,
  reconstruction NCC 0.899.

Вывод: одна размытая картинка с неизвестной сценой не определяет тонкую PSF;
total R² — неправильная метрика (её перевешивают дальние PC).

## Что дальше

- Перейти к relative-постановке ([HYP-scene-nuisance](../HYP-scene-nuisance/hypothesis.md)).
- Для неидентифицируемых компонент выдавать широкую калиброванную `Sigma`,
  а не точку ([HYP-calibration](../HYP-calibration/hypothesis.md)).
- Проверить multi-image/phase diversity — там сцена перестаёт быть nuisance.
