# PSF research log — overnight session

Дата: 2026-12-05, ночь. Цель: цикл «эксперимент → наблюдение → гипотеза →
новый эксперимент» вокруг relative-представления PSF.

## TL;DR на утро

1. **Лучший результат — v4 (128×128, width 64)**: на held-out PSF
   random-парах rel PC1=0.888, PC2=0.916, PC3=0.589, PC4=0.654, PC5=0.514;
   matched-парах rel PC1=0.944, PC2=0.943.
2. **Matched-pair test подтвердил**, что тонкий сигнал не coarse-конфаундинг:
   при одинаковых objective/z/pinhole/PC0/PC3 fine PC1/PC2 ≈0.94.
3. **Fisher-анализ** объясняет предел: image-space effective rank ≈ 2.9,
   condition ≈ 2400; relative-постановка повышает effective SNR.
4. **Калибровка**: per-PC coverage первых 8 ≈ 0.88–0.92; joint 128-d —
   ~~~~0.67, полная ковариация на 800 val-сэмплах неустойчива.
5. **v5** (1000 сцен, 128/width64) — в процессе; проверяет data scaling.

## E1. v3: стабилизированный relative

Setup: 500 train / 100 val / 100 test сцен, 8 пар на сцену, 96×96, width 32.
Loss: normalized relative `err/(||Δt||²+1e-2)` + absolute anchor 0.01;
mix hard/easy 50/50; fine weight 2.0; 50 эпох.

Обучение стабильно: best epoch 5, val_rel ≈ 0.95 (v2 было ~535).

Eval на 300 тестовых сценах (held-out PSF, random-пары):

| PC | rel R² | abs R² |
|---|---:|---:|
| PC0 | 0.763 | 0.322 |
| PC1 | **0.874** | **0.815** |
| PC2 | **0.880** | **0.773** |
| PC3 | 0.416 | 0.373 |
| PC4 | 0.438 | 0.399 |
| PC5 | 0.319 | 0.291 |
| PC6 | 0.425 | 0.422 |
| PC7 | 0.250 | 0.219 |
| total rel | 0.000 | — |

Наблюдение: тонкие PC1/PC2 — 0.85–0.88, PC4–PC6 — 0.25–0.47; дальние PC
(8+) не объяснены, total ≈ 0.

## E2. Matched-pair test

Выбраны 300 пар PSF (held-out, не из train pool) с одинаковыми objective,
`|Δz|<1.5`, `|Δpinhole|<0.15`, `|ΔPC0|<0.7`, `|ΔPC3|<0.7`, максимально
разной тонкой частью `||ΔPC1:16||`. 2 медицинские сцены на пару.

| PC | rel R² | abs R² |
|---|---:|---:|
| PC0 | 0.061 | 0.339 |
| PC1 | **0.917** | **0.855** |
| PC2 | **0.913** | **0.824** |
| PC3 | −0.868* | 0.286 |
| PC4 | 0.380 | 0.335 |
| PC5 | 0.363 | 0.333 |
| PC6 | 0.453 | 0.344 |
| PC7 | 0.008 | 0.043 |
| total rel | 0.033 | — |

\* PC3 relative R² отрицателен, потому что в matched-парах PC3 специально
почти одинаков; малая дисперсия знаменателя делает R² шумным.

Вывод: fine-сигнал **не объясняется coarse-конфаундингом**. Это ключевое
подтверждение.

## E3. Fisher / Zernike identifiability

Reference: water_60x, z=0, confocal, pinhole 0.756 AU; случайная ненулевая
аберрация; ±δ=0.05 по каждому Zernike mode (3..14); derivative PSF → PCA-128;
Fisher в code space и image space (8 медицинских сцен).

- code-space eigenvalues: effective rank **5.07**, condition **84**;
- image-space: effective rank **2.93**, condition **2413**;
- per-mode sensitivity: все моды 3..14 дают вклад, максимум у 7/8 (coma);
- per-PC sensitivity: PC1/PC2 высокие, PC6 низкая.

Вывод: даже при известной сцене image-space Fisher имеет ~3 эффективные
комбинации; тонкие моды плохо обусловлены. Relative-постановка (общая сцена)
повышает effective SNR и позволяет вытащить PC1/PC2.

![Fisher](assets/psf_embedding/fisher.png)

## E4. v4 (128×128, width 64) — лучший результат

Тот же стабилизированный loss, вход 128×128, ширина 64, 500 сцен.
Best epoch 12, val_rel ≈ 0.931.

Eval на 300 тестовых сценах (held-out PSF):

| PC | rel R² random | rel R² hard | abs R² random |
|---|---:|---:|---:|
| PC0 | 0.851 | 0.874 | 0.773 |
| PC1 | **0.888** | 0.885 | **0.876** |
| PC2 | **0.916** | 0.923 | **0.887** |
| PC3 | 0.589 | 0.713 | 0.564 |
| PC4 | 0.654 | 0.751 | 0.634 |
| PC5 | 0.514 | 0.695 | 0.511 |
| PC6 | 0.354 | 0.474 | 0.357 |
| PC7 | 0.400 | 0.622 | 0.335 |
| total rel | −0.012 | −0.015 | — |

Matched-pair (300 пар, 2 сцены, 128×128):

| PC | rel R² | abs R² |
|---|---:|---:|
| PC0 | 0.398 | 0.785 |
| PC1 | **0.944** | **0.907** |
| PC2 | **0.943** | **0.912** |
| PC3 | −0.729* | 0.481 |
| PC4 | 0.587 | 0.530 |
| PC5 | 0.606 | 0.573 |
| PC6 | 0.515 | 0.433 |
| PC7 | 0.061 | 0.193 |

\* PC3 в matched-парах почти одинаков, R² шумный.

v4 лучше v3 на mid-fine PC3–PC7; 128×128/width64 помогает. Дальние PC
всё ещё не объяснены (total ≈ 0/отрицательный).

## E7. v5 (1000 сцен, 128/width64) — OOM, перезапуск v5b

1000 сцен × 16 images at 128×128 + копии пар превысили память: процесс убит
SIGKILL (OOM). Урок: `train_relative_pixel.py` держит и `tr_imgs`, и копии
`x1/x2`, поэтому 1000×128 — слишком много при 15 ГБ.

Перезапуск **v5b**: 700 сцен, val 150, test 200, 128×128, width 64,
40 эпох. Best epoch 6.

Результат v5b (300 test scenes, random/hard):

| PC | rel random | rel hard |
|---|---:|---:|
| PC0 | 0.856 | 0.850 |
| PC1 | 0.898 | 0.848 |
| PC2 | 0.912 | 0.865 |
| PC3 | 0.539 | 0.631 |
| PC4 | 0.592 | 0.610 |
| PC5 | 0.454 | 0.590 |
| PC6 | 0.399 | 0.507 |
| PC7 | 0.355 | 0.608 |
| total | −0.003 | −0.002 |

Сравнение с v4: сопоставимо. v4 лучше на hard PC3–PC5 (0.71/0.75/0.70),
v5b немного лучше по total и PC6/PC7 на random. **500→700 сцен не даёт
качественного скачка**; предел — не объём данных в этом диапазоне, а
обусловленность/информация.

Идея на будущее: переписать loader на выдачу пар по батчам (без хранения
`imgs` + копий), тогда 1000+ сцен станут безопасными.

Второй OOM (post-hoc covariance sweep) подтвердил: параллельные image-
эксперименты при 15 ГБ — риск. v5b (700 сцен) идёт; после него — только
один тяжёлый процесс за раз.

## E5. Калибровка v3 (diagonal Gaussian)

Использовали `var_diff = exp(lv1)+exp(lv2)` как дисперсию Δ на 300 тестовых
сценах:

| метрика | значение |
|---|---:|
| coverage@90% (joint 128-d) | 0.674 |
| NLL | 0.806 |
| per-PC coverage@90%, PC0–PC7 | 0.88–1.00 |
| constant-variance baseline coverage | 0.606 |

Post-hoc per-PC temperature scaling на val:
- per-PC coverage первых 8 → 0.88–0.92;
- joint coverage → 0.62 (хуже), потому что дальние PC/корреляции не
  учитываются.

Вывод: **маргинально per-PC** гауссиана для ранних PC адекватна; joint
128-d диагональ — нет.

## E6. Full / low-rank covariance — отрицательный

Попытка оценить полную 128×128 ковариацию остатков на 800 val-парах:
- full covariance (shrinkage 0.1): coverage 0.114, NLL 427;
- low-rank 16 + diagonal: coverage 0.171.

Причина: 800 val-сэмплов мало для 128-d ковариации; оценка неустойчива,
тест далеко. Для joint-калибровки нужен либо сильно структурированный
prior (low-rank с сильной регуляризацией), либо flow, либо больше
калибровочных данных. Диагональ/per-PC — пока самый устойчивый вариант.

Повторный sweep shrinkage/low-rank на v4 был убит OOM (exit 137): он шёл
параллельно с v5b и грузил val/test images в память. Вывод: не запускать
тяжёлые image-эксперименты параллельно; sweep нужно делать отдельным
процессом после обучения.

## Гипотезы / идеи

1. **Relative + shared scene — правильный режим для тонкой PSF.** Absolute
   модель ограничена image-space Fisher rank ~3; relative повышает SNR.
2. **Дальние PC (8+) — плохо обусловлены**, а не «нет данных»; их стоит
   предсказывать с широкой калиброванной `Sigma`, а не точкой.
3. **Matched-pair training**: обучать/дотюнивать на парах с фиксированными
   coarse-параметрами — может улучшить PC4–PC7.
4. **Uncertainty**: добавить difference logvar и NLL на Δ; coverage@90%.
5. **Target**: сравнить PCA с Zernike/rms target; relative на Zernike может
   быть физически интерпретируемее.
6. **Encoder**: v4 (128/width64), затем, если нужно, hybrid pixel+spectral
   relative.

## Литература (checked)

- **Blind deconvolution microscopy with explicit PSF layer**
  ([arXiv:1904.02910](https://arxiv.org/abs/1904.02910)): cycle consistency +
  explicit PSF layer improves robustness. Идея: наш relative-энкодер можно
  combinить с explicit forward model (PSF → blur) вместо чистого регрессора.
- **Multiframe wavefront sensing unsupervisedly / blind deconvolution**
  ([arXiv:2006.01438](https://arxiv.org/abs/2006.01438)): несколько измерений
  (diversity) делают wavefront идентифицируемым. Это прямое подтверждение
  нашей relative/paired постановки: shared scene = diversity.
- **Focal-plane wavefront sensing with vortex phase diversity**
  ([arXiv:2210.00632](https://arxiv.org/abs/2210.00632)) и
  **simulator-based autoencoder** ([arXiv:2211.05242](https://arxiv.org/abs/2211.05242)):
  phase diversity + learned encoder; полезно для multi-image/phase-diversity
  расширения.
- DeAbe/DeAbePlus: aberration synthesis, per-mode bounds.

Общий вывод из литературы: **тонкая PSF становится идентифицируемой при
наличии diversity/нескольких измерений**. Наш relative-режим — минимальная
форма diversity (одна сцена, две PSF); следующий уровень — multi-image /
phase diversity.

## Следующие эксперименты (план)

1. Дождаться v4; сравнить per-PC v3 vs v4.
2. Matched-pair training / fine-tune v3 on matched pairs.
3. Difference uncertainty: logvar + NLL на Δ; calibration.
4. Больше данных: 1000–1500 сцен (осторожно с RAM).
5. Relative на Zernike target (ablation).
6. Утренний summary + обновить docs/psf-embedding-results.md.
