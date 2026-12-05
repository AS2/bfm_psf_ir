# Журнал: PSF posterior — реконструкция цикла

Черновик исследовательского журнала по задаче
[posterior q(h | m, y)](task-psf-posterior.md), восстановленный по
артефактам работы 2026-12-03 — 2026-12-05.

Это **md-файлы, не зарегистрированные в rkit**: узлов `research/tasks/…`
и `runs.jsonl` пока нет, числа взяты из `runs/*/metrics.json` и `docs/`.
Регистрация в rkit — следующий шаг (см. «Что дальше»).

## Как читать

1. [chronicle.md](chronicle.md) — хронология: что делали, в каком порядке,
   какие выводы и уроки. Начинать здесь.
2. [task-psf-posterior.md](task-psf-posterior.md) — формализация задачи,
   метрики, границы.
3. `facts/` — наблюдения о PSF-датасете и идентифицируемости (что известно
   до гипотез).
4. `hypotheses/` — гипотезы с критериями и вердиктами.
5. `experiments/` — по одному эксперименту на файл: установка, числа,
   finding, провенанс.

## Факты (наблюдения)

| id | утверждение |
|---|---|
| [FACT-psf-functional-distance](facts/fact-psf-functional-distance.md) | «разница влияния» PSF = спектральная формула; Spearman 0.998 против реального RMSE |
| [FACT-psf-dataset-grid](facts/fact-psf-dataset-grid.md) | 10k grid-датасет: состав, `n_g` константа, мягкие аберрации |
| [FACT-nuisance-dominance](facts/fact-nuisance-dominance.md) | глобально расстояние задают режим/масштаб/z; семейство — 0.005% |
| [FACT-tails-vs-asymmetry](facts/fact-tails-vs-asymmetry.md) | хвосты (widefield+z) и асимметрии (confocal astigmatism) — разные популяции |
| [FACT-image-psf-information-gap](facts/fact-image-psf-information-gap.md) | metadata 54%, картинка при неизвестной сцене 2%, при фиксированной 99.95% |
| [FACT-fisher-rank](facts/fact-fisher-rank.md) | image-space Fisher: rank 2.93, condition 2413 |

## Гипотезы и вердикты

| id | статус | суть |
|---|---|---|
| [HYP-absolute-identifiable](hypotheses/hyp-absolute-identifiable.md) | refuted | абсолютный код тонкой PSF из одной картинки не извлекается |
| [HYP-encoder-bottleneck](hypotheses/hyp-encoder-bottleneck.md) | refuted | смена энкодера (DINO/CNN/spectral/hybrid) не помогает |
| [HYP-scene-nuisance](hypotheses/hyp-scene-nuisance.md) | supported | relative-постановка вытаскивает PC1/PC2 (0.88–0.94) |
| [HYP-data-scaling](hypotheses/hyp-data-scaling.md) | refuted | 500→700 сцен не даёт скачка; 1000 — OOM |
| [HYP-calibration](hypotheses/hyp-calibration.md) | inconclusive | диагональ адекватна per-PC, но не joint |

## Эксперименты

| id | гипотеза | тип | итог |
|---|---|---|---|
| [EXP-clip-contrastive-k16](experiments/exp-clip-contrastive-k16.md) | absolute | sanity | top-1 0.525 — coarse PSF извлекаем |
| [EXP-continuous-pca128](experiments/exp-continuous-pca128.md) | absolute | study | R² −0.039; тонкие PC ≤0 |
| [EXP-encoder-comparison](experiments/exp-encoder-comparison.md) | encoder | study | все энкодеры: тонкие PC ≤0 |
| [EXP-relative-clip](experiments/exp-relative-clip.md) | scene | probe | CLIP relative не работает (PC1 −0.05) |
| [EXP-relative-pixel](experiments/exp-relative-pixel.md) | scene | study | v4: PC1 0.88, PC2 0.91 |
| [EXP-matched-pair](experiments/exp-matched-pair.md) | scene | probe | matched: PC1/PC2 0.94 |
| [EXP-fisher-identifiability](experiments/exp-fisher-identifiability.md) | absolute | probe | image rank 2.93, cond 2413 |
| [EXP-calibration](experiments/exp-calibration.md) | calibration | study | joint coverage 0.674 |

## Провенанс чисел

- Приоритет: `runs/<dir>/metrics.json`.
- Сводные `docs/psf-*.md` местами расходятся в третьем знаке (пересчёт
  после смены версии скрипта); в журнале — значения из `metrics.json`.
- Исторические прогоны **не** проходили через `rkit run`; `runs.jsonl`
  отсутствует. Поэтому эксперименты помечены «выполнен (исторический)».

## Что дальше

- Решить, как регистрировать исторические эксперименты в rkit (как
  `FACT`/заметки, а не как run-записи, либо перезапустить ключевые через
  `rkit run`).
- Для новых гипотез — полный цикл: `rkit new hypothesis` → `rkit new
  experiment` → `rkit run` → Finding → verdict.
- Первые кандидаты: matched-pair training (PC4–PC7), difference-logvar
  калибровка, multi-image/phase diversity, Zernike-target ablation.
