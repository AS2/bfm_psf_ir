# Журнал: PSF posterior — реконструкция цикла

Черновик исследовательского журнала по задаче
[posterior q(h | m, y)](tasks/TASK-psf-posterior/task.md), восстановленный по
артефактам работы 2026-12-03 — 2026-12-05.

Это **md-реконструкция в иерархии** `task → hypothesis → experiment`:
у каждой задачи — свои гипотезы, у каждой гипотезы — свои эксперименты,
у каждого эксперимента — отчёт `experiment.md` и каталог `runs/` для логов
прогонов. В rkit пока не зарегистрировано (`runs.jsonl` нет), числа взяты
из `runs/*/metrics.json` и `docs/`.

## Структура

```text
research/journal/
├── README.md
├── VALIDATION.md            # сверка чисел с артефактами
├── chronicle.md             # хронология цикла
├── facts/                   # сквозные наблюдения (вход для гипотез)
└── tasks/
    └── TASK-psf-posterior/
        ├── task.md
        └── hypotheses/
            ├── HYP-absolute-identifiable/
            │   ├── hypothesis.md
            │   └── experiments/
            │       ├── EXP-clip-contrastive-k16/
            │       │   ├── experiment.md     # отчёт по эксперименту
            │       │   └── runs/             # логи прогонов (пока пусто)
            │       ├── EXP-continuous-pca128/
            │       └── EXP-fisher-identifiability/
            ├── HYP-encoder-bottleneck/
            │   └── experiments/EXP-encoder-comparison/
            ├── HYP-scene-nuisance/
            │   └── experiments/
            │       ├── EXP-relative-clip/
            │       ├── EXP-relative-pixel/
            │       └── EXP-matched-pair/
            ├── HYP-data-scaling/
            │   └── experiments/EXP-scaling-v5b/
            └── HYP-calibration/
                └── experiments/EXP-calibration/
```

Факты вынесены на уровень журнала намеренно: они сквозные и могут
использоваться несколькими задачами.

## Как читать

1. [chronicle.md](chronicle.md) — хронология: что делали, в каком порядке,
   какие выводы и уроки. Начинать здесь.
2. [task.md](tasks/TASK-psf-posterior/task.md) — формализация задачи,
   метрики, границы.
3. Гипотезы задачи — в `tasks/TASK-psf-posterior/hypotheses/`; у каждой
   свой вердикт и ссылки на её эксперименты.
4. Эксперименты — в `hypotheses/<HYP>/experiments/<EXP>/`; `experiment.md` —
   отчёт (установка, числа, finding, провенанс), `runs/` — место для логов.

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
| [HYP-absolute-identifiable](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/hypothesis.md) | refuted | абсолютный код тонкой PSF из одной картинки не извлекается |
| [HYP-encoder-bottleneck](tasks/TASK-psf-posterior/hypotheses/HYP-encoder-bottleneck/hypothesis.md) | refuted | смена энкодера (DINO/CNN/spectral/hybrid) не помогает |
| [HYP-scene-nuisance](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/hypothesis.md) | supported | relative-постановка вытаскивает PC1/PC2 (0.88–0.94) |
| [HYP-data-scaling](tasks/TASK-psf-posterior/hypotheses/HYP-data-scaling/hypothesis.md) | refuted | 500→700 сцен не даёт скачка; 1000 — OOM |
| [HYP-calibration](tasks/TASK-psf-posterior/hypotheses/HYP-calibration/hypothesis.md) | inconclusive | диагональ адекватна per-PC, но не joint |

## Эксперименты

| id | гипотеза | тип | итог |
|---|---|---|---|
| [EXP-clip-contrastive-k16](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/experiments/EXP-clip-contrastive-k16/experiment.md) | absolute | sanity | top-1 0.525 — coarse PSF извлекаем |
| [EXP-continuous-pca128](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/experiments/EXP-continuous-pca128/experiment.md) | absolute | study | R² −0.039; тонкие PC ≤0 |
| [EXP-encoder-comparison](tasks/TASK-psf-posterior/hypotheses/HYP-encoder-bottleneck/experiments/EXP-encoder-comparison/experiment.md) | encoder | study | все энкодеры: тонкие PC ≤0 |
| [EXP-relative-clip](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/experiments/EXP-relative-clip/experiment.md) | scene | probe | CLIP relative не работает (PC1 −0.05) |
| [EXP-relative-pixel](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/experiments/EXP-relative-pixel/experiment.md) | scene | study | v4: PC1 0.88, PC2 0.91 |
| [EXP-scaling-v5b](tasks/TASK-psf-posterior/hypotheses/HYP-data-scaling/experiments/EXP-scaling-v5b/experiment.md) | data scaling | study | 500→700 без скачка; 1000 — OOM |
| [EXP-matched-pair](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/experiments/EXP-matched-pair/experiment.md) | scene | probe | matched: PC1/PC2 0.94 |
| [EXP-fisher-identifiability](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/experiments/EXP-fisher-identifiability/experiment.md) | absolute | probe | image rank 2.93, cond 2413 |
| [EXP-calibration](tasks/TASK-psf-posterior/hypotheses/HYP-calibration/experiments/EXP-calibration/experiment.md) | calibration | study | joint coverage 0.674 |

## Провенанс чисел

- Приоритет: `runs/<dir>/metrics.json`.
- Сводные `docs/psf-*.md` местами расходятся в третьем знаке (пересчёт
  после смены версии скрипта); в журнале — значения из `metrics.json`.
- Ещё одна причина расхождений: размер eval-набора. В docs — 300 тестовых
  сцен, в чекпоинтах v3/v4 — 100, v5b — 200; 300-сценовый пересчёт не сохранён.
  Подробный разбор — [VALIDATION.md](VALIDATION.md).
- Исторические прогоны **не** проходили через `rkit run`; `runs.jsonl`
  отсутствует. Поэтому эксперименты помечены «выполнен (исторический)».

## Что дальше

- **Иерархия vs rkit.** Сейчас rkit 0.1.0 кладёт гипотезы в
  `research/hypotheses/<HYP>/…`, а не внутрь задачи. Чтобы rkit вёл
  `tasks/<TASK>/hypotheses/<HYP>/experiments/<EXP>/`, нужно менять пути в
  `src/rkit/nodes.py` (репозиторий `clearml_ops_kit`) — отдельное решение,
  скиллы и шаблоны узлов этого не задают.
- Решить, как регистрировать исторические эксперименты в rkit (как
  `FACT`/заметки, а не как run-записи, либо перезапустить ключевые через
  `rkit run`).
- Для новых гипотез — полный цикл: `rkit new hypothesis` → `rkit new
  experiment` → `rkit run` → Finding → verdict.
- Первые кандидаты: matched-pair training (PC4–PC7), difference-logvar
  калибровка, multi-image/phase diversity, Zernike-target ablation.
