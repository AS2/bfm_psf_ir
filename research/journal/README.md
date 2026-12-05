# Журнал: PSF posterior

Индекс по задачам. Иерархия: задача → гипотезы → эксперименты → отчёт
(`experiment.md`) и логи (`runs/`).

`rkit graph` строит ту же структуру, но только для узлов, созданных через
`rkit`; этот журнал — обычные md, в rkit ещё не зарегистрирован.

## TASK-psf-posterior — q(h | m, y)

[task.md](tasks/TASK-psf-posterior/task.md)

Гипотезы:

- [HYP-absolute-identifiable](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/hypothesis.md) — refuted
  - [EXP-clip-contrastive-k16](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/experiments/EXP-clip-contrastive-k16/experiment.md) — sanity
  - [EXP-continuous-pca128](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/experiments/EXP-continuous-pca128/experiment.md) — study
  - [EXP-fisher-identifiability](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/experiments/EXP-fisher-identifiability/experiment.md) — probe
- [HYP-encoder-bottleneck](tasks/TASK-psf-posterior/hypotheses/HYP-encoder-bottleneck/hypothesis.md) — refuted
  - [EXP-encoder-comparison](tasks/TASK-psf-posterior/hypotheses/HYP-encoder-bottleneck/experiments/EXP-encoder-comparison/experiment.md) — study
- [HYP-scene-nuisance](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/hypothesis.md) — supported
  - [EXP-relative-clip](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/experiments/EXP-relative-clip/experiment.md) — probe
  - [EXP-relative-pixel](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/experiments/EXP-relative-pixel/experiment.md) — study
  - [EXP-matched-pair](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/experiments/EXP-matched-pair/experiment.md) — probe
- [HYP-data-scaling](tasks/TASK-psf-posterior/hypotheses/HYP-data-scaling/hypothesis.md) — refuted
  - [EXP-scaling-v5b](tasks/TASK-psf-posterior/hypotheses/HYP-data-scaling/experiments/EXP-scaling-v5b/experiment.md) — study
- [HYP-calibration](tasks/TASK-psf-posterior/hypotheses/HYP-calibration/hypothesis.md) — inconclusive
  - [EXP-calibration](tasks/TASK-psf-posterior/hypotheses/HYP-calibration/experiments/EXP-calibration/experiment.md) — study

Факты (однострочные наблюдения — в [индексе](facts/INDEX.md)):

- [FACT-psf-functional-distance](facts/fact-psf-functional-distance.md)
- [FACT-psf-dataset-grid](facts/fact-psf-dataset-grid.md)
- [FACT-nuisance-dominance](facts/fact-nuisance-dominance.md)
- [FACT-tails-vs-asymmetry](facts/fact-tails-vs-asymmetry.md)
- [FACT-image-psf-information-gap](facts/fact-image-psf-information-gap.md)
- [FACT-fisher-rank](facts/fact-fisher-rank.md)

Числа в записях — из `runs/*/metrics.json`; прогоны не проходили через
`rkit run` и в `runs.jsonl` не попали.
