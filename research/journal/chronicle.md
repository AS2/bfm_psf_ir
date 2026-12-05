# Хроника: кластеризация PSF по влиянию → posterior q(h | m, y)

Период: 2026-12-03 — 2026-12-05.
Источники: `docs/psf-diversity.md`, `docs/clip-psf-baseline.md`,
`docs/psf-embedding-protocol.md`, `docs/psf-embedding-results.md`,
`docs/psf-research-log.md`, `docs/psf-morning-summary.md`,
`docs/handoff_new_chat.md`, `runs/*/metrics.json`, `scripts/*.py`.

Даты — по mtime артефактов, а не по сообщениям чата. Числа — из
`runs/*/metrics.json`; там, где сводный документ `docs/` даёт несколько иные
значения после пересчёта, приоритет у `metrics.json` (различие отмечено).

---

## 0. Предыстория: почему понадобился posterior

До 3 декабря основным подходом был conditional VAE над полным тензором PSF
161×161 (`docs/04-psf-vae.md`). Итог ветки — «широкое гладкое гало»:

| прогон | NCC | OTF |
|---|---:|---:|
| `runs/psf_vae_rkd_100ep` (CNN VAE, meta_dim=10, 100 эп.) | 0.0238 | 3.4e-4 |
| `runs/psf_vae_adv_ncc` (adversarial + NCC + high-freq) | 0.0216 | 2.1e-4 |

Диагноз из `docs/handoff_new_chat.md`: латент коллапсирует (`mu std ≈ 0.07`,
KL ≈ 0.06), MSE/OTF доминируются центральным пиком, metadata даёт короткий
путь к средней огибающей. Не сработали FNO-decoder, DeepBlur, OTF-decoder,
U-Net, radial loss, deterministic latent, coefficient VAE (R² ≈ −47),
frequency BERT (переноса нет). PSF-only VAE остался незавершённым.

Отсюда — смена постановки: не «предсказать одну PSF», а смоделировать
**распределение** PSF, согласующихся с наблюдением.

---

## 1. 3 декабря — передача контекста

`docs/handoff_new_chat.md` (3 дек, 19:30): фиксирует данные, сплиты, код,
результаты и план. Ключевые факты для будущей формализации:

- PSF: `data/processed/psf_micro_grid_10k` (grid) и
  `data/processed/psf_micro_confocal_deabe_10k` (confocal, DeAbe) — разные наборы.
- `n_g = 1.515` — константа; `n_s` — 3 значения; `coeff_raw_osa` — не
  нормированные OSA-коэффициенты; активны моды 3..14.
- Сплит по `cell`, изображения из корпуса `image_corpus_256` (medical/natural).

---

## 2. 4 декабря, день — атлас разнообразия (кластеризация по влиянию)

`docs/psf-diversity.md` (4 дек, 18:49). Вопрос: какие PSF вообще есть,
чем они **функционально** отличаются, какие `N` самых разнообразных, кто
их соседи, какова структура многообразия.

Сделано:

1. **Метрика «разницы влияния»** выведена из MSE размытия одной картинки:
   `d²(i,j) = (1/N²) Σ_ω S_x(ω)·|H_i(ω) − H_j(ω)|²`, считается одним FFT
   на PSF. Валидация на реальных свёртках: Spearman 0.998, отношение
   предсказанного RMSE к фактическому 0.913.
2. **Атлас 10k**: FPS/k-center, 64 якоря покрывают множество с радиусом
   0.100 (у 64 случайных — 0.244), 16 якорей дают 0.181.
3. **Что определяет расстояние**: глобально — nuisance (режим 5.6%
   дисперсии, NA 0.9%, pixel 0.4%, z 0.4%), семейство аберраций — 0.005%.
   Внутри страты (z=0, widefield) within/between падает до 0.40–0.56.
4. **Хвосты и асимметрии**: 17.2% PSF с `r99>60 px` (widefield + высокий z),
   1.9% с `anisotropy<0.8` (confocal astigmatism); доля «своих» среди
   5 ближайших соседей — 57% в среднем, 91% при `anisotropy<0.8`.
5. **Почему image→PSF схлопывается**: ridge-probe на 3000 парах —
   metadata R²=0.536, картинка при неизвестной сцене 0.019, при
   фиксированной 0.9995, остаток после metadata 0.006.
6. **CLIP probe**: CLIP(blurred) R²=0.187 против 0.019 у ручных признаков;
   CLIP(clean) −0.023 (утечки нет); двухступенчатая схема metadata+CLIP 0.527.
7. **k-medoids** (типичные PSF) vs FPS (крайности): radius 0.161 vs 0.100,
   Gini ячеек 0.68 vs 0.97 — это разные задачи и разные атласы.

Наблюдения из этого шага стали фактами
[FACT-psf-functional-distance](facts/fact-psf-functional-distance.md),
[FACT-psf-dataset-grid](facts/fact-psf-dataset-grid.md),
[FACT-nuisance-dominance](facts/fact-nuisance-dominance.md),
[FACT-tails-vs-asymmetry](facts/fact-tails-vs-asymmetry.md),
[FACT-image-psf-information-gap](facts/fact-image-psf-information-gap.md).

---

## 3. 4 декабря, вечер — CLIP contrastive baseline

`docs/clip-psf-baseline.md` (4 дек, 22:19). Замороженный CLIP ViT-B/32 +
обучаемая MLP-голова, factorized InfoNCE (positive — та же PSF на другой
сцене, hard negative — другая PSF на той же сцене).

Результат K=16, 1500 сцен, 60 эпох:

| метрика | значение |
|---|---:|
| retrieval top-1 | 0.525 (raw CLIP 0.187, chance 0.0625) |
| linear probe `rms_rad` R² | 0.230 |
| linear probe `Strehl` R² | 0.240 |
| linear probe PSF-PCA16 R² | 0.354 |

Вывод: coarse scene-invariant PSF-признаки **извлекаемы**. Но PSF общие
для train/val (утечка), target дискретный (identification, не непрерывная
регрессия), нет калибровки/OOD — доказательством многообразия это не является.
См. [EXP-clip-contrastive-k16](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/experiments/EXP-clip-contrastive-k16/experiment.md).

---

## 4. 4 декабря, 22:51 — формализация posterior

`docs/psf-embedding-protocol.md` (4 дек, 22:51). Задача зафиксирована как
документ-цель:

```
q(z | y, m) = N(mu(y,m), Sigma(y,m)),   z = E(h)
```

Требования: непрерывность `z`, независимость от сцены, отказ от кодов вне
многообразия, обобщение на новые PSF (PSF-split). Target — PCA-128
центрированных PSF 64×64 (`evr=0.99999`); Zernike/rms/Strehl — только
метки для probe'ов. Сплиты: PSF-split, scene-split, group-split, leakage-check.
Протокол оценки — 8 тестов (retrieval, per-objective, probes, реконструкция,
интерполяция, OOD-rejection, калибровка, leakage) и acceptance criteria.
Нормальность — рабочая гипотеза о модели ошибки, проверяется калибровкой.

Задача: [TASK-psf-posterior](tasks/TASK-psf-posterior/task.md).
Гипотезы: [HYP-absolute-identifiable](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/hypothesis.md),
[HYP-encoder-bottleneck](tasks/TASK-psf-posterior/hypotheses/HYP-encoder-bottleneck/hypothesis.md),
[HYP-scene-nuisance](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/hypothesis.md),
[HYP-data-scaling](tasks/TASK-psf-posterior/hypotheses/HYP-data-scaling/hypothesis.md),
[HYP-calibration](tasks/TASK-psf-posterior/hypotheses/HYP-calibration/hypothesis.md).

---

## 5. 4–5 декабря, ночь — исследовательский цикл

### 5.1. Абсолютный continuous-прогон → отрицательный

`EXP-continuous-pca128`. PCA-128, PSF-пул 512 → 358/77/77, сцены
1500/300/300, K=16, CLIP+meta → mu/logvar, Gaussian NLL:

| метрика | значение |
|---|---:|
| best epoch | 1 |
| test NLL | 0.646 |
| test R² | **−0.039** |
| retrieval top-1 | 0.021 (chance 0.013) |
| coverage@90% | 0.4275 |
| OOD AUROC | 0.786 |
| reconstruction NCC | 0.899 |

Per-PC: PC0/PC3 предсказываются (Ridge R² 0.862/0.640), PC1/PC2/PC4 —
≤0. Ridge на тех же признаках даёт тот же паттерн → это **информационный
предел**, а не ёмкость модели. 16-d target тоже отрицательный (−0.062).
См. [EXP-continuous-pca128](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/experiments/EXP-continuous-pca128/experiment.md).

### 5.2. Смена энкодера → отрицательный

`EXP-encoder-comparison`: DINO ViT-S/14, custom low-level CNN, spectral CNN,
hybrid pixel+spectral. Все дают fine PC ≤0 (лучший — 0.04 у hybrid);
spectral/hybrid улучшают NLL/калибровку, но не тонкую форму.
См. [EXP-encoder-comparison](tasks/TASK-psf-posterior/hypotheses/HYP-encoder-bottleneck/experiments/EXP-encoder-comparison/experiment.md).

### 5.3. Relative с CLIP → отрицательный

`EXP-relative-clip`: 12k пар, shared MLP, NLL + MSE на разнице. rel R²
−0.028, PC0 0.600, PC1 −0.052, top-1 0.003. Вывод: CLIP выбрасывает
тонкую информацию; нужен low-level вход.
См. [EXP-relative-clip](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/experiments/EXP-relative-clip/experiment.md).

### 5.4. Relative на пикселях → положительный, с оговорками

`EXP-relative-pixel`:

- v1 (500 сцен, 8 пар, 96×96): rel PC1 0.186, PC2 0.145 — впервые
  положительные, но слабые.
- v2 (relative-only, fine×3, hard pairs): обучение нестабильно
  (best epoch 1), hard PC1 0.606 / random 0.543 — сигнал не selection effect.
- v3 (нормализованный loss `err/(||Δt||²+1e-2)`, mix 50/50, anchor 0.01):
  стабильно; rel PC1 0.867, PC2 0.876, total −0.0008.
- v4 (128×128, width 64): rel PC1 0.880, PC2 0.910, PC3–PC7 0.39–0.64,
  total −0.010 — текущий лучший.
- v5/v5b (1000/700 сцен): вынесены в
  [EXP-scaling-v5b](tasks/TASK-psf-posterior/hypotheses/HYP-data-scaling/experiments/EXP-scaling-v5b/experiment.md)
  — 1000 сцен OOM, 700 сопоставимы с v4, скачка нет.

См. [EXP-relative-pixel](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/experiments/EXP-relative-pixel/experiment.md).

### 5.5. Matched-pair контроль → подтверждает тонкий сигнал

`EXP-matched-pair`: 300 пар с одинаковыми objective/z/pinhole/PC0/PC3,
максимально разной тонкой частью. Для v4: rel PC1 0.944, PC2 0.943,
PC4 0.587, PC5 0.606. Тонкий сигнал **не объясняется coarse-конфаундингом**.
См. [EXP-matched-pair](tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/experiments/EXP-matched-pair/experiment.md).

### 5.6. Fisher/идентифицируемость → объясняет предел

`EXP-fisher-identifiability`: производные PSF по 12 Zernike-модам,
PCA-128, Fisher в code- и image-пространстве:

- code-space: effective rank 5.07, condition 84;
- image-space: effective rank 2.93, condition 2413;
- чувствительность есть у всех мод 3..14, максимум у 7/8 (coma).

Вывод: в image-space ~3 эффективные комбинации; relative/shared scene
повышает effective SNR. См. [EXP-fisher-identifiability](tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/experiments/EXP-fisher-identifiability/experiment.md)
и [FACT-fisher-rank](facts/fact-fisher-rank.md).

### 5.7. Data scaling → отрицательный

[EXP-scaling-v5b](tasks/TASK-psf-posterior/hypotheses/HYP-data-scaling/experiments/EXP-scaling-v5b/experiment.md):
500→700 сцен не даёт качественного скачка;
1000 сцен не влезают в 15 ГБ RAM (`train_relative_pixel.py` держит `imgs`
и копии пар). Урок: один тяжёлый процесс за раз, loader переписать на
выдачу пар батчами.

### 5.8. Калибровка → неубедительно

`EXP-calibration`: diagonal Gaussian `var_diff = exp(lv1)+exp(lv2)`:
joint coverage 0.674, NLL 0.806; per-PC первых 8 после per-PC scaling —
0.875–0.916. Post-hoc
per-PC scaling: marginal первые 8 ≈0.9, joint 0.6225. Full/low-rank
ковариация на 800 val: coverage 0.114/0.171, NLL 426.8 — оценка неустойчива.
См. [EXP-calibration](tasks/TASK-psf-posterior/hypotheses/HYP-calibration/experiments/EXP-calibration/experiment.md).

---

## 6. 5 декабря, 02:28 — сводка

`docs/psf-embedding-results.md`, `docs/psf-research-log.md`,
`docs/psf-morning-summary.md`. Зафиксировано: лучший результат — v4;
тонкая PSF частично извлекается в relative-постановке; Fisher объясняет
предел; калибровка joint не решена; data scaling не помогает; дальние PC
(8+) остаются широкими. В `psf-morning-summary.md` явно отмечено, что
прогоны шли **не через harness**, потому что `scripts/harness.py` падал
(`ModuleNotFoundError: No module named 'harness.cli'`), а формальная
регистрация — отдельная задача на утро.

---

## 7. Цикл в общем виде

```
наблюдение (атлас/Fisher/probe)
      │
      ▼
гипотеза (что и почему должно работать)
      │
      ▼
эксперимент (setup + per-PC метрики + контроль)
      │
      ▼
finding (что узнали, включая отрицательное)
      │
      ├──► новая гипотеза (следующий шаг)
      └──► факт (если вывод шире гипотезы)
```

Метрическая дисциплина, которая сложилась в этой работе:

- основная метрика — **per-PC R²**, а не total R² (total перевешивают
  дальние PC);
- обязательный контроль — matched-pair (coarse-конфаундинг) и Fisher
  (обусловленность);
- абсолютные числа — только из `runs/*/metrics.json`;
- отрицательный результат фиксируется так же подробно, как положительный.

---

## 8. Итоговая таблица гипотез

| гипотеза | статус | ключевое число |
|---|---|---|
| Абсолютный код PSF извлекается из одной картинки | опровергнута | test R² −0.039; PC1/PC2 ≤0 |
| Проблема в энкодере (CLIP/DINO/CNN/spectral) | опровергнута | fine PC ≤0 у всех 5 архитектур |
| Scene nuisance — главное препятствие; relative вытаскивает тонкое | подтверждена | rel PC1 0.880, PC2 0.910; matched 0.944/0.943 |
| Больше сцен (500→700/1000) даёт скачок | опровергнута | v5b ≈ v4; 1000 — OOM |
| Диагональная per-PC калибровка достаточна | неубедительно | joint coverage 0.674; full cov 0.114 |

---

## 9. Открытые вопросы

1. **Дальние PC (8+)** — не объяснены; это честная неопределённость или
   ошибка модели? Нужна проверка на согласованность posterior.
2. **Joint-калибровка 128-d** — flow / low-rank со сильной регуляризацией /
   больше калибровочных данных.
3. **Multi-image / phase diversity** — литература (arXiv:2006.01438,
   2210.00632, 2211.05242) говорит, что diversity делает wavefront
   идентифицируемым; relative — минимальная форма diversity.
4. **Zernike-target ablation** — сравнить PCA-128 с 12 Zernike-модами.
5. **Matched-pair training** — дотюнить v4 на парах с фиксированными
   coarse-параметрами, чтобы усилить PC4–PC7.
6. **PSF-only VAE** (gauge: может ли декодер вообще восстановить кольца)
   — остался незавершённым.
7. **Downstream deblurring** — PSNR/SSIM с предсказанным PSF; пока вне задачи.
8. **Утечка в CLIP baseline** (PSF общие для train/val) — нужен честный
   PSF-split для идентификационного baseline.

---

## 10. Ограничения этой записи

- Прогоны **не зарегистрированы в rkit**: `runs.jsonl`/`metrics.json` в
  узлах отсутствуют, числа взяты из `runs/<dir>/metrics.json` и `docs/`.
  Регистрация — следующий шаг (через `rkit run` для новых прогонов;
  исторические, вероятно, как `FACT`/отдельные заметки, а не как run-записи).
- Даты — по mtime файлов; порядок внутри ночи восстановлен по содержанию
  документов, а не по журналу запусков.
- `docs/` и `metrics.json` местами расходятся в третьем знаке (пересчёт
  после смены версии скрипта); приоритет — `metrics.json`.
- **Размер eval-набора:** в docs указано 300 тестовых сцен, в чекпоинтах
  v3/v4 `n_test_scenes=100`, v5b — 200. Числа в журнале — для сохранённых
  `metrics.json`; docs-числа — для 300-сценового пересчёта, артефакт которого
  не сохранён (различия на PC1–PC5 ≤0.01, на PC6 — до 0.06).
- Восстановление сделано по артефактам, а не по переписке чата; если в чате
  были решения, не оставившие следа в файлах, они здесь отсутствуют.
