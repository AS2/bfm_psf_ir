# VALIDATION — сверка журнала с артефактами

Документ для проверки реконструкции: что подтверждено артефактами, что
взято только из прозы, где источники расходятся и что исправлено.

## Уровни достоверности

- **A** — сохранённый артефакт: `runs/*/metrics.json`, `args` в `best.pt`,
  probe-JSON, `metadata.parquet`. Проверяется командой.
- **B** — только `docs/*.md` (пересчёт или ручная запись, артефакт не сохранён).
- **C** — производный вывод: вердикт, интерпретация, сводка.

## Что проверено

| группа | источник | уровень |
|---|---|---|
| relative pixel v1, v2 | `runs/relative_pixel_deabe`, `_v2` metrics | A (v2 random-пары — B) |
| relative pixel v3, v4, v5b | `metrics.json` + `args` в `best.pt` | A |
| matched-pair | `runs/matched_pair_v4/metrics.json` | A |
| continuous PCA-128, 16-d | `runs/psf_embedding_deabe*` metrics | A |
| per-PC R² и Ridge (continuous) | `docs/psf-embedding-results.md` | B |
| CLIP k16 | `runs/clip_contrastive_deabe_k16/{metrics,eval}.json` | A |
| DINO | `docs/psf-embedding-results.md` (оценки не сохранены) | B |
| custom/spectral/hybrid | `per_pc_r2` в metrics | A |
| Fisher | `runs/fisher_identifiability/metrics.json` | A |
| калибровка (joint, full, low-rank) | `calibration_cov.json`, `calibration_posthoc.json` | A |
| калибровка per-PC «модели» | docs (0.88–1.00) | B |
| diversity: метрика, η², граф, FPS, редкость | `.scratch/psf_diversity/*.json` | A |
| diversity: хвосты (1718/1379/187), k-medoids radius | docs | B |
| датасет: состав, `n_g`, `n_s`, z, rms, Strehl | `metadata.parquet` | A |

Проверка датасета (выполнена):

```
imaging_mode: widefield 5000 / confocal 5000
polychromatic: True 7000 / False 3000
n_g: 1.515 (10000)
n_s: 1.33 / 1.45 / 1.47
z_um: 0 … 48.287, доля z>0 = 0.80
rms_rad: 0 … 0.397 (mean 0.141)
strehl_zernike: 0.854 … 1.0 (mean 0.970)
t_g_nm: 160000 … 179998
```

## Найденные расхождения

### D1. Размер eval-набора: docs 300 сцен vs чекпоинты 100/200

В `best.pt` сохранены аргументы обучения:

| прогон | `n_test_scenes` |
|---|---:|
| v3 | 100 |
| v4 | 100 |
| v5b | 200 |

`metrics.json` этих прогонов посчитан на этом наборе. В `docs/` указано
«300 тестовых сцен» — это отдельный пересчёт, артефакт которого не сохранён.
Отсюда небольшие расхождения чисел.

| PC | v4 metrics (100) | v4 docs (300) | Δ |
|---|---:|---:|---:|
| PC0 | 0.856 | 0.851 | −0.005 |
| PC1 | 0.880 | 0.888 | +0.008 |
| PC2 | 0.910 | 0.916 | +0.006 |
| PC3 | 0.595 | 0.589 | −0.006 |
| PC4 | 0.640 | 0.654 | +0.014 |
| PC5 | 0.523 | 0.514 | −0.009 |
| PC6 | 0.412 | 0.354 | **−0.058** |
| PC7 | 0.391 | 0.400 | +0.009 |

Аналогично v3 (PC1 0.867 vs 0.874, PC4 0.410 vs 0.438, PC6 0.459 vs 0.425)
и v5b (PC3 0.536 vs 0.539, PC4 0.581 vs 0.592, PC7 0.366 vs 0.355).
**В журнале — значения `metrics.json`, подписи исправлены на 100/200 сцен.**

### D2. k-medoids radius: docs 0.161 vs артефакт 0.189

`stats_kernel_mse_all.json` даёт `kmedoid_radius = 0.1893`; в docs — 0.161.
FPS-радиус совпадает (0.100), случайные якоря — 0.244. Разница, вероятно,
из-за другого прогона k-medoids; в журнале это число пока не используется.

### D3. Калибровка per-PC: 0.88–1.00 (модель) vs 0.875–0.916 (post-hoc)

`calibration_posthoc.json` содержит `coverage_pc_first8` =
0.905, 0.875, 0.882, 0.876, 0.911, 0.904, 0.916, 0.893 — это **после**
per-PC scaling. Для модели docs дают 0.88–1.00. **Исправлено:** в журнале
диапазон 0.875–0.916 подписан как post-hoc.

### D4. Fisher: «PC6 низкая» в docs vs PC5 = 0.50 в metrics

`runs/fisher_identifiability/metrics.json`, `sens_pc_top16`:
PC0 1.74, PC1 3.44, PC2 4.04, PC3 2.01, PC4 1.83, **PC5 0.50**, PC6 4.48.
**Исправлено:** журнал использует PC5 (0.50), не PC6.

### D5. Пороги per-PC в задаче

«≥0.5 для PC1/PC2» — целевой ориентир из результатов relative-серии, а не
acceptance criteria протокола. **Исправлено:** в `task.md` помечено как
целевое.

### D6. matched-pair PC3 rel −0.729 — не ошибка

PC3 в matched-парах специально почти одинаков; малая дисперсия знаменателя
делает R² шумным. abs R² на PC3 = 0.481. Это записано в FINDING.

## Что нельзя проверить

- История val NLL (0.49 → 9.27) — не сохранена, только docs.
- 300-сценовый eval — артефакт не сохранён.
- DINO-таблица — признаки есть (`.scratch/dino_pairs`), оценки не сохранены.
- Даты — только по mtime файлов.
- ClearML task id — не создавались.

## Как перепроверить независимо

```bash
# аргументы прогонов (n_test_scenes, size, seed, loss-флаги)
.venv/bin/python - <<'PY'
import torch
for p in ["runs/relative_pixel_v3/best.pt", "runs/relative_pixel_v4/best.pt",
          "runs/relative_pixel_v5b/best.pt"]:
    a = torch.load(p, map_location="cpu", weights_only=False)["args"]
    print(p, {k: a[k] for k in ["n_test_scenes", "size", "seed", "epochs"]})
PY

# метрики прогона
python3 -c "import json; d=json.load(open('runs/relative_pixel_v4/metrics.json')); print(d['rel_per_pc'][:8])"

# probe-числа
python3 -c "import json; print(json.load(open('.scratch/psf_diversity/inverse_probe.json')))"

# датасет
.venv/bin/python - <<'PY'
import pandas as pd
m = pd.read_parquet("data/processed/psf_micro_grid_10k/metadata.parquet")
print(len(m), m.imaging_mode.value_counts().to_dict(), m.n_g.unique())
PY
```

## Итог

Ключевые вердикты (H1/H2 refuted, H3 supported, H4 refuted, H5 inconclusive)
опираются на артефакты уровня A. Расхождения D1–D5 носят характер
пересчёта/подписи и зафиксированы; D2 — единственное неиспользуемое
расхождение. Реконструкция считается проверяемой, кроме пунктов из
«Что нельзя проверить».
