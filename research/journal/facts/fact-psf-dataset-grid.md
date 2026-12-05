# FACT-psf-dataset-grid — устройство 10k-датасета PSF

**Источник:** `docs/psf-diversity.md` §4; `docs/handoff_new_chat.md`;
`data/processed/psf_micro_grid_10k/metadata.parquet`;
`data/processed/psf_micro_confocal_deabe_10k/metadata.parquet`.
**Уверенность:** high.

## Факт

Основной датасет `psf_micro_grid_10k` — сбалансированный grid-дизайн
`10 objectives × 8 families × 5 severities × 5 depth bins × 5 повторов`
= 10 000 PSF, 161×161, PSF нормированы (сумма 1).

Состав:

- 50% confocal / 50% widefield; 70% полихроматические; 80% с `z > 0`.
- `n_g = 1.515` — константа во всех 10k (как unknown не выучивается).
- `n_s ∈ {1.33, 1.45, 1.47}`; `t_g` 160–180 µm; `z` 0–48 µm;
  `sample_thickness` 5–50 µm.
- Радиус Эйри 2.44–4.88 px (медиана 3.25); pixel factor 0.5–1.0 от `λ/(4NA)`.
- Аберрации мягкие: `rms_rad` 0–0.40 (среднее 0.14), Strehl 0.854–1.0
  (среднее 0.970); семейства: `none`, `defocus`, `astigmatism`, `coma`,
  `trefoil`, `spherical`, `mixed_low`, `mixed_all`.
- `coeff_raw_osa` — сырые OSA-коэффициенты (max polynomial = 1), активны
  моды 3..14; severity 0.25–1.25 от границ DeAbe.

Отдельный набор `psf_micro_confocal_deabe_10k` (confocal, DeAbe) — 10 000 PSF
161×161, `rms_rad` 0.19–1.15, Strehl 0.27–0.97; использовался в
embedding-экспериментах. Это **другой** датасет: не смешивать числа.

## Условия применимости

- Синтетические PSF (Gibson–Lanni + Zernike), grid-дизайн; выводы о
  «разнообразии» относятся к этому дизайну.
- `n_g` константа → в моделях unknown-параметров его нельзя включать
  без новых данных.

## Как проверить

```bash
.venv/bin/python - <<'PY'
import pandas as pd
m = pd.read_parquet("data/processed/psf_micro_grid_10k/metadata.parquet")
print(m[["n_g","n_s","t_g_nm","z_um","imaging_mode"]].describe(include="all"))
PY
```

## Где использовался

- [FACT-nuisance-dominance](fact-nuisance-dominance.md) — разложение дисперсии.
- [FACT-tails-vs-asymmetry](fact-tails-vs-asymmetry.md) — популяции хвостов.
- [HYP-absolute-identifiable](../tasks/TASK-psf-posterior/hypotheses/HYP-absolute-identifiable/hypothesis.md) —
  почему metadata даёт короткий путь.
