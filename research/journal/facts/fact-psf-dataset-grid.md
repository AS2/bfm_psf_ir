---
id: FACT-psf-dataset-grid
type: fact
title: "Устройство 10k-датасета PSF"
source_type: script
confidence: high
status: active
created: 2026-12-04
evidence: ["data/processed/psf_micro_grid_10k/metadata.parquet", "docs/psf-diversity.md", "docs/handoff_new_chat.md"]
---

# FACT-psf-dataset-grid

## Факт - короткая формулировка

`psf_micro_grid_10k` — сбалансированный grid из 10 000 PSF: 10 objectives × 8 семейств × 5 severity × 5 depth bins × 5 повторов.

## Факт - полная формулировка

Основной датасет `psf_micro_grid_10k` — grid-дизайн
`10 objectives × 8 families × 5 severities × 5 depth bins × 5 повторов`
= 10 000 PSF, 161×161, PSF нормированы (сумма 1).

Состав (проверено по `metadata.parquet`):

- 50% confocal / 50% widefield (5000/5000); 70% полихроматические
  (7000); 80% с `z > 0`.
- `n_g = 1.515` — константа во всех 10k (как unknown не выучивается).
- `n_s ∈ {1.33, 1.45, 1.47}`; `t_g` 160–180 µm; `z` 0–48.3 µm
  (mean 9.8); `sample_thickness` 5–50 µm.
- Радиус Эйри 2.44–4.88 px (медиана 3.25); pixel factor 0.5–1.0 от `λ/(4NA)`.
- Аберрации мягкие: `rms_rad` 0–0.397 (mean 0.141), `strehl_zernike`
  0.854–1.0 (mean 0.970); семейства: `none`, `defocus`, `astigmatism`,
  `coma`, `trefoil`, `spherical`, `mixed_low`, `mixed_all` (по 1250).
- `coeff_raw_osa` — сырые OSA-коэффициенты (max polynomial = 1), активны
  моды 3..14; severity 0.25–1.25 от границ DeAbe.

Отдельный набор `psf_micro_confocal_deabe_10k` (confocal, DeAbe) — 10 000 PSF
161×161, `rms_rad` 0.19–1.15, Strehl 0.27–0.97; использовался в
embedding-экспериментах. Это другой датасет: не смешивать числа.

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
print(len(m))
print(m.imaging_mode.value_counts().to_dict())
print("z>0:", float((m.z_um > 0).mean()))
print("n_g:", sorted(m.n_g.unique()))
print("n_s:", sorted(m.n_s.dropna().unique()))
print("rms:", m.rms_rad.min(), m.rms_rad.mean(), m.rms_rad.max())
print("strehl:", m.strehl_zernike.min(), m.strehl_zernike.mean(), m.strehl_zernike.max())
PY
```
