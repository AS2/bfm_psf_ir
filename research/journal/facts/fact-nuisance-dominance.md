---
id: FACT-nuisance-dominance
type: fact
title: "Глобально расстояние между PSF задают nuisance-факторы, а не тип аберрации"
source_type: script
confidence: high
status: active
created: 2026-12-04
evidence: [".scratch/psf_diversity/drivers_kernel_mse_all.json", ".scratch/psf_diversity/drivers_wf_depth0_grad.json", "docs/psf-diversity.md"]
---

# FACT-nuisance-dominance

## Факт - короткая формулировка

Глобально расстояние между PSF задают режим, масштаб и z; семейство аберраций объясняет лишь 0.005% дисперсии.

## Факт - полная формулировка

Разложение дисперсии парных расстояний (η², ~300k пар, MSE-метрика, 10k PSF,
`.scratch/psf_diversity/drivers_kernel_mse_all.json`):

| фактор | η² |
|---|---:|
| imaging_mode (confocal/widefield) | **0.0562** |
| NA (|Δ|) | 0.0094 |
| pixel_nm (|Δ|) | 0.0042 |
| z_um (|Δ|) | 0.0040 |
| objective (same/diff) | 0.0037 |
| depth_bin | 0.0011 |
| rms_rad (|Δ|) | 0.0009 |
| **grid_family** | **0.000053** |

Средние расстояния: same/different family 0.243/0.247 (−1.5%);
same/different mode 0.207/0.285 (−27%); same/different objective
0.216/0.249 (−13%).

Причина: 80% данных имеют `z>0`; defocus от глубины и смена objective
меняют PSF сильнее, чем мягкая аберрация с `rms≈0.14`.

**Внутри страты** картина меняется. Для `z=0`, widefield, отношение
within/between по family:

| objective | within/between |
|---|---:|
| air_10x | 0.498 |
| air_20x | 0.477 |
| air_40x | 0.447 |
| glycerol_63x | 0.501 |
| oil_100x | 0.490 |
| oil_40x | 0.428 |
| oil_60x | 0.532 |
| silicone_63x | 0.561 |
| water_40x | 0.505 |
| water_60x | **0.395** |

Пример: `water_60x`, z=0, widefield, 91 PSF, 12 FPS-якорей: покрытие 0.059
против 0.161 у случайных 12; ближайшие соседи якорей — в основном того же
семейства.

kNN-граф (k=15) на 10k: одна компонента, 22 сообщества, modularity 0.863;
AMI сообществ с режимом 0.376, с семейством 0.199, с objective 0.100.

## Условия применимости

- Глобальные выводы — для grid-дизайна с 80% `z>0` и мягкими аберрациями.
- Для стратифицированного анализа нужна фиксация objective/z/mode.

## Как проверить

```bash
.venv/bin/python scripts/psf_diversity.py drivers \
  --psf-dir data/processed/psf_micro_grid_10k --metric mse
```
