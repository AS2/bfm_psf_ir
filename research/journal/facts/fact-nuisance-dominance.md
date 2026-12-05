# FACT-nuisance-dominance — глобально расстояние между PSF задают nuisance-факторы, а не тип аберрации

**Источник:** `docs/psf-diversity.md` §5.2–5.3, §5.5;
`scripts/psf_diversity.py` (drivers, graph).
**Уверенность:** high.

## Факт

Разложение дисперсии парных расстояний (η², 300k пар, MSE-метрика, 10k PSF):

| фактор | η² |
|---|---:|
| imaging_mode (confocal/widefield) | **0.056** |
| NA (|Δ|) | 0.0094 |
| pixel_nm (|Δ|) | 0.0042 |
| z_um (|Δ|) | 0.0040 |
| objective (same/diff) | 0.0037 |
| depth_bin | 0.0011 |
| rms_rad (|Δ|) | 0.0009 |
| **grid_family** | **0.00005** |

Средние расстояния: same/different family 0.243/0.247 (−1.5%);
same/different mode 0.208/0.285 (−27%); same/different objective
0.216/0.249 (−13%).

Причина: 80% данных имеют `z>0`; defocus от глубины и смена objective
меняют PSF сильнее, чем мягкая аберрация с `rms≈0.14`.

**Внутри страты** картина меняется. Для `z=0`, widefield, внутри каждого
objective отношение within/between по family:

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

## Где использовался

- [HYP-scene-nuisance](../tasks/TASK-psf-posterior/hypotheses/HYP-scene-nuisance/hypothesis.md) — nuisance как
  главный источник ошибки; необходимость стратификации/relative.
- [TASK-psf-posterior](../tasks/TASK-psf-posterior/task.md) — требование стратифицированной
  оценки (objective × z-bin × mode), а не глобального MSE.
