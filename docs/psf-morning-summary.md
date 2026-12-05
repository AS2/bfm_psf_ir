# PSF relative research — morning summary

Ночь 2026-12-05. Цель: цикл «эксперимент → наблюдение → гипотеза → новый
эксперимент» вокруг relative-представления PSF.

## Главный результат

**Тонкая PSF частично извлекается в relative-постановке** (одна сцена, две
PSF). Лучшая модель — **v4**: 128×128, width 64, normalized relative loss +
absolute anchor 0.01, mix hard/easy 50/50, fine weight 2.0.

Eval на 300 held-out сценах, random-пары (главная метрика):

| PC | rel R² | abs R² |
|---|---:|---:|
| PC0 | 0.851 | 0.773 |
| PC1 | **0.888** | **0.876** |
| PC2 | **0.916** | **0.887** |
| PC3 | 0.589 | 0.564 |
| PC4 | 0.654 | 0.634 |
| PC5 | 0.514 | 0.511 |
| PC6 | 0.354 | 0.357 |
| PC7 | 0.400 | 0.335 |
| total rel | −0.012 | — |

Hard-пары: PC3 0.713, PC4 0.751, PC5 0.695, PC6 0.474, PC7 0.622.

## Ключевые проверки

### Matched-pair test (v4)

300 пар PSF с одинаковыми objective/z/pinhole/PC0/PC3, но максимально разной
тонкой частью; 2 медицинские сцены на пару.

| PC | rel R² | abs R² |
|---|---:|---:|
| PC1 | **0.944** | **0.907** |
| PC2 | **0.943** | **0.912** |
| PC4 | 0.587 | 0.530 |
| PC5 | 0.606 | 0.573 |
| PC6 | 0.515 | 0.433 |

Тонкий сигнал **не объясняется coarse-конфаундингом**.

### Fisher / Zernike identifiability

Reference water_60x, z=0, confocal, pinhole 0.756 AU; случайная ненулевая
аберрация; ±δ по 12 Zernike-модам.

- code-space effective rank ≈ **5.1**, condition ≈ 84;
- image-space effective rank ≈ **2.9**, condition ≈ **2413**;
- per-mode sensitivity: все моды дают вклад, максимум у 7/8 (coma).

Вывод: тонкие моды **плохо обусловлены**; relative/shared scene повышает
effective SNR и позволяет вытащить PC1/PC2.

### Калибровка

- `var_diff = exp(lv1)+exp(lv2)`: joint coverage@90% = **0.674**, NLL 0.806.
- per-PC coverage первых 8 PC ≈ **0.88–0.92**.
- Post-hoc per-PC scaling: marginal первые 8 ≈0.9, joint 0.62.
- Full/low-rank covariance на 800 val-сэмплах **неустойчива** (coverage
  0.11–0.17, NLL 427): 800 сэмплов мало для 128-d.

Вывод: маргинальная per-PC гауссиана для ранних PC адекватна; joint 128-d
нужен flow / структурированная ковариация / больше калибровочных данных.

## Отрицательные результаты

- Absolute continuous CLIP→PCA128: R² −0.039, fine PC ≤0.
- DINO: хуже CLIP на coarse, fine ≤0.
- Spectral CNN / hybrid pixel+spectral: лучше NLL/калибровка, fine ≤0.
- Full covariance: неустойчива на малом val.
- v5 (1000 сцен, 128×128): **OOM/SIGKILL**; безопасный v5b (700 сцен,
  128×128, width 64) завершён: rel PC1 0.898, PC2 0.912, PC3 0.539,
  PC4 0.592, PC5 0.454; total −0.003. Сопоставимо с v4, без скачка от
  +200 сцен.

## Гипотезы / следующие шаги

1. **Data scaling 500→700** — скачка нет; v4 и v5b сопоставимы. Дальше
   имеет смысл не просто больше сцен, а больше **разных PSF**/diversity.
2. **Difference uncertainty head**: logvar на Δ + NLL; затем low-rank
   covariance/flow для joint-калибровки.
3. **Multi-image / phase diversity**: литература (arXiv:2006.01438,
   2210.00632, 2211.05242) показывает, что diversity делает wavefront
   идентифицируемым; это следующий уровень после relative.
4. **Matched-pair training/fine-tune**: усилить PC4–PC7.
5. **Zernike target ablation**: сравнить PCA-128 с 12 Zernike-модами.
6. **Архитектура**: v4 (128/width64) — текущий лучший; hybrid relative —
   если понадобится.

## Провенанс

Ночные прогоны выполнены напрямую exploratory-скриптами
(`train_relative_pixel.py` и др.), не через harness: `scripts/harness.py`
падает с `ModuleNotFoundError: No module named 'harness.cli'`. Формальная
регистрация task/hypothesis/experiment в harness/ClearML — отдельная задача
на утро.

## Файлы

- [research log](psf-research-log.md)
- [results](psf-embedding-results.md)
- `runs/relative_pixel_v3/`, `runs/relative_pixel_v4/`, `runs/relative_pixel_v5b/`
- `runs/matched_pair_v4/`, `runs/fisher_identifiability/`
- `scripts/train_relative_pixel.py`, `scripts/matched_pair_test.py`,
  `scripts/fisher_identifiability.py`
