# EXP-encoder-comparison — сравнение энкодеров при одном протоколе

**Гипотеза:** [HYP-encoder-bottleneck](../hypotheses/hyp-encoder-bottleneck.md)
**Тип:** study
**Статус:** выполнен (исторический; в rkit не зарегистрирован)
**Дата:** 2026-12-05, ночь

## Что проверяем

Является ли CLIP узким местом: дадут ли low-level/spectral энкодеры
положительные тонкие PC при том же target и split.

## Установка

Один протокол (PSF-split, scene-split, PCA-128 target, NLL), меняется энкодер:

- **DINO ViT-S/14** — Ridge-проба на тех же парах 4k/1k.
- **Custom low-level CNN** — 96×96, NLL + SupCon, 4k/800/1k.
- **Spectral CNN** — log-spectrum + OTF residual, 128×128, w48 d4.
- **Hybrid pixel+spectral** — w48 d4.

## Результаты

| модель | test NLL | test R² | PC0 | PC3 | тонкие PC1–16 | top-1 | coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| spectral w48 d4 | 0.393 | −0.022 | 0.197 | −0.002 | ≤0 | 0.033 | 0.687 |
| hybrid pixel+spectral | **0.354** | −0.019 | 0.296 | 0.141 | ≤0.04 | 0.000 | 0.673 |
| custom pixel CNN | 0.366 | −0.020 | 0.301 | 0.096 | ≤0 | 0.031 | 0.674 |

Ridge по DINO/CLIP (PC0 / PC3 / mean fine PC1–16):

| features | PC0 | PC3 | fine mean |
|---|---:|---:|---:|
| CLIP | 0.793 | 0.525 | 0.027 |
| DINO | 0.404 | 0.317 | 0.006 |
| CLIP + meta | 0.841 | 0.573 | 0.014 |
| DINO + meta | 0.605 | 0.364 | −0.013 |

## Finding

Все пять вариантов (CLIP, DINO, custom CNN, spectral, hybrid) учат крупный
масштаб/NA (PC0/PC3) и проваливают тонкую форму. Spectral/hybrid улучшают
NLL и калибровку, но не тонкие PC; hybrid теряет retrieval (top-1 0.0) —
`mu` не выравнивается с истинным кодом. DINO хуже CLIP даже на крупных
компонентах. Custom CNN калиброван лучше (coverage 0.674 vs 0.43), но PC0
хуже (0.30 vs 0.86). Вывод: это не выбор энкодера, а информационный предел
одной картинки с неизвестной сценой.

## Провенанс

- `runs/custom_encoder_deabe/metrics.json`;
  `runs/spectral_encoder_w48_d4/metrics.json`;
  `runs/hybrid_encoder_w48_d4/metrics.json`.
- `docs/psf-embedding-results.md` §8.
- Скрипты: `scripts/train_custom_encoder.py`, `scripts/train_spectral_encoder.py`,
  `scripts/build_dino_features.py`.
