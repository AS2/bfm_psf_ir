---
id: EXP-encoder-comparison
type: experiment
title: "Сравнение энкодеров при одном протоколе"
hypothesis: HYP-encoder-bottleneck
kind: study
status: done
created: 2026-12-05
git: null
config: null
also_tests: []
---

# EXP-encoder-comparison

**Гипотеза:** [[HYP-encoder-bottleneck]]

## Что проверяем

Является ли CLIP узким местом: дадут ли low-level/spectral энкодеры
положительные тонкие PC при том же target и split.

## Установка

Один протокол (PSF-split, scene-split, PCA-128 target, NLL), меняется энкодер:

- DINO ViT-S/14 — Ridge-проба на парах 4k/1k.
- Custom low-level CNN — 96×96, NLL + SupCon, 4k/800/1k.
- Spectral CNN — log-spectrum + OTF residual, 128×128, w48 d4.
- Hybrid pixel+spectral — w48 d4.

## Методология

- Единый target PCA-128 и единые сплиты; меняется только энкодер.
- Для каждого варианта — Gaussian NLL и та же голова `mu, logvar`.
- Ridge на DINO/CLIP — нижняя граница линейной извлекаемости.

## Методология в наблюдениях и анализе

- Per-PC R² — есть ли тонкие компоненты.
- NLL и coverage@90% — калибровка и качество распределения.
- Retrieval top-1 — выравнивается ли `mu` с истинным кодом.
- Сравнение PC0/PC3 — не деградировал ли крупный масштаб.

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

Все пять вариантов учат крупный масштаб/NA (PC0/PC3) и проваливают тонкую
форму. Spectral/hybrid улучшают NLL и калибровку, но не тонкие PC; hybrid
теряет retrieval (top-1 0.0); DINO хуже CLIP даже на крупных компонентах;
custom CNN калиброван лучше (coverage 0.674), но PC0 хуже (0.30 против 0.86).
Это не выбор энкодера, а информационный предел одной картинки с неизвестной
сценой.

## Ссылки

- `runs/custom_encoder_deabe/metrics.json`
- `runs/spectral_encoder_w48_d4/metrics.json`
- `runs/hybrid_encoder_w48_d4/metrics.json`
- `docs/psf-embedding-results.md` §8
- `scripts/train_custom_encoder.py`, `scripts/train_spectral_encoder.py`,
  `scripts/build_dino_features.py`
