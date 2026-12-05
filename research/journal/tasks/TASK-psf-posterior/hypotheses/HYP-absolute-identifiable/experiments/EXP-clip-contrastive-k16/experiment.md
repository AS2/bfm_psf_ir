---
id: EXP-clip-contrastive-k16
type: experiment
title: "CLIP + contrastive head: identification baseline"
hypothesis: HYP-absolute-identifiable
kind: sanity
status: done
created: 2026-12-04
git: null
config: null
also_tests: []
---

# EXP-clip-contrastive-k16

**Гипотеза:** [[HYP-absolute-identifiable]]

## Что проверяем

Может ли замороженный CLIP на размытой картинке + обучаемая голова выучить
scene-invariant признаки PSF. Sanity-check перед continuous-регрессией:
если не работает даже identification, continuous тем более не заработает.

## Установка

- PSF: `psf_micro_confocal_deabe_10k` (10k, confocal, DeAbe).
- Сцены: медицинский корпус, 1500 сцен (1200 train / 300 val).
- K=16 фиксированных PSF на сцену; `y = h_slot * x`.
- **Утечка:** PSF общие для train/val — это identification, а не обобщение.

## Методология

- Энкодер: CLIP ViT-B/32 (frozen), 512-d.
- Голова: MLP 512→512→128 (LayerNorm/GELU, L2-нормализация).
- Loss: factorized InfoNCE. Для якоря `(scene i, PSF p)`:
  positive — `(scene j, PSF p)`, hard negative — `(scene i, PSF q)`,
  easy negative — `(scene j, PSF q)`; `w_hard=3`, `τ=0.07`.
- 60 эпох, batch 128 сцен.

## Методология в наблюдениях и анализе

- Retrieval top-1/top-5 по слотам PSF; сравнение с сырым CLIP и chance.
- Per-objective retrieval — проверка, что различается аберрация, а не только
  масштаб objective.
- Линейные probe'ы на `rms_rad`, `Strehl`, `PSF-PCA16` — содержит ли
  эмбеддинг физику.
- t-SNE — визуальная проверка кластеров по PSF и перемешивания сцен.
- Отдельно фиксируется ограничение: PSF общие для train/val, поэтому
  метрика измеряет identification, а не обобщение.

## Результаты

| метрика | head | raw CLIP | chance |
|---|---:|---:|---:|
| retrieval top-1 | **0.525** | 0.187 | 0.0625 |
| within-slot cosine | 0.587 | — | — |
| across-slot cosine | −0.028 | — | — |
| linear probe `rms_rad` R² | 0.230 | 0.213 | 0 |
| linear probe `Strehl` R² | 0.240 | 0.221 | 0 |
| linear probe PSF-PCA16 R² | 0.354 | 0.352 | 0 |

Per-objective retrieval (objectives с ≥2 слотами): air_10x 0.753,
glycerol_63x 0.867, oil_100x 0.847, oil_60x 0.740, water_40x 0.728
(chance 0.33–0.50).

## Finding

Coarse scene-invariant PSF-признаки извлекаемы: top-1 в 2.8× выше сырого
CLIP и в 8.4× выше chance. Но это identification с утечкой PSF, дискретным
target и без калибровки/OOD — сигнал в картинке есть, но многообразие
не доказано. Нужен continuous-протокол с PSF-split.

## Ссылки

- `runs/clip_contrastive_deabe_k16/metrics.json`, `eval.json`
- `docs/clip-psf-baseline.md` §6
- `scripts/build_clip_pairs.py`, `scripts/train_clip_contrastive.py`,
  `scripts/eval_clip_head.py`
