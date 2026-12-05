# EXP-clip-contrastive-k16 — CLIP + contrastive head: identification baseline

**Гипотеза:** [HYP-absolute-identifiable](../hypotheses/hyp-absolute-identifiable.md)
**Тип:** sanity (identification, не continuous)
**Статус:** выполнен (исторический; в rkit не зарегистрирован)
**Дата:** 2026-12-04, ~22:19

## Что проверяем

Может ли замороженный CLIP на размытой картинке + обучаемая голова выучить
scene-invariant признаки PSF. Это sanity-check перед continuous-регрессией:
если не работает даже identification, continuous тем более не заработает.

## Установка

- PSF: `psf_micro_confocal_deabe_10k` (10k, confocal, DeAbe).
- Сцены: медицинский корпус, 1500 сцен (1200 train / 300 val).
- K=16 фиксированных PSF на сцену; `y = h_slot * x`.
- Модель: CLIP ViT-B/32 (frozen) → MLP 512→512→128 (LayerNorm/GELU, L2).
- Loss: factorized InfoNCE; positive — та же PSF на другой сцене, hard
  negative — другая PSF на той же сцене; `w_hard=3`, `τ=0.07`; 60 эпох.
- **Утечка:** PSF общие для train/val — это identification, а не обобщение.

## Результаты

| метрика | head | raw CLIP | chance |
|---|---:|---:|---:|
| retrieval top-1 | **0.525** | 0.187 | 0.0625 |
| within-slot cosine | 0.587 | — | — |
| across-slot cosine | −0.028 | — | — |
| linear probe `rms_rad` R² | 0.230 | 0.213 | 0 |
| linear probe `Strehl` R² | 0.240 | 0.221 | 0 |
| linear probe PSF-PCA16 R² | 0.354 | 0.352 | 0 |

Per-objective retrieval (objectives с ≥2 слотами): air_10x 0.753, glycerol_63x
0.867, oil_100x 0.847, oil_60x 0.740, water_40x 0.728 (chance 0.33–0.50).

## Finding

Coarse scene-invariant PSF-признаки **извлекаемы**: top-1 в 2.8× выше сырого
CLIP и в 8.4× выше chance. Но: (1) PSF общие для train/val — утечка,
(2) дискретный target — нет непрерывности, (3) нет реконструкции/OOD/калибровки.
Это доказывает, что сигнал о PSF в картинке есть, но не доказывает
многообразие; нужен continuous-протокол.

## Провенанс

- `runs/clip_contrastive_deabe_k16/metrics.json`, `eval.json`.
- `docs/clip-psf-baseline.md` §6.
- Скрипты: `scripts/build_clip_pairs.py`, `scripts/train_clip_contrastive.py`,
  `scripts/eval_clip_head.py`.
