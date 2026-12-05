# CLIP + contrastive head: DL baseline for PSF from a blurred image

Цель: замороженный CLIP на размытой картинке + обучаемая нелинейная голова,
обученная **factorized contrastive loss**. Без VAE. Голова выдаёт
PSF-дискриминативный эмбеддинг; его можно использовать для retrieval,
линейных probe'ов и позже — как вход в VAE/диффузию.

## 1. Данные

- **PSF**: `data/processed/psf_micro_confocal_deabe_10k`
  — 10 000 конфокальных PSF, 161×161, DeAbe prior:
  `|c_Z|≤0.5`, `|c_Z|≤1.5` для `Z=4,12`, `Z≤14`, все 10 objectives.
  `rms_rad 0.19–1.15`, Strehl 0.27–0.97.
- **Сцены**: только медицинский корпус (`domain="medical"`, 100k изображений).
- **Пары**: `K=16` фиксированных PSF на сцену; для каждой сцены
  `y = h_slot * x`. Кэш CLIP-признаков: `1500 сцен × 16 = 24 000` строк.

![PSF preview](assets/clip_baseline/psf_confocal_deabe_preview.png)

## 2. Архитектура

```
y = h*x ──► CLIP ViT-B/32 (frozen) ──► f (512)
                                        │
                                  H: MLP 512→512→128 (LayerNorm/GELU, L2)
                                        │
                                     z (128)
```

## 3. Лосс: factorized InfoNCE

Батч: `B` сцен × `K` PSF. Для якоря `(scene i, PSF p)`:

- **positive**: `(scene j, PSF p)`, `j ≠ i` — та же PSF, другая сцена;
- **hard negative**: `(scene i, PSF q)`, `q ≠ p` — та же сцена, другая PSF;
- **easy negative**: `(scene j, PSF q)`.

```
L = −log  Σ_pos exp(sim(z_i,z_pos)/τ)
          ─────────────────────────────────────────────
          Σ_pos exp(...) + w_hard·Σ_hard exp(...) + Σ_easy exp(...)
```

`w_hard=3`, `τ=0.07`. Hard negative критичен: без него голова выучит сцену,
а не PSF.

## 4. Код

- [`scripts/build_clip_pairs.py`](../scripts/build_clip_pairs.py) — кэш
  CLIP-признаков для `(scene × PSF)`; только медицинские сцены.
- [`scripts/train_clip_contrastive.py`](../scripts/train_clip_contrastive.py)
  — обучение головы, retrieval, t-SNE.
- [`scripts/eval_clip_head.py`](../scripts/eval_clip_head.py) — per-objective
  retrieval + линейные probe'ы на `rms_rad`, `Strehl`, PCA PSF.

## 5. Smoke-результат

`120 сцен × 4 PSF`, 20 эпох:

| метрика | значение |
|---|---:|
| retrieval top-1 | **0.615** |
| chance (K=4) | 0.25 |
| within-slot cosine | 0.842 |
| across-slot cosine | 0.450 |

![t-SNE smoke](assets/clip_baseline/tsne_smoke_k4.png)

t-SNE: 4 кластера по PSF; внутри каждого — разные сцены. Голова учит
scene-invariant PSF-признаки.

Smoke-eval (тот же 120×4, `eval_clip_head.py`):

| метрика | значение |
|---|---:|
| overall top-1 | 0.615 (chance 0.25) |
| per-objective `oil_60x` (3 слота) | 0.639 (chance 0.333) |
| linear probe `rms_rad` R² | 0.30 |
| linear probe `Strehl` R² | 0.30 |
| linear probe PSF-PCA16 R² | 0.53 |

То есть эмбеддинг головы кодирует не только «какой слот», но и форму PSF
(`rms`, `Strehl`, PCA). Для K=16 и 1500 сцен цифры будут стабильнее.

## 6. Полный прогон (K=16, все objectives)

```bash
HF_HOME=$PWD/.scratch/hf_cache \
.venv/bin/python scripts/build_clip_pairs.py \
  --n-scenes 1500 --k-psf 16 \
  --psf-dir data/processed/psf_micro_confocal_deabe_10k \
  --out .scratch/clip_pairs/medical_deabe_1500x16.npz

.venv/bin/python scripts/train_clip_contrastive.py \
  --cache .scratch/clip_pairs/medical_deabe_1500x16.npz \
  --out runs/clip_contrastive_deabe_k16 --epochs 60 --batch-scenes 128

.venv/bin/python scripts/eval_clip_head.py \
  --cache .scratch/clip_pairs/medical_deabe_1500x16.npz \
  --ckpt runs/clip_contrastive_deabe_k16/final.pt \
  --psf-dir data/processed/psf_micro_confocal_deabe_10k \
  --out runs/clip_contrastive_deabe_k16
```

### 6.1. Результаты (K=16, 1500 сцен, 60 эпох)

![t-SNE K=16](assets/clip_baseline/tsne_k16.png)

| метрика | head | raw CLIP | chance |
|---|---:|---:|---:|
| retrieval top-1 | **0.525** | 0.187 | 0.0625 |
| within-slot cosine | 0.587 | — | — |
| across-slot cosine | −0.028 | — | — |
| linear probe `rms_rad` R² | 0.230 | 0.213 | 0 |
| linear probe `Strehl` R² | 0.240 | 0.221 | 0 |
| linear probe PSF-PCA16 R² | 0.354 | 0.352 | 0 |

- Голова улучшает retrieval в **2.8×** относительно сырого CLIP (0.525 vs
  0.187), но линейные probe'ы почти не меняются: CLIP уже содержит грубую
  информацию о форме, голова в первую очередь делает её **дискриминативной**.
- Обучение: 60 эпох за 63 с; val loss 2.03 → 1.35, train loss 0.54.
  Разрыв train/val говорит о переобучении; следующий шаг — больше сцен
  (3000+) или сильнее регуляризация.
- t-SNE: 16 кластеров по PSF; внутри каждого — разные сцены. Центральная
  часть перемешана — не все 16 PSF разделяются одинаково хорошо.

Per-objective retrieval (только objectives с ≥2 слотами; тест «аберрация
vs масштаб»):

| objective | n_slots | head top-1 | chance |
|---|---:|---:|---:|
| air_10x | 2 | 0.753 | 0.500 |
| glycerol_63x | 3 | 0.867 | 0.333 |
| oil_100x | 2 | 0.847 | 0.500 |
| oil_60x | 2 | 0.740 | 0.500 |
| water_40x | 3 | 0.728 | 0.333 |

![per-objective](assets/clip_baseline/per_objective_k16.png)

Внутри одного objective голова различает PSF заметно выше chance — значит,
дело не только в масштабе/objective.

## 7. Ограничения

- CLIP обучен быть blur-robust: тонкие кольца/аберрации он частично
  выбрасывает. Голова не может восстановить то, чего нет в CLIP.
- `K` фиксированных PSF — это **identification**, а не непрерывная
  регрессия PSF. Хороший первый тест; для continuous — обучать на
  PSF-эмбеддингах/коэффициентах.
- Random K=16 покрыл 9/10 objectives; только у 5 было ≥2 слота
  (`silicone_63x` не попал). Для полного per-objective теста нужен
  **стратифицированный** набор PSF (1–2 на objective).
- Разрыв train/val (0.54 vs 1.35) — переобучение на 1200 сценах;
  следующий шаг — 3000+ сцен или сильнее регуляризация.
- Кэш CLIP считается на CPU (~21 изображение/с); 24k изображений ≈ 15 мин.
