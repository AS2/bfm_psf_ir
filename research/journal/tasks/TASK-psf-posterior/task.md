# TASK-psf-posterior — вероятностное пространство PSF: q(h | m, y)

**Статус:** active (восстановлена по артефактам 2026-12-03 — 2026-12-05)
**Дата:** 2026-12-04 (формализация в `docs/psf-embedding-protocol.md`)

## Что хотим сделать

По размытому изображению `y = h * x` и известным метаданным съёмки `m`
(объектив/NA, λ, pixel, z, режим, pinhole, immersion, fluorophore) построить
**распределение PSF**, согласующихся с наблюдением:

```
q(z | y, m) = N(mu(y, m), Sigma(y, m)),    z = E(h)
```

а не одну точечную PSF. В перспективе это даёт

```
p(x | y, m) = ∫ p(x | y, h) q(h | y, m) dh,
```

то есть деконволюцию, устойчивую к неопределённости PSF.

## Зачем это нужно

- Точечная регрессия PSF схлопывается в среднее: VAE учит «широкое гладкое
  гало», KL коллапсирует (`docs/04-psf-vae.md`, `docs/handoff_new_chat.md`).
- Тонкая форма PSF (кольца, астигматизм, кома) вносит малую долю в
  глобальный MSE, но именно она определяет артефакты деконволюции.
- Если posterior честно широкий там, где информация отсутствует, downstream
  deblurring получает корректную неопределённость, а не ложную уверенность.

## Критерии качества

| Метрика | Как измеряем | Направление | Порог |
|---|---|---|---|
| per-PC R², тонкие PC1–16 | relative-постановка, 300 held-out сцен, random-пары | max | ≥0.5 для PC1/PC2; >0 для большинства |
| per-PC coverage@90%, PC0–7 | NLL-ковариация | →0.9 | 0.80–0.95 |
| joint coverage@90%, 128-d | NLL-ковариация | →0.9 | 0.85–0.95 |
| test NLL | vs constant-variance baseline | min | ниже baseline |
| retrieval top-1 | 77 held-out PSF, 4.8k test-пар | max | ≫ chance 0.013 |
| reconstruction NCC | `mu → PCA⁻¹` | max | ≥0.9 |
| OOD AUROC | real vs random codes | max | ≥0.9 |
| interpolation validity | `(z1+z2)/2` decode | — | валидный PSF (sum=1, ≥0), близость к реальной |
| leakage | расстояние test PSF до ближайшей train | — | нет near-duplicates |

Пороги — из acceptance criteria `docs/psf-embedding-protocol.md` §5.
Оговорка: per-PC-пороги (≥0.5 для PC1/PC2; >0 для большинства) — **целевые**,
выведены из результатов relative-серии, а не из протокола. В исторических
прогонах eval шёл на 100 (v3/v4) и 200 (v5b) тестовых сценах, в docs —
пересчёт на 300 (см. `VALIDATION.md`).
Требование «total R² > 0» сознательно **не** используется: total перевешивают
дальние PC, которые могут быть принципиально широкими.

## Как сравниваем решения

- **PSF-split**: пул 512 PSF → train/val/test 358/77/77; test PSF не видны
  в train ни с какой сценой.
- **Scene-split**: 1500/300/300 медицинских сцен; K=16 PSF на сцену
  (24k/4.8k/4.8k пар).
- **Group-split** (stress test): split по `objective` — перенос на новую оптику.
- **Baselines**: средняя PSF, Ridge на `[CLIP; metadata]`, constant-variance
  NLL, absolute-код vs relative-код.
- **Контроли**: matched-pair (одинаковые coarse-параметры) и Fisher
  (обусловленность) — чтобы не спутать тонкий сигнал с конфаундингом.
- Для новых прогонов — ≥3 сидов; бюджет — 1 GPU, 15 ГБ RAM (один тяжёлый
  процесс за раз).

## Границы

- PSF синтетические: Gibson–Lanni + Zernike, priory DeAbe/DeAbePlus;
  нет шума, насыщения, движения, нелинейностей детектора.
- Основная постановка — одно изображение; multi-image/phase diversity —
  отдельное расширение.
- Downstream deblurring (PSNR/SSIM) в эту задачу пока не входит.
- Zernike/rms/Strehl — только метки для probe'ов, не основной target.

## Гипотезы

| гипотеза | статус | ссылка |
|---|---|---|
| Абсолютный код PSF извлекается из одной картинки | опровергнута | [HYP-absolute-identifiable](hypotheses/HYP-absolute-identifiable/hypothesis.md) |
| Проблема в энкодере | опровергнута | [HYP-encoder-bottleneck](hypotheses/HYP-encoder-bottleneck/hypothesis.md) |
| Scene nuisance — главное препятствие, relative вытаскивает тонкое | подтверждена | [HYP-scene-nuisance](hypotheses/HYP-scene-nuisance/hypothesis.md) |
| Больше сцен даёт скачок | опровергнута | [HYP-data-scaling](hypotheses/HYP-data-scaling/hypothesis.md) |
| Диагональная per-PC калибровка достаточна | неубедительно | [HYP-calibration](hypotheses/HYP-calibration/hypothesis.md) |

## Наблюдения (факты)

- [FACT-psf-functional-distance](../../facts/fact-psf-functional-distance.md) — метрика «разницы влияния».
- [FACT-psf-dataset-grid](../../facts/fact-psf-dataset-grid.md) — устройство 10k-датасета.
- [FACT-nuisance-dominance](../../facts/fact-nuisance-dominance.md) — что определяет расстояние глобально.
- [FACT-tails-vs-asymmetry](../../facts/fact-tails-vs-asymmetry.md) — хвосты и асимметрии.
- [FACT-image-psf-information-gap](../../facts/fact-image-psf-information-gap.md) — сколько PSF в картинке.
- [FACT-fisher-rank](../../facts/fact-fisher-rank.md) — Fisher-обусловленность.

## Открытые вопросы

1. Дальние PC (8+) — честная неопределённость или ошибка модели?
2. Joint-калибровка 128-d: flow, low-rank + регуляризация, больше данных.
3. Multi-image / phase diversity как следующий уровень diversity.
4. Zernike-target ablation.
5. Matched-pair training для PC4–PC7.
6. PSF-only VAE как gauge декодера.
7. Downstream deblurring.

Подробная хронология — [chronicle.md](../../chronicle.md).
