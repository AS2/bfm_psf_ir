# Спринт: данные, PSF-модуль, мини-бенч

Статус на 23.11.2026.

| Блок | Статус |
|-------|--------|
| Датасеты (CelebA + IAM-line + DIV2K val) | ✅ скачаны, манифест с sha256 |
| PSF-модуль `src/psf` (Gibson–Lanni + Zernike) | ✅ реализован, самотест проходит |
| Приоры аберраций DeAbe / DeAbePlus | ✅ реализованы, покрыты тестами |
| Схема генерации PSF для T2 | ✅ утверждена: объективы/среды/фluorophores, pinhole, per-mode bounds |
| Синтетические калибровочные мишени | ✅ Siemens star, slanted edge, dot grid |
| Пилот мини-бенча | ✅ 240 размытых + 30 резких изображений |
| Модели IR | ⏸ по решению — шаг деплоя/прогона пока пропускаем |
| Полная сетка мини-бенча | ⏳ после подтверждения сетки условий |

Три задачи и их связь: T3 (генератор PSF) → T2 (датасет `(y, m, ψ)` для оценщика) → T1 (мини-бенч моделей восстановления). T1 нужен, чтобы понять, сколько стоит замена истинной ψ на оценку; T2 — чтобы эту оценку получить.

---

## 1. Данные

### 1.1 Скачано

| Домен | Датасет | Что внутри | Размер | Путь | Лицензия |
|-------|---------|-----------|--------|------|----------|
| faces | **CelebA** (aligned) | 202 599 лиц, 178×218 | 1.3 ГБ | `data/raw/celeba/*.parquet` | non-commercial research |
| text | **IAM-line** (Teklia) | 10 373 строки, h=128, + транскрипция (6 482 / 976 / 2 915) | 254 МБ | `data/raw/iam_line/*.parquet` | MIT-упаковка; IAM — non-commercial |
| natural | **DIV2K val HR** | 100 изображений 2K (2040×1356) | 858 МБ (zip + png) | `data/raw/div2k_val/` | research |

Провенанс (URL, лицензия, размер, sha256, время) — в `data/raw/MANIFEST.json`. Скачивание воспроизводимо: `python scripts/download_datasets.py`.

Почему это работает:
- **Лица** — семантика и мелкая текстура (глаза); PSNR плохо коррелирует с восприятием, зато видно «дорисовывание» blind-моделей.
- **Рукописный текст** — тонкие штрихи + GT-транскрипция, можно мерить **CER/WER**, а не только PSNR. Строки берём целиком (без обрезки), иначе транскрипция перестаёт соответствовать изображению.
- **DIV2K** — эталонный natural-домен, текстуры и алиасинг, сопоставимость с IR-литературой.

### 1.2 Альтернативы (если понадобится)

| Домен | Вариант | Комментарий |
|-------|---------|-------------|
| faces | CelebA-HQ / FFHQ / LFW | качество/лицензия; LFW свободнее, но мельче |
| text | SROIE (чеки), TextOCR, FUNSD | «фото текста» вместо скана — ближе к камерной оптике |
| natural | Kodak24 + BSD100 (≈90 МБ) | классический deconvolution-benchmark, прямое сравнение с USRNet/DWDN |
| natural | Urban100 | периодические структуры, жёсткий тест на алиасинг |
| microscopy | BioSR / ZS-DeconvNet / W2S / FMD | под консьюмера m-rBCR |
| remote sensing | WorldStrat / PROBA-V | из уже собранного Excel |

### 1.3 Данные с известной ФРТ (для П10, не для IR-бенча)

AODLib-EAOD (1000 объективов, PSF в 64 точках поля, 28.5 ГБ), UniCAC/CACBench (8.6 ГБ), MultiWienerNet (PSF по полю), SMLM 2016 (z-стеки бусин), FocusPath (14 уровней фокуса), EPFL DeconvolutionLab2 (эталонные «бублики»). Целиком AODLib на 54 ГБ не влезет — позже по подвыборке.

---

## 2. PSF-модуль (T3)

### 2.1 Выбор библиотеки

| Библиотека | Gibson–Lanni | Zernike | Backend | Лицензия | Роль |
|------------|--------------|---------|---------|----------|------|
| **psf-generator** (EPFL, 2025) | ✅ + apodization | ✅ | PyTorch CPU/GPU | MIT | **ядро** |
| psfmodels (Aguet) | ✅ scalar | ❌ | C++/pybind | GPL-3.0 | кросс-проверка |
| MicroscPSF-Py (Li 2017) | ✅ быстрый | ❌ | MATLAB-порт | — | кросс-проверка |
| prysm | ❌ | ✅ Noll/Fringe + MTF/SiemensStar | numpy | MIT | камерная оптика, мишени |
| poppy (WebbPSF) | ❌ | ✅ | numpy | BSD-3 | end-to-end оптика |
| aotools | ❌ | ✅ | numpy | LGPL-3.0 | случайные аберрации |
| kornia | ❌ | ❌ | torch | Apache-2.0 | только baseline-деградации |

`psf-generator` — единственная найденная библиотека, где Zernike и Gibson–Lanni работают одновременно на CPU. Установлена **main-версия** (коммит `4ae0231`): PyPI 0.1.0 не принимает кастомную фазовую маску, а она нужна, чтобы не зависеть от чужого порядка коэффициентов.

### 2.2 Конвенция Zernike (зафиксирована)

- **Базис**: ортонормированные Zernike (Noll-нормировка, rms=1 на единичном диске), коэффициенты — **RMS фазы в радианах**.
- **Индексация**: по умолчанию **Noll 1-based** (Z4 defocus, Z5/6 astig, Z7/8 coma, Z9/10 trefoil, Z11 spherical). Дополнительно поддерживается **OSA 0-based** (Z3 astig, Z4 defocus, Z5 astig, Z12 spherical).
- **Фаза** подаётся в `psf_generator` через `special_phase_mask = Σ a_j Z_j`, знак `exp(+iφ)`.
- Единицы длины — нанометры, глубина `z` — микрометры.

![Zernike и Gibson–Lanni PSF](assets/psf_demo_zernike.png)

Для коэффициента 1.0 rad (RMS): defocus — Strehl 0.32, astig 0.29, coma 0.34, trefoil 0.30, spherical 0.33. Maréchal `exp(-rms²)=0.37` сходится с учётом дискретизации.

![Gibson–Lanni по глубине](assets/psf_gl_depth.png)

### 2.3 Приоры аберраций: DeAbe и DeAbePlus

Из статьи DeAbe (Guo et al., *Nat. Commun.* 2025, [10.1038/s41467-024-55267-x](https://doi.org/10.1038/s41467-024-55267-x)), Eq. (2), коэффициенты **полу-случайные**:

```
c_Z = 0,                 Z = 0, 1, 2            (piston, tilts)
|c_Z| ≤ 1.5 rad,         Z = 4, 12              (defocus, primary spherical)
|c_Z| ≤ 0.5 rad,         иначе, 3 ≤ Z ≤ M       (M = 14 по умолчанию)
```

Важно: это **не RMS**. Коэффициенты умножают *ненормированные* полиномы (max=1 на краю зрачка), поэтому `c=1 rad` даёт rms = `1/N_nm`, где `N_nm = sqrt(n+1)` для m=0 и `sqrt(2(n+1))` иначе. В нашем модуле:

```python
AberrationSpec.from_raw_osa({4: 1.5, 12: -1.0})   # DeAbe-стиль, рад, ненорм. базис
spec.to_raw_osa()                                  # обратно
spec.rms                                           # уже RMS
```

![Случайные реализации DeAbe](assets/psf_deabe_samples.png)

DeAbePlus ([github.com/eguomin/DeAbePlus](https://github.com/eguomin/DeAbePlus), CC BY-NC 4.0) использует ту же идею, но со своими значениями и структурой (файл `mScripts/test_gen_simu_3Dimage.m`):

| Параметр | Значение | Смысл |
|----------|----------|-------|
| `aValue` | 0.05 µm OPD (≈0.59 rad при 532 нм) | все моды Z=3..15 |
| `defocusRange` | 0.15 µm (≈1.77 rad) | defocus отдельно |
| `spheValueBase` | 0.1–0.2 µm | сферическая **смещена от нуля** |
| `spheValueRange` | 0.15 µm | знак случайный: `c = sign·base + range·u` |
| `zernType='random2'` | — | моды выше Z14 в 2 раза слабее |

Это и есть «свои зависимости»: сферическая не центрирована в нуле (в реальных данных она систематическая), defocus имеет свой диапазон, высокие порядки ослаблены. Оба приора реализованы:

```python
sample_aberrations_deabe(rng, M=14)        # Eq. (2), по умолчанию для T2
sample_aberrations_deabe_plus(rng)         # структурный prior из DeAbePlus
```

Для мини-бенча одиночные моды задаются лестницей по **RMS** (0.4 и 0.8 rad, Strehl ≈0.85 и 0.53), чтобы severity была сравнима между модами; эквивалентный DeAbe-коэффициент пишется в метаданные. Смешанные условия `z_mix_deabe_*` сэмплируются прямо из Eq. (2).

### 2.4 Архитектура и API

```
src/psf/
  params.py       # MicroscopeParams (NA, λ, n_s/n_i/n_g, z_p, pixel)
  zernike.py      # Noll/OSA, rms-нормировка, DeAbe-приоры
  generator.py    # обёртка psf_generator, полихроматика, нормировка
  convolve.py     # свёртка (reflect), шум, spatially varying
  targets.py      # Siemens star, slanted edge, dot grid
  io.py           # npy + JSON sidecar, 16-bit PNG
src/bench/
  conditions.py   # сетка PSF-условий
  sources.py      # CelebA / IAM / DIV2K
scripts/make_minibench.py
```

```python
from psf import MicroscopeParams, AberrationSpec, GibsonLanniPSF

p = MicroscopeParams(na=1.3, wavelength_nm=520, pixel_nm=65, n_s=1.33, z_p_um=0)
a = AberrationSpec.from_raw_osa({4: 1.5, 5: -0.5, 12: 0.9})
psf = GibsonLanniPSF(p, a).render()          # 2D, unit sum, центрирован
```

### 2.5 Валидация

`python scripts/selftest_psf.py` проверяет: индексы Noll/OSA и обратные преобразования, ортонормальность базиса (max ошибка 1.4e-3), вращательные симметрии (trefoil 120° — NCC 0.998, astig 180° и defocus 90° — 1.000), центрирование PSF (127.00, 127.00), сохранение энергии, свёртку δ → PSF, границы DeAbe/DeAbePlus. Все проверки проходят за ~7 с на CPU.

![Калибровочные мишени](assets/calibration_targets.png)

---

### 2.6 Генерация PSF для T2: конфиги и точка входа

Точка входа — ноутбук-журнал **`notebooks/01_psf_generation.ipynb`**. В одной ячейке лежит YAML-конфиг со всеми константами (оптика, аберрации, рендер, поле, объём, пути), дальше — предпросмотр, статистика покрытия и генерация по флагу `GENERATE`. Тот же конфиг читает CLI:

```bash
python scripts/generate_psfs.py --config configs/psf_micro_grid_10k.yaml
python scripts/generate_psfs.py --config configs/psf_camera_field.yaml --preview-only
```

Готовые пресеты:

| Пресет | Что внутри | Назначение |
|--------|------------|------------|
| `micro_objectives` | 10 реальных объективов (air/water/glycerol/oil/silicone, NA 0.30–1.45), 4 среды, 11 флуорофоров, конфокальный пинхол 50% | random-пресет |
| `micro_grid_10k` | тот же optical-конфиг + детерминированный grid-дизайн на 10 000, без сплита, с PNG-визуализацией каждого PSF | **основной для T2** |
| `micro_realistic` / `micro_broad` | старые диапазонные пресеты без каталога объективов | legacy |
| `camera_field` | низкий NA, поле 3×3, GL off | камерный proxy |

`camera_field` дополнительно включает сетку поля 3×3 и линейную зависимость Zernike-коэффициентов от координат поля (`field.variation`). Это прокси камерной оптики, а не Zemax-дизайн; реальные PSF объективов — AODLib/UniCAC.

В `micro_objectives`:
- объектив задаёт **NA, иммерсию и `z_max`** (oil-объективы ограничены 6–15 мкм, water — 40–50 мкм);
- среда задаёт `n_s`, флуорофор — λ;
- `coverslip_t_g_nm` 160–180 мкм (реальный #1.5), `sample_thickness_um` 5–50 ограничивает `z`;
- `confocal_prob=0.5`, `pinhole_au` 0.6–1.5: эффективная PSF `h·(h⊗P)`;
- аберрации — per-mode: defocus Z4 ≤ 0.20 рад, астигматизм 0.55, кома 0.45, трилистник 0.30, secondary astig 0.30, M=20.

**Grid-дизайн `micro_grid_10k`** (без сплита):
- `10 000` сэмплов; `objectives × families × severities × depth_bins = 10×8×5×5 = 2000` полностью скрещены, по 5 повторов;
- ровно по 1000 на объектив, 1250 на семейство аберраций, 2000 на severity/глубину, 5000/5000 widefield/confocal;
- media/fluorophores/mode/sign/pinhole — независимые сбалансированные перестановки; fluorophores 10 (TRITC убран, чтобы 10 000 делилось нацело);
- непрерывные параметры (pixel, coverslip, thickness, bandwidth, z внутри бина) — Sobol, а не random;
- коэффициенты Zernike — дискретная сетка `family × severity × sign`, поэтому near-duplicates исключены;
- каждый сэмпл сохраняется в `psfs.npy` + `visuals/{index:05d}.png` (inferno, центральный кроп 97×97, подпись objective/NA/z/rms).

**Готовый датасет** `data/processed/psf_micro_grid_10k/`:

| Файл | Что внутри |
|------|------------|
| `psfs.npy` | `(10000, 1, 1, 161, 161)`, float32, 989 МБ |
| `metadata.parquet` | 10 000 × 38: objective, medium, fluorophore, NA, λ, z, rms, pinhole, split, visual |
| `visuals/00000.png … 09999.png` | по одному PNG на PSF |
| `config.yaml` | точный конфиг запуска |

Баланс: по 1000 на объектив, 1250 на семейство аберраций, 2000 на severity/глубину, 5000/5000 widefield/confocal, 2500 на среду, 1000 на флуорофор. `split = all` (сплита нет). rms Zernike: p10/p50/p90 = 0.00 / 0.12 / 0.29.

**Что вынесено в конфиг** (`src/psf/config.py`, pydantic): домен; диапазоны NA, λ, пикселя, `n_s`, `n_i`, `n_g`, `n_i0`, `n_g0`, `t_g`, `t_i0`, `z`; включение Gibson–Lanni, apodization, `sz_correction`, полихроматики; приор аберраций (DeAbe / DeAbePlus / none / explicit), `M`, границы, доля нулевых; pupil/PSF размеры, device, потоки torch, dtype; сетка поля и сила вариации; число PSF, seed, сплиты, формат сохранения и пути. В скриптах констант нет — `generate()` сохраняет точный `config.yaml` рядом с датасетом.

Покрытие `micro_objectives` (80 сэмплов; Strehl(Z) — Maréchal только по Zernike):

| Метрика | p10 / p50 / p90 |
|---------|-----------------|
| Strehl(Z) | 0.88 / 0.92 / 0.95 |
| R50, px | 2.0 / 2.8 / 11.4 |
| z, мкм | 0.0 / 5.7 / 19.7 |
| rms Zernike, рад | 0.23 / 0.29 / 0.35 |
| z>0 | 0.76 |
| полихром. | 0.66 |
| конфокал | 0.55 |

Strehl(Z) высокий осознанно: у хорошего объектива остаточные аберрации малы, а основной вклад на глубине даёт Gibson–Lanni. Поэтому разброс PSF определяется прежде всего `z/NA/средой`, а не Zernike.

**Про утечку.** Пока сплита нет, near-duplicate leakage не возникает. Если позже понадобится split, grid-дизайн позволяет делить по группам (например, по объективу или семейству аберраций) либо по индексам — без случайных соседей.

![Предпросмотр PSF из ноутбука](assets/psf_notebook_preview.png)

![Покрытие параметров](assets/psf_notebook_coverage.png)

Производительность: 256/161 даёт NCC 0.99995 к эталону 512/255 и 66 мс/PSF (монохром); с полихроматикой ≈0.2 с. 10 000 PSF ≈ 20–25 мин CPU, float32 ≈ 1.0 ГБ (float16 ≈ 0.5 ГБ).

Отдельно: в `psf_generator` найден баг — в Gibson–Lanni `sqrt(n_s² − n_i²·sin²θ)` не клампится, и при `n_s=1.38` PSF целиком становится NaN. Оборачиваю пропагатор `_SafeScalarCartesianPropagator` с клампом; проверено на сетке `n_s`.

---

## 3. Мини-бенч (T1)

### 3.1 Сетка условий

`pilot` — 8 условий (проверка пайплайна):

| Условие | Семейство | Параметры |
|---------|-----------|-----------|
| ideal | none | δ, только шум |
| gauss_s1.5 / gauss_s2.5 | gaussian | σ = 1.5 / 2.5 px |
| z_defocus_r0.8, z_astig_r0.8, z_coma_r0.8, z_spherical_r0.8 | zernike | RMS 0.8 rad, Strehl ≈0.53 |
| z_mix_deabe | zernike | случайный набор по DeAbe Eq. (2) |

`full` — 19 условий: + Gaussian 1.0, одиночные моды при RMS 0.4, второй смешанный DeAbe, Gibson–Lanni z = 5/10/20 мкм, motion 15/25 px.

Деградация: свёртка с reflect-границами (PSF 161×161, нормирована), гауссов шум σ=0.01. Пространственно-варьирующая свёртка (`convolve_varying`) реализована, но в пилоте не используется.

### 3.2 Что сгенерировано

```
data/processed/minibench/
  conditions.json          # параметры всех условий + Strehl
  psfs/<condition>.npy     # float32, unit sum
  psfs/<condition>.json    # sidecar
  faces/sharp|blurred/...  # 160×160
  text/sharp|blurred/...   # h=128, полная ширина строки
  natural/sharp|blurred/…  # 256×256
  index.jsonl              # 240 строк: sample, condition, пути, текст, crop
```

Пилот: 10 изображений/домен × 8 условий = **240 размытых + 30 резких**, 63 МБ, 15 с на CPU.

![Пилот мини-бенча](assets/minibench_pilot.png)

Проверка деградации (`scripts/check_minibench.py`, среднее по 10 изображениям):

| Условие | faces, PSNR/SSIM | text, PSNR/SSIM | natural, PSNR/SSIM |
|---------|------------------|-----------------|--------------------|
| ideal (только шум) | 40.00 / 0.961 | 40.32 / 0.938 | 40.02 / 0.951 |
| gauss σ=1.5 | 28.47 / 0.842 | 28.81 / 0.887 | 31.62 / 0.802 |
| gauss σ=2.5 | 25.52 / 0.747 | 24.21 / 0.828 | 29.81 / 0.718 |
| z_astig r=0.8 | 24.10 / 0.720 | 22.39 / 0.810 | 29.02 / 0.710 |
| z_defocus r=0.8 | 23.38 / 0.695 | 21.48 / 0.793 | 28.60 / 0.699 |
| z_spherical r=0.8 | 21.87 / 0.663 | 20.21 / 0.776 | 27.61 / 0.688 |
| z_coma r=0.8 | 21.28 / 0.575 | 18.81 / 0.699 | 27.33 / 0.626 |
| z_mix_deabe | 21.69 / 0.654 | 20.07 / 0.772 | 27.45 / 0.680 |

`ideal` ровно на 40 дБ подтверждает заданный шум (20·log10(1/0.01)); кома бьёт сильнее всего (асимметрия + тонкие штрихи), natural ожидаемо мягче.

### 3.3 Ограничения и решения

- **Grayscale.** Все изображения приводятся к яркости. Для предобученных RGB-моделей на инференсе канал реплицируется в 3 — это не влияет на PSF-эксперимент, но исключает хроматические аберрации (их в модели ψ пока нет).
- **Текст — полные строки.** Обрезка по ширине ломала бы соответствие транскрипции; CER/WER считаем по всей строке, батчи паддим до максимальной ширины.
- **PSF 161×161**: до ~1% энергии остаётся за кропом, после кропа PSF перенормируется; для сильных аберраций это надо помнить.
- **GPU**: RTX 3060 Laptop (6 ГБ), драйвер 580.178.04, `torch.cuda.is_available() == True`. В sandbox инструментов `/dev/nvidia*` скрыт, поэтому GPU-прогоны запускаются с полным доступом (или после переключения сессии).
- **Диск**: 54 ГБ свободно; данные ~2.4 ГБ, пилот 63 МБ, полная сетка ~1.5 ГБ.

### 3.4 Дальше (когда вернёмся к моделям)

- T0: Wiener и Richardson–Lucy с oracle ψ — floor и проверка метрик.
- T1: USRNet, DWDN (ψ на входе), PromptIR (blind all-in-one), позже Restormer/NAFNet.
- Метрики: PSNR/SSIM/LPIPS, CER/WER для текста, region-PSNR по глазам, ошибка MTF/Strehl.
- Режимы: oracle ψ vs estimated ψ; 3×3 по полю; свип шума.

---

## 4. Открытые вопросы

1. **Полная сетка**: генерировать 100 изображений/домен × 19 условий сейчас (≈1.5 ГБ, ~5 мин CPU) или дождаться моделей?
2. **Приор для T2**: DeAbe Eq. (2) (чистый, из статьи) или DeAbePlus (смещённая сферическая, ослабленные высокие порядки)?
3. **Цвет**: оставить grayscale или перейти на RGB (нужно для части предобученных моделей)?
4. **Текст**: полные строки (текущий вариант) или фиксированные 512 px с пересчётом транскрипции?
