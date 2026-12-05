# Handoff: bfm_psf_ir → новый чат

## 0. Задача

Явно моделировать PSF-тензор (spatial PSF или frequency OTF) по размытому изображению и/или known metadata. Главный критерий — не только метрики, но и **визуальная похожесть**: узкие кольца/Airy-структура, локальные ослабления OTF, а не широкое гладкое гало.

Репозиторий: `/home/alex/Documents/GitHub/bfm_psf_ir`
Окружение: `.venv`, запускать с `PYTHONPATH=src`.
GPU на новой машине; старый ноут давал `CUDA unknown error`, CPU-эксперименты не запускать.

## 1. Данные

### Корпус изображений

`data/processed/image_corpus_256/`
- `index.parquet` — ~436k изображений, домены `medical`, `natural`, `faces`, `text`.
- Используем `medical,natural` для PSF-пар.

### PSF-датасет

`data/processed/psf_micro_grid_10k/`
- `psfs.npy`: `(10000, 1, 1, 161, 161)`, normalized PSF.
- `metadata.parquet`: `na`, `wavelength_nm`, `pixel_nm`, `n_s`, `n_i`, `n_g`, `t_g_nm`, `sample_thickness_um`, `z_um`, `imaging_mode`, `pinhole_au`, `immersion`, `fluorophore`, `coeff_raw_osa` (20 raw OSA), `grid_family`, `index`, etc.

Важно:
- `n_g` **константа 1.515** во всех 10k — его нельзя выучить как unknown.
- `n_s` имеет 3 значения (1.33, 1.45, 1.47).
- `t_g` 160–180 µm, `sample_thickness_um` 5–50, `z` 0–48.
- `coeff_raw_osa` — **не нормализованные OSA** коэффициенты (max polynomial = 1); активны моды 3..14.
- `psf_array` и `metadata` связаны колонкой `index`.

### Сплиты

`SplitConfig(domain=["medical","natural"], test_fraction=0.2, psf_group="cell")`.
PSF-сплит по `cell`; train/test PSF не пересекаются. Изображения берутся из корпуса.

## 2. Ключевой код

- `src/models/psf_forward.py` — `PhysicalPSFRenderer` (Gibson–Lanni + Zernike, polychromatic, confocal, apodization). Проверен: NCC с GT PSF 0.96–0.97.
  - meta indices: 0 NA/1.5, 1 λ/700, 2 pixel/150, 3 n_s/1.5, 4 n_i/1.6, 5 z/50, 6 pinhole/2, 7 confocal, 8 t_g/2e5, 9 thickness/100, 10 bandwidth/45, 11 polychromatic.
  - `n_g` передаётся отдельным аргументом.
- `src/data/psf_dataset.py` — `PSFPairDataset`, `PSFCollate`, `convolve_psf_batch`; batch содержит `x` (blurred 256), `y` (GT PSF 161), `clean`, `meta` (12), `psf_coeff` (20), `psf_ng`, `immersion`, `medium`, `fluorophore`.
- `src/models/psf_vae.py` — `PSFVAE` (CNN/FNO encoder и decoder), `Decoder`, `FNODecoder`; есть `meta_dim`, `decoder_prior`, `deterministic`.
- `src/models/psf_shape_vae.py` — **PSF-only VAE** (FNO encoder/decoder, без изображения и metadata) — следующий основной эксперимент.
- `src/models/coeff_vae.py`, `coeff_regressor.py` — коэффициентные модели.
- `src/models/freq_bert.py`, `freq_bert_cells.py` — frequency BERT (закрытая ветка).
- `scripts/train_psf_vae.py` — основной тренер VAE (losses: forward rec, weighted OTF, KL, RKD/soft contrast, radial, log, adversarial, NCC).
- `scripts/eval_psf_vae.py` — NCC/OTF.
- `scripts/train_psf_shape_vae.py` — PSF-only VAE.
- `scripts/train_otf_psf.py` — image→OTF.
- `scripts/train_deepblur.py`, `train_unet_psf.py`, `train_coeff_reg.py` — альтернативные архитектуры.
- `scripts/train_prob_psf.py` — probabilistic unknown-parameter model (NLL-only / PSF loss).
- `scripts/visualize_otf_val.py` — графики/предсказания.

## 3. Что уже сделано и какие результаты

### Основной baseline

`runs/psf_vae_rkd_100ep/best.pt`
- CNN VAE, meta_dim=10, 100 эпох.
- На 512 val: **NCC 0.02377, OTF 0.000338**.
- Визуал: широкое гладкое гало, колец почти нет.

### Лучший по метрикам

`runs/psf_vae_adv_ncc/best.pt`
- fine-tune baseline с adversarial + NCC + high-frequency/OTF.
- На 512 val: **NCC 0.02164, OTF 0.000214**.
- Метрики лучше baseline, но **визуально всё равно широкое гало без колец**.
- Сравнение: `docs/assets/psf_vae_final_compare.png`.

### Что не сработало

- FNO decoder с radial prior: OTF ~0.00064.
- FNO без prior: NCC ~0.0395 / OTF ~0.00105.
- DeepBlur (ResNet+ASPP+softmax): NCC 0.0258 / OTF 0.000805; переобучение.
- OTF-decoder (CNN): NCC 0.0568 / OTF 0.00149.
- ViT + cross-attention OTF: NCC loss 0.96 / OTF 0.0099 — плохо.
- U-Net image→PSF: NCC ~0.63 — не работает.
- Radial-profile loss: NCC 0.0226 / OTF 0.000197, визуально всё ещё гало.
- Deterministic latent (KL=0): без изменений.
- Coefficient VAE: NCC 0.0573 / OTF 0.00304; coefficient R² ≈ −47; KL collapse.
- Прямая supervised coefficient regression: loss ≈ 1.0 (предсказывает среднее), не учится.
- Frequency BERT: linear probe family 0.154 vs random 0.130 vs chance 0.125; Zernike R² отрицательный; переноса нет.

### PSF-only VAE (новый, не закончен)

`runs/psf_shape_vae_cpu` — CPU smoke, 2 эпохи, уменьшенный width/modes:
```text
val: NCC 0.0756, OTF 0.00246, radial 0.068
```
Это **не финальный результат**; CPU остановлен. Нужен GPU-прогон полного 10k.

## 4. Диагноз

1. VAE latent коллапсирует: `mu std ≈ 0.07`, KL ≈ 0.06; decoder игнорирует z.
2. MSE/OTF-лоссы доминируются центральным пиком; кольца — малая доля энергии.
3. Metadata даёт короткий путь: проще выучить среднюю огибающую.
4. `n_g` константа; `n_s` 3 класса; часть коэффициентов плохо идентифицируема.
5. Прямое восстановление точной кольцевой PSF из одного произвольного blurred image может быть недоопределено.
6. Лучшие метрики NCC/OTF не означают визуального совпадения.

## 5. План нового чата

### Шаг 1 — PSF-only VAE (главный диагностический эксперимент)

Вход: GT PSF `y`, без изображения и metadata. Выход: GT PSF. FNO encoder/decoder, latent 64, 10k, 50 эпох.

Цель: понять, может ли декодер вообще восстановить кольца.
- Если да → проблема в image encoder/posterior.
- Если нет → проблема в декодере/лоссе.

Команда:
```bash
cd /home/alex/Documents/GitHub/bfm_psf_ir
export PYTHONPATH=src MPLCONFIGDIR=$PWD/.scratch/mpl
.venv/bin/python scripts/train_psf_shape_vae.py \
  --limit 10000 --epochs 50 --batch-size 16 \
  --latent 64 --width 32 --modes 32 \
  --otf-weight 10 --ncc-weight 1 --radial-weight 1 --kl-weight 1e-4 \
  --device cuda --out runs/psf_shape_vae
```
Смотреть не только NCC/OTF, но и **визуальные реконструкции** и radial profile.

### Шаг 2 — PSF → физические коэффициенты

Обучить head на латенте PSF-only VAE (или напрямую FNO/CNN на GT PSF) предсказывать 12 активных коэффициентов. Это даст компактный интерпретируемый LS.
- targets нормализовать по модам;
- оценивать R² по коэффициентам;
- рендерить PSF через `PhysicalPSFRenderer` и проверять NCC/OTF.

### Шаг 3 — JEPA/CLIP-подобная архитектура

Энкодер размытого изображения + known metadata → латент PSF-only VAE.
- image encoder: CNN/ViT;
- metadata: NA, λ, pixel, mode, pinhole, immersion class, fluorophore class, z (если known);
- EMA target от PSF encoder;
- loss: alignment/predictive + PSF reconstruction;
- без KL-коллапса; можно free bits.

### Шаг 4 — downstream deblurring

Использовать предсказанный PSF/латент в deconvolution/restoration; оценивать PSNR/SSIM на blurred→clean.

### Если PSF-only VAE не даёт кольца

Тогда менять не image encoder, а:
- conditional GAN/diffusion на PSF-тензоры;
- pupil-phase/OTF parameterization;
- loss на high-frequency/radial profile;
- данные: более разнообразные/реальные PSF.

## 6. Known / unknown

Known (микроскоп):
- NA, wavelength, pixel_nm, imaging_mode, pinhole_au, immersion class, fluorophore class, z (если со стейджа), bandwidth.

Unknown:
- n_s/medium, sample thickness, n_g, t_g, Zernike coefficients.
- точный n_i не предсказывать; использовать номинал по immersion class.
- в текущих данных `n_g` константа — не включать в unknown без новых данных.

## 7. Ограничения/грабли

- `PSFVAE` старые чекпоинты имеют `meta_dim=10`; текущий датасет даёт 12. При загрузке ставить `meta_dim=10` или слайсить `meta[:, :10]`.
- `psf_coeff` — raw OSA; не применять `norm_factor`.
- `irfft2` всегда с `norm="ortho"`.
- `n_g` в `PhysicalPSFRenderer` передаётся отдельно (`n_g=`), не через meta.
- Не запускать CPU-обучение на ноуте; GPU.
- Не коммитить `runs/`, `data/`, `.harness/`, секреты.
- Перед запуском проверять `nvidia-smi` и `torch.cuda.is_available()`.

## 8. Что считать успехом

1. PSF-only VAE визуально восстанавливает кольца (хотя бы на GT PSF).
2. Есть компактный латент/коэффициенты с положительным R².
3. Image+metadata encoder проецируется в этот латент лучше random/mean baseline.
4. Downstream deblurring PSNR/SSIM лучше baseline.
5. Визуальное сравнение GT/pred PSF, а не только NCC/OTF.
