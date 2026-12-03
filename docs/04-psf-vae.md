# PSF-VAE: упрощённый objective и RKD

Модель — conditional VAE над полным тензором PSF 161×161:

\[
q_\phi(z\mid x,m)\to z\to p_\theta(h\mid z,m).
\]

Никакой Zernike-параметризации; PSF предсказывается напрямую.

## Текущий лосс

Оставлены только четыре терма:

\[
\boxed{
\mathcal{L}
=
\lambda_{rec}\mathcal{L}_{rec}
+
\lambda_{otf}\mathcal{L}_{OTF}^{w}
+
\beta\,\mathcal{L}_{KL}
+
\lambda_{con}\mathcal{L}_{RKD}
}
\]

### Reconstruction

\[
\mathcal{L}_{rec}
=
\|\,y * \hat h_\theta - x\,\|_2^2,
\]

где \(y\) — clean, \(\hat h_\theta\) — предсказанная PSF, \(x\) — размытое изображение.
Это forward image formation, без Wiener-фильтра.

### Weighted OTF

\[
\mathcal{L}_{OTF}^{w}
=
\frac{1}{HW}
\sum_f
w_f
\left|\tilde O_\theta(f)-\tilde O_{gt}(f)\right|^2
+
0.1\,
\mathrm{MSE}
\left(
\log(1+|\tilde O_\theta|),
\log(1+|\tilde O_{gt}|)
\right),
\]

\[
w_f=
\mathrm{normalize}
\left(
\frac{r_f^2}{|\tilde O_{gt}(f)|+0.02}
\right),
\qquad
w_f\le 20.
\]

Высокие частоты, где OTF мал, получают больший вес.

### KL

Стандартный KL к \(\mathcal{N}(0,I)\); \(\beta=10^{-4}\). На графике выводятся
и `KL (nats)`, и `β·KL`.

### RKD constrain

Вместо классового SupCon — **distance-wise RKD** с непрерывными расстояниями:

\[
d^h_{ij}
=
\left(
\sum_f w_f
\left|\tilde O_i(f)-\tilde O_j(f)\right|^2
\right)^{1/2},
\qquad
d^z_{ij}=\|z_i-z_j\|_2.
\]

\[
\bar d^h=\frac{1}{N(N-1)}\sum_{k\ne l}d^h_{kl},
\qquad
\bar d^z=\frac{1}{N(N-1)}\sum_{k\ne l}d^z_{kl}.
\]

\[
\boxed{
\mathcal{L}_{RKD}
=
\frac{1}{N(N-1)}
\sum_{i\ne j}
\left(
\frac{d^z_{ij}}{\bar d^z}
-
\frac{d^h_{ij}}{\bar d^h}
\right)^2
}
\]

Расстояния \(d^h\) считаются по **GT PSF**, а не по предсказанным, чтобы модель
не могла «обыграть» лосс вырожденными предсказаниями.

Если RKD окажется нестабильным, есть fallback `--contrast-mode soft`:
t-SNE-подобное согласование соседних распределений

\[
p_{ij}\propto\exp(-d^h_{ij}/\tau_h),
\qquad
q_{ij}\propto\exp(-d^z_{ij}/\tau_z),
\qquad
\mathcal{L}_{soft}=\frac{1}{N}\sum_i\sum_{j\ne i}p_{ij}\log\frac{p_{ij}}{q_{ij}}.
\]

## Параметры прогона

| Параметр | Значение |
|---|---|
| данные | 5 000 изображений, `medical` + `natural` |
| batch | 16 |
| энкодер | CNN, width 32 |
| latent | 64 |
| optimizer | AdamW, lr \(2\cdot10^{-4}\), weight decay \(10^{-4}\) |
| grad clip | 1.0 |
| epochs | 100 |
| `rec_weight` | 1.0 |
| `psf_weight` | 10.0 |
| `kl_weight` | \(10^{-4}\) |
| `contrast_weight` | 0.1 |
| `rec_warmup` | 0 |
| `seed` | 0 |
| test fraction | 0.2 |
| PSF split | `cell` |

## Результаты RKD (100 эпох)

| Метрика | train | test |
|---|---:|---:|
| `rec` | ~0.0001 | ~0.0001 |
| `weighted OTF` | ~0.0001 | ~0.0003 |
| `KL` | 3.43 | 3.16 |
| `RKD` | 0.0068 | 0.0724 |

Best val loss — **0.01035** (эпоха 95), 100 эпох без early stop.
Eval на 256 тестовых парах: **NCC 0.0248, OTF 0.000424**.
Это существенно лучше 5-эпохального RKD (0.0571 / 0.00180).

Наблюдения:

- reconstruction и weighted OTF выходят на плато к ~20–30 эпохе;
- train RKD падает до 0.007, test RKD держится ~0.07 — есть разрыв,
  то есть латент частично подстраивается под train;
- KL стабилизируется ~3.5; β·KL ~0.00035, регуляризация всё ещё слабая.

![RKD 100 epochs history](assets/psf_vae_rkd_100ep_history.png)
![RKD 100 epochs examples](assets/psf_vae_rkd_100ep_examples.png)

## Запуск

```bash
python scripts/train_psf_vae.py --domains medical,natural \
  --limit 5000 --epochs 100 --patience 20 --batch-size 16 \
  --encoder cnn --device cuda --contrast-mode rkd \
  --rec-mode forward --rec-warmup 0 --psf-weight 10 \
  --out runs/psf_vae_rkd_simple

# fallback на t-SNE-подобный soft-neighbor
python scripts/train_psf_vae.py ... --contrast-mode soft
```

Артефакты: `best.pt`, `last.pt`, `checkpoint.pt`, `history.json`,
`history.png`, `best_examples.png`.

### t-SNE (100 эпох)

![RKD 100 epochs t-SNE](assets/psf_vae_rkd_100ep_tsne.png)

Латент по-прежнему организуется в первую очередь по \(z\) и толщине;
`grid_family` перемешан. RKD с OTF-расстоянием не создаёт family-кластеры,
потому что teacher-расстояние отражает частотный эффект, а не метку family.

## Следующие шаги

- Сравнить `rkd` vs `soft` vs `none` на одном сиде.
- Тюнинг `psf_weight` (10 vs 30) и `contrast_weight`.
- t-SNE латента для RKD-версии и сравнение с plain.
- Если RKD не даст стабильного улучшения — перейти на soft-neighbor.
