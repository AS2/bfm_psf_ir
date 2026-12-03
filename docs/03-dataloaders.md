# PyTorch-даталоадеры для PSF-пар

Код: [`src/data/psf_dataset.py`](../src/data/psf_dataset.py)  
Проверка: `python scripts/check_dataloaders.py`

## Что выдаёт датасет

Один элемент:

```python
{
  "clean": FloatTensor[1, 256, 256],   # точная картинка
  "psf":   FloatTensor[1, 161, 161],   # y
  "x":     FloatTensor[1, 256, 256],   # clean * psf (GPU-свёртка)
  "image_id": str,
  "psf_index": int,
  "psf_family": str,
}
```

`x` считается в `PSFCollate` на устройстве (`cuda`, если доступна), батчевой
свёрткой `F.conv2d(..., groups=B)` после reflect-паддинга. На CPU один батч из 4 пар занимает ~0.17 с; на RTX 3060 батч из 8 — ~0.043 с.

## Сплиты без утечки

| Что | Как сплитится |
|-----|----------------|
| natural-изображения | по `source_id`: все патчи одной DIV2K-картинки попадают только в train или только в test |
| PSF | по grid-ячейке `(objective, family, severity, depth_bin)`: near-duplicate PSF не пересекаются |

По умолчанию `test_fraction=0.2`, `domain="natural"`, `psf_group="cell"`.
На текущих данных:

- natural: train **29 793** / test **7 434** (640 / 160 source-картинок);
- medical: train **80 000** / test **20 000** (каждый патч — отдельный source);
- PSF: train **8 000** / test **2 000** (пересечений по ячейкам нет).

Альтернативы `psf_group`:

- `"cell"` — по умолчанию, самый честный;
- `"objective"` — hold-out целых объективов (проверка обобщения на новую оптику);
- `"index"` — простой случайный split (для smoke-тестов).

## Использование

```python
from data import SplitConfig, make_dataloaders

cfg = SplitConfig(domain="natural", test_fraction=0.2, seed=0,
                  psf_group="cell")
train_loader, test_loader, splits = make_dataloaders(
    "data/processed/image_corpus_256",
    "data/processed/psf_micro_grid_10k",
    cfg, batch_size=8, num_workers=0, device="cuda",
)

batch = next(iter(train_loader))
x, y = batch["x"], batch["y"]
```

Для медицинского домена: `SplitConfig(domain="medical")`.

`make_dataloaders` возвращает `train_loader, test_loader, splits`, где
`splits = (train_images, test_images, train_psfs, test_psfs)` — DataFrames,
если нужен собственный sampler/анализ.

## Проверка

`scripts/check_dataloaders.py`:

- печатает размеры сплитов и проверяет отсутствие пересечений;
- строит батч train и test, печатает формы/устройство/время;
- сохраняет `docs/assets/dataloader_examples.png` с колонками `clean / x / y`.

![Примеры clean / x / PSF](assets/dataloader_examples.png)

## Замечания

- Датасет возвращает CPU-тензоры; перенос на GPU и свёртка — в `PSFCollate`,
  поэтому `num_workers>0` безопасен (CUDA не используется в воркерах).
- `psf` — это `y`, который должна предсказывать сеть; `clean` возвращается
  дополнительно для PSNR/SSIM и визуализаций.
- Train-пара «картинка ↔ PSF» детерминирована по `(seed, index)`. Если нужен
  новый PSF на каждую эпоху, добавьте `set_epoch(epoch)` и подмешивайте epoch
  в seed — это одна строка в `PSFPairDataset`.
