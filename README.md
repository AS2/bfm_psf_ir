# Планы

1) Есть куча открытых IR моделей, есть сгенерированные PSF (например, просто обычные с аберациями): вопрос - как исследовать точность представления на каких-то данных с учётом видов PSF, разных дополнительных абераций объективов.

2) Также хочется оценить как можно оценивать эпистемичность, связанную с видами моделей на каких то очень объёмных разнообразных данных (например на лицах или других датасетах), где всё объясняется только мощностями моделей. И также на этих данных хочется оценить - а какая у нас неопределенность в деталях (например в глазах, рукописных текстах или фотографий текстов) в зависимости от разных видов PSF аберраций (от типа, от силы абберации). Ну и дальше наверно это можно как бейзлайн использовать для попыток оценок типа физики (аберраций и тд).

## Текущее состояние

- `src/psf/` — генератор PSF: Gibson–Lanni + Zernike (Noll/OSA, RMS- и raw-конвенции),
  приоры DeAbe / DeAbePlus, свёртка, калибровочные мишени.
- `src/bench/` — условия деградации, загрузчики CelebA / IAM-line / DIV2K, метрики.
- `src/data/` — PyTorch-датасеты/коллатор: clean-картинка ⊗ PSF на GPU, сплиты без утечки.
- `docs/01-datasets-and-psf-plan.md` — план, обоснование данных, конвенции, результаты пилота.
- `notebooks/01_psf_generation.ipynb` — точка входа для генерации PSF (журнал с конфигом).
- `docs/03-dataloaders.md` — как устроены train/test-даталоадеры.
- `docs/04-psf-vae.md` — VAE на тензоре PSF: forward reconstruction, weighted OTF, KL и RKD.
- **ops-kit:** [`../clearml_ops_kit`](../clearml_ops_kit) (GitHub
  [`AS2/clearml_ops_kit`](https://github.com/AS2/clearml_ops_kit)) — харнесс
  экспериментов, ClearML/S3-логирование и DSH-плагин. Устанавливается в это
  окружение editable-пакетом; `scripts/harness.py` — тонкий launcher.
- `docs/05-experiment-harness.md`, `docs/06-team-clearml.md` — в ops-kit.
- `AGENTS.md`, `research/AGENTS.md` — политика регистрации задач,
  гипотез, экспериментов, вердиктов и датасетов этого проекта.
- `configs/experiments/*.yaml` — спеки экспериментов и план `plan_smoke.yaml`.
- ops-kit `dsh-plugins/experiment-harness/` — DSH-плагин: команды `/harness`,
  tool `experiment_harness`, инструкции в Settings и конфиг облачной выгрузки.
- `configs/*.yaml` — пресеты оптики/аберраций для CLI и ноутбука.
- `data/raw/` — скачанные корпуса (git-ignored, 9.0 ГБ): CelebA, IAM-line, DIV2K train/valid; манифест с sha256.
- `data/processed/minibench/` — пилот: 240 размытых + 30 резких изображений.
- `data/processed/psf_micro_grid_10k/` — 10 000 PSF (grid-дизайн, без сплита) + `metadata.parquet` + `visuals/*.png`.
- `data/processed/image_corpus_256/` — 436 639 чистых 256×256 изображений (faces/text/natural/medical) + `index.parquet`.

## Быстрый старт

```bash
uv venv .venv --system-site-packages --python 3.10
.venv/bin/pip install -r requirements.txt

.venv/bin/python scripts/selftest_psf.py          # проверка PSF-модуля
.venv/bin/python scripts/download_datasets.py     # скачать корпуса
.venv/bin/python scripts/make_minibench.py --preset pilot --limit 10
.venv/bin/python scripts/check_minibench.py       # PSNR/SSIM деградации
```

### Харнесс экспериментов

```bash
# один раз: editable-пакет ops-kit в это окружение
uv pip install --python .venv/bin/python -e ~/Documents/GitHub/clearml_ops_kit

.venv/bin/python scripts/harness.py status
.venv/bin/python scripts/harness.py dataset sync     # таблицы + превью + ClearML
.venv/bin/python scripts/harness.py run configs/experiments/psf_vae_cnn.yaml
.venv/bin/python scripts/harness.py graph export     # docs/knowledge-graph/
```

Цикл: `task → hypothesis → experiment → run → verdict → граф`. Метрики по
эпохам, код модели, конфиг и ссылки на датасеты уходят в ClearML; локальный
SQLite-граф остаётся рабочим кэшем; командный source of truth — Git +
ClearML. Подробности — в ops-kit:
[документация харнесса](https://github.com/AS2/clearml_ops_kit/blob/main/docs/05-experiment-harness.md);
текущий экспорт графа — [`docs/knowledge-graph/graph.md`](docs/knowledge-graph/graph.md).

Ключи и координаты серверов — в `.env` (шаблон `.env.example`; `.env`
git-ignored). DSH-плагин с командами `/harness`, tool `experiment_harness`, инструкциями
в Settings и конфигом облачной выгрузки:

```bash
dsh plugin --profile web add "$HOME/Documents/GitHub/clearml_ops_kit/dsh-plugins/experiment-harness"
# затем /harness help
```

### Генерация PSF

Точка входа — `notebooks/01_psf_generation.ipynb`: YAML-конфиг со всеми
константами, предпросмотр, статистика и генерация по флагу.

```bash
# ядро для ноутбука (один раз)
.venv/bin/python -m ipykernel install --user --name bfm-psf --display-name "BFM PSF"

# CLI с теми же конфигами
.venv/bin/python scripts/generate_psfs.py --config configs/psf_micro_grid_10k.yaml --preview-only
.venv/bin/python scripts/generate_psfs.py --config configs/psf_micro_grid_10k.yaml
```
