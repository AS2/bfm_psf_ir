# AGENTS.md — research ledger

Каталог `research/` — человекочитаемый source of truth для решений
исследования. Ран-факты (метрики, артефакты, код) находятся в ClearML;
сырые данные — в S3/NAS и в реестре датасетов.

## Формат записей

Используйте YAML-файлы; ID стабильные, имена файлов совпадают с ID.

### `tasks/<task-id>.yaml`

```yaml
id: task-psf-vae
name: "PSF-VAE: восстановление PSF"
network_purpose: "Оценивать PSF по размытому изображению"
input_kind: "x (1×256×256) + meta"
output_kind: "PSF (1×161×161) + z"
description: "Зачем нужна задача и что считается успехом"
tags: [psf, vae]
```

Все три поля `network_purpose`, `input_kind`, `output_kind` обязательны.
Одна задача — одно назначение сети; не переиспользуйте ID.

### `hypotheses/<hypothesis-id>.yaml`

```yaml
id: hyp-cnn-vae-learns-psf
task: task-psf-vae
statement: "CNN-энкодер уменьшает OTF-лосс за несколько эпох"
criterion: "Опровергается, если val/psf не падает относительно первой эпохи"
```

`criterion` — обязательный проверяемый критерий; «стало лучше» без метрики
и порога не принимается.

### `experiments/<experiment-id>.yaml`

```yaml
id: exp-psf-vae-cnn-smoke
hypothesis: hyp-cnn-vae-learns-psf
name: "psf-vae cnn smoke"
kind: training
spec: configs/experiments/psf_vae_cnn.yaml
datasets:
  corpus: image_corpus_256
  psf: psf_micro_grid_10k
```

Сама спека запускается командой `harness run`/`/harness run`; файл в
`research/experiments/` — запись о том, какая спека и какие датасеты
относятся к эксперименту. Один эксперимент может иметь несколько прогонов.

### `verdicts/<experiment-id>.yaml`

```yaml
experiment: exp-psf-vae-cnn-smoke
verdict: inconclusive      # proves | refutes | inconclusive
conclusion: "Smoke-прогон; для проверки гипотезы нужен полный сплит"
author: "<имя>"
date: "2026-12-02"
clearml_task_id: "<id>"
```

Вердикт пишется только после завершённого прогона и только через PR.
`proves` — «доказывает», `refutes` — «опровергает», `inconclusive` —
«несостоятельный». Вывод обязателен.

### `datasets/registry.yaml`

```yaml
datasets:
  - name: image_corpus_256
    id: ds-image-corpus-256
    uri: s3://bfm-psf-ir/datasets/image_corpus_256/
    sha256: "<hash таблицы>"
    rows: 436639
    columns: 17
    license: "composite; see data/raw/MANIFEST.json"
```

Сырые данные в Git не коммитятся; в реестре — URI, хеш, размер и лицензия.
Превью и metadata table можно держать в Git, если они малы.

## Правила

- Один эксперимент — один автор и один ревьюер.
- Вердикты и гипотезы меняются только PR; не переписывайте чужой вердикт.
- Перед запуском: `git pull`, проверить `datasets/registry.yaml`, выполнить
  `/harness structure`.
- После запуска: `/harness status`, проверить ClearML task, записать вердикт.
- Не редактируйте `docs/knowledge-graph/graph.json` и
  `.harness/knowledge.db` вручную: они генерируются.
- Команды и конфиг плагина описаны в
  `clearml_ops_kit/dsh-plugins/experiment-harness/README.md`.
