# Граф знаний: bfm_psf_ir

Сгенерировано: `2026-12-02T08:24:55+00:00`

## Сводка

| сущность | количество |
|---|---|
| задачи | 1 |
| гипотезы | 1 |
| эксперименты | 1 |
| прогоны обучения | 1 |
| датасеты | 3 |
| связи | 9 |

## Граф

```mermaid
graph LR
    n0[["bfm_psf_ir"]]
    n1["PSF-VAE: восстановление PSF по размытому изображению"]
    n2{{"CNN-энкодер PSF-VAE уже за несколько эпох уменьшает weighted-OT…"}}
    n3[/"psf-vae cnn smoke · несостоятельный"/]
    n4(["run-20261201-172136-39c1 · 2 ep"])
    n5[("image_corpus_256 · 436639 rows")]
    n6[("minibench · 240 rows")]
    n7[("psf_micro_grid_10k · 10000 rows")]
    n0 -->|CONTAINS| n5
    n0 -->|CONTAINS| n7
    n0 -->|CONTAINS| n6
    n3 -->|USES_DATASET (corpus)| n5
    n3 -->|USES_DATASET (psf)| n7
    n3 -->|HAS_RUN| n4
    n2 -->|TESTED_BY| n3
    n0 -->|CONTAINS| n1
    n1 -->|HAS_HYPOTHESIS| n2
```

## Задачи

| id | задача | назначение сети | вход | выход |
|---|---|---|---|---|
| `task-psf-vae` | PSF-VAE: восстановление PSF по размытому изображению | Оценивать PSF (161×161) по размытому изображению для blind deblurring и анализа… | размытое изображение x (1×256×256) + метадан… | PSF h (1×161×161) + латент z |

## Гипотезы

| id | задача | гипотеза | статус |
|---|---|---|---|
| `hyp-cnn-vae-learns-psf` | PSF-VAE: восстановление PSF по размытому изображению | CNN-энкодер PSF-VAE уже за несколько эпох уменьшает weighted-OTF лосс… | open |

## Эксперименты и прогоны

| id | эксперимент | гипотеза | статус | вердикт | прогонов | val/loss | вывод |
|---|---|---|---|---|---|---|---|
| `exp-psf-vae-cnn-smoke` | psf-vae cnn smoke | CNN-энкодер PSF-VAE уже за несколь… | completed | несостоятельный | 1 | 0.1175 | Smoke-прогон (2 эпохи, 8 train-изображений): цикл логирован… |

## Прогоны обучения

| id | эксперимент | статус | эпох | ClearML |
|---|---|---|---|---|
| `run-20261201-172136-39c1` | psf-vae cnn smoke | completed | 2 | `offline-7b2eac63159f48d1a1320cb6d97da4b3` |

## Датасеты

| id | датасет | строк | колонок | превью | путь |
|---|---|---|---|---|---|
| `ds-image-corpus-256` | image_corpus_256 | 436639 | 17 | 2 | data/processed/image_corpus_256 |
| `ds-minibench` | minibench | 240 | 12 | 2 | data/processed/minibench |
| `ds-psf-micro-grid-10k` | psf_micro_grid_10k | 10000 | 38 | 2 | data/processed/psf_micro_grid_10k |

---

Источник истины — SQLite `.harness/knowledge.db`; файл `graph.json` содержит те же узлы и связи для машинной обработки.
