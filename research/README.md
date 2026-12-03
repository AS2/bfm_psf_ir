# Research ledger

Этот каталог — человекочитаемый source of truth для задач, гипотез,
экспериментов и вердиктов. Ран-метрики и артефакты живут в ClearML.

## Задачи (`tasks/`)

Одна задача = назначение сети + вид входа + вид выхода.

```yaml
id: task-psf-vae
name: "PSF-VAE"
network_purpose: "Оценивать PSF по размытому изображению"
input_kind: "x (1×256×256) + meta"
output_kind: "PSF (1×161×161) + z"
```

## Гипотезы (`hypotheses/`)

Гипотеза привязана к задаче и имеет критерий опровержения.

```yaml
id: hyp-cnn-vae-learns-psf
task: task-psf-vae
statement: "CNN-энкодер уменьшает OTF-лосс за несколько эпох"
criterion: "Опровергается, если val/psf не падает"
```

## Эксперименты (`experiments/`)

Спека запускается командой `/harness run <spec.yaml>`. В ней есть ссылки
на task/hypothesis, датасеты и аргументы обучения.

## Вердикты (`verdicts/`)

Вердикт — отдельный PR после завершённого прогона:
`proves` («доказывает»), `refutes` («опровергает»),
`inconclusive` («несостоятельный»). Вывод обязателен.

## Правила команды

- Один эксперимент — один автор и один ревьюер.
- Вердикты и спеки меняются через PR, а не прямой правкой чужого файла.
- Перед запуском: `git pull`, проверить версии датасетов.
- `data/processed/` не коммитится; в Git — реестр и хеши.


## Правила и текущие записи

- Политика ведения ledger: `research/AGENTS.md`.
- Демо-записи: `tasks/task-psf-vae.yaml`,
  `hypotheses/hyp-cnn-vae-learns-psf.yaml`,
  `experiments/exp-psf-vae-cnn-smoke.yaml`,
  `verdicts/exp-psf-vae-cnn-smoke.yaml`,
  `datasets/registry.yaml`.
- `clearml_task_id` в записях может быть `offline-…` до импорта offline-сессии
  в общий сервер; после импорта обновите id в PR.
