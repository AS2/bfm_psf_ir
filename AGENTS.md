# AGENTS.md — правила работы с проектом

Этот файл — обязательная инструкция для людей и AI-агентов, работающих в
репозитории `bfm_psf_ir`. Он описывает, как регистрировать задачи, гипотезы,
эксперименты, вердикты и датасеты, где находится source of truth и что нельзя
делать.

## 1. Границы source of truth

| Слой | Где хранится | Что является истиной |
|---|---|---|
| Замысел: задача, гипотеза, спека, вердикт | **Git** (`research/`, `configs/experiments/`) | человекочитаемые YAML + PR |
| Факты выполнения: метрики, артефакты, код | **ClearML Server** | task/run, скаляры, артефакты |
| Данные: корпуса, PSF, превью | **S3/MinIO/NAS** | URI + `sha256` в реестре |
| Локальный граф | `.harness/knowledge.db` | только кэш/рабочая копия, **не коммитить** |
| UI-снимок | `docs/knowledge-graph/graph.json` | генерируется из Git+ClearML |

Правило: **не синхронизировать `.harness/knowledge.db` между машинами**.
Общая истина — Git + ClearML + объектное хранилище; SQLite пересобирается.

Текущее ограничение: Python-харнесс пока пишет сущности в SQLite, а
`research/*.yaml` — заявленный командный ledger (демо-записи уже созданы).
Автоматическая сборка графа из Git (`harness sync build`) ещё не реализована;
до неё изменения ledger должны сопровождаться штатными командами харнесса,
а не ручной правкой `graph.json`/SQLite.

## 2. Обязательная цепочка

```
Task (назначение сети + вход + выход)
  └─ Hypothesis (утверждение + критерий опровержения)
       └─ Experiment (training/evaluation/analysis)
            └─ Run (seed, конфиг, метрики по эпохам)
            └─ Dataset (роль: corpus / psf / train / test …)
```

Нельзя:

- создавать гипотезу без задачи;
- создавать эксперимент без гипотезы (и, следовательно, без задачи);
- запускать обучение «просто так» вне эксперимента;
- писать вердикт без завершённого прогона и текстового вывода;
- вручную править `.harness/knowledge.db` вместо команд харнесса.

## 3. Как регистрировать сущности

Используйте штатные команды, а не ручные INSERT в SQLite:

```bash
# через CLI
.venv/bin/python scripts/harness.py status
.venv/bin/python scripts/harness.py dataset sync
.venv/bin/python scripts/harness.py run configs/experiments/<spec>.yaml

# в DSH Web — через плагин
/harness status
/harness structure
/harness init
/harness sync
/harness run <spec.yaml>
/harness graph
/harness verdict <experiment-id> <proves|refutes|inconclusive> "<вывод>"
/harness upload [datasets|graph|artifacts|all]
```

### Task

Обязательные поля: `network_purpose`, `input_kind`, `output_kind`.
ID: `task-<slug>`. Задача не удаляется и не переиспользуется под другое
назначение; для новой сети — новая задача.

### Hypothesis

Обязательные поля: `statement`, `criterion` (что именно опровергнет
гипотезу), `task`. ID: `hyp-<slug>`. Формулировка должна быть проверяемой;
«улучшить качество» без метрики и порога — не гипотеза.

### Experiment

ID: `exp-<slug>`. Спека лежит в `configs/experiments/` и содержит:

- ссылку на `task` и `hypothesis`;
- роли датасетов (`corpus`, `psf`, …);
- `train.script` и `train.args`;
- при необходимости эталонный `verdict`/`conclusion` (для smoke).

Один эксперимент может иметь несколько прогонов (seed/повторы), но все они
принадлежат одному эксперименту. Запуск — только через `harness run` или
`/harness run`, чтобы получить ClearML task и граф.

### Verdict

Допустимые значения: `proves` («доказывает»), `refutes` («опровергает»),
`inconclusive` («несостоятельный»). Вердикт пишется только после завершённого
прогона; вывод обязателен. Вердикт — суждение автора эксперимента, а не
автоматический вывод метрик.

### Dataset

Регистрируется через `dataset sync` или `/harness sync`:

- таблица метаданных (parquet/jsonl/csv) + `sha256`;
- превью (грид и/или ассеты);
- статистика и лицензия;
- логический ID (`ds-<slug>`), путь/URI и версия.

Сырые данные не коммитятся. В Git — реестр, хеши, лицензии, превью.

## 4. Naming и идентификаторы

- `task-<slug>`, `hyp-<slug>`, `exp-<slug>`, `ds-<slug>`.
- `run-YYYYMMDD-HHMMSS-<hash>` создаётся харнессом; не переименовывать.
- ID стабильны: не переиспользуйте ID после удаления/архивации.
- В спеке указывайте явные `id` для task/hypothesis/experiment, если нужна
  воспроизводимость ссылок.

## 5. ClearML и S3

- ClearML Server — общий; проект `bfm_psf_ir`; принадлежность — тегами
  (`owner:<name>`), а не отдельными проектами-силосами.
- Offline-режим допустим только локально; командный режим — `mode: online`.
- Каждый ран фиксирует `git_commit`, `spec_path`, `hypothesis_id`,
  `experiment_id` и ссылки на датасеты.
- Секреты **никогда** не попадают в Git, `configs/*.json`, README или чат.
  Локально: `.env` (git-ignored, шаблон `.env.example`), который читают
  Python-харнесс и DSH-плагин. Только env/secret manager:
  `CLEARML_API_ACCESS_KEY`,
  `CLEARML_API_SECRET_KEY`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`,
  `AWS_SESSION_TOKEN`.
- Per-workspace настройки облака — `configs/experiment-harness.json`
  (пример — в ops-kit: `clearml_ops_kit/configs/experiment-harness.example.json`),
  без секретов.
- Для S3 использовать `provider: s3` (AWS CLI) или `rclone`; не писать
  собственный upload-код в тренировочных скриптах.

## 6. Командный процесс

1. `git pull` и проверка версии датасетов перед запуском.
2. Новая задача/гипотеза — PR с ревью.
3. Эксперимент — PR со спекой; запуск из коммита, не из грязного дерева.
4. Результаты — в ClearML; ссылка на task в PR/вердикте.
5. Вердикт — отдельный PR; один автор, один ревьюер.
6. После merge — `harness graph export` (или CI), обновление UI-снимка.

Роли для трёх человек: владелец задачи, автор эксперимента, ревьюер. Один
эксперимент не должен иметь двух авторов, одновременно пишущих вердикт.

## 7. Для AI-агентов

- Сначала читайте `clearml_ops_kit/docs/05-experiment-harness.md`,
  `research/README.md` и `clearml_ops_kit/dsh-plugins/experiment-harness/README.md`.
- Не создавайте сущности обходными путями; используйте `/harness` или
  `scripts/harness.py`.
- Не коммитьте `data/`, `.harness/`, `runs/`, секреты и большие артефакты.
- Не меняйте чужие вердикты и гипотезы без явного запроса.
- Не запускайте обучение без спеки, гипотезы и датасетов.
- Перед `run` проверьте `structure`; после `run` — `graph` и `status`.
- Если не хватает доступа/ключа — сообщите, какой именно ключ нужен и где
  он должен лежать (env), не просите присылать секрет в чат.

## 8. Definition of done

- Задача, гипотеза и эксперимент связаны и видны в `graph.json`.
- У прогона есть ClearML task, метрики по эпохам, код/конфиг и датасеты.
- Вердикт и вывод записаны; гипотеза обновлена.
- Датасет зарегистрирован с таблицей, хешем и превью.
- `harness status` и `/harness structure` не показывают ошибок.
