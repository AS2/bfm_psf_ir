---
name: rkit-clearml
description: Настроить и проверить связку rkit с ClearML и S3 (включая Yandex Object Storage) — cold start конфига, креды, offline-режим, синхронизация графа.
whenToUse: когда нужно подключить ClearML с нуля, задать S3-хранилище, проверить доступность или понять, почему прогон не попал в ClearML.
---

# ClearML и S3

## Холодный старт

Флагами:

```bash
rkit clearml init --project psf --bucket psf-artifacts --prefix psf
```

Или через env-файл (предпочтительно: ничего не остаётся в истории shell):

```bash
rkit clearml init --print-env-template > clearml.env
$EDITOR clearml.env
rkit clearml init --env-file clearml.env
```

Ключи env-файла: `CLEARML_API_HOST`, `CLEARML_WEB_HOST`, `CLEARML_FILES_HOST`, `CLEARML_API_ACCESS_KEY`, `CLEARML_API_SECRET_KEY`, `RKIT_PROJECT`, `RKIT_BUCKET`, `RKIT_PREFIX`, `RKIT_PROVIDER`, `RKIT_S3_HOST`, `RKIT_S3_REGION`, `RKIT_S3_ACCESS_KEY`, `RKIT_S3_SECRET_KEY`. Приоритет: флаг → env-файл → окружение → дефолт. `CHANGE_ME` считается незаполненным и отклоняется. Готовый пример — `scripts/clearml.env.example`, а `clearml.env` в `.gitignore`.

По умолчанию `--provider yandex`: подставляются `host=storage.yandexcloud.net` и `region=ru-central1`. Для другого S3 — `--provider aws|custom` и/или `--s3-host`, `--s3-region`. Для self-hosted ClearML — `--api-server`, `--web-server`, `--files-server` (по умолчанию SaaS-адреса `*.clear.ml`).

Секреты берутся из окружения или запрашиваются через `getpass`:

| Переменная | Что это |
|---|---|
| `CLEARML_API_ACCESS_KEY`, `CLEARML_API_SECRET_KEY` | доступ к ClearML API |
| `RKIT_S3_ACCESS_KEY`, `RKIT_S3_SECRET_KEY` | статический ключ сервисного аккаунта (Yandex — именно статический ключ, не IAM-токен) |

Не передавайте секреты аргументами — они останутся в истории shell. `--non-interactive` запрещает вопросы (только env/флаги), `--dry-run` печатает план без записи и маскирует значения.

Что записывается:

- `~/clearml.conf` (права `0600`), формат:

```
api {
    web_server: "http://<host>:8080"
    api_server: "http://<host>:8008"
    files_server: "http://<host>:8081"
    credentials {
        "access_key" = "<key>"
        "secret_key" = "<secret>"
    }
}
sdk {
    aws {
        s3 {
            key: ""
            secret: ""
            region: ""
            credentials: [
                {
                    host: "s3.yandexcloud.net"
                    region: "ru-central1"
                    key: "<s3-key>"
                    secret: "<s3-secret>"
                },
            ]
        }
        boto3 {
            pool_connections: 512
            max_multipart_concurrency: 16
        }
    }
}
```

Верхнеуровневые `key`/`secret`/`region` намеренно пустые: для не-AWS всё берётся из `credentials[]` по хосту. `boto3` — дефолтные лимиты пула.

- `.rkit/config.yaml`: `clearml.project`, `clearml.output_uri`, `enabled: true`. Для S3 с кастомным endpoint URI содержит хост: `s3://<host>/<bucket>/<prefix>/`; для AWS — `s3://<bucket>/<prefix>/`.

Существующий файл не перезаписывается без `--force`. Если конфигов несколько, используйте `--config-path` и `CLEARML_CONFIG_FILE`.

## Проверка

```bash
rkit clearml show            # маскированный отчёт: сервер, host, region, project, output_uri
./scripts/clearml-check.sh   # show + rkit sync
rkit run EXP-... -- python ...   # без --offline, Task должен появиться в UI
```

Ожидаемый результат `rkit run`: в `runs.jsonl` у прогона непустой `clearml_task_id`; в UI Task `EXP-.../<run_key>` с параметрами, скалярами и артефактами `run`, `metrics`, `log`.

## Yandex Object Storage

- `--bucket` — **только имя** бакета (`bfm-psf-bucket`), не URL. Хост входит в `output_uri` отдельным сегментом: `s3://s3.yandexcloud.net/bfm-psf-bucket/psf/` — ClearML сопоставляет креды по хосту в URI, и без него запрос ушёл бы в AWS. Поэтому `output_uri` собирается из `--s3-host` + имени бакета, а URL в `--bucket` отклоняется;
- хост — отдельно, в `--s3-host` или `sdk.aws.s3.credentials[].host`, без схемы и порта: `storage.yandexcloud.net`;
- регион — `ru-central1`;
- ключи — статические ключи сервисного аккаунта с ролью на бакет;
- `output_uri` указывает на `s3://<host>/<bucket>/<prefix>/` (AWS — без хоста), тот же префикс использует `rkit sync`;
- канонический хост — `storage.yandexcloud.net`; в старых конфигах встречается `s3.yandexcloud.net` (алиас для AWS SDK for .NET). Если инфраструктура уже настроена на него — `--s3-host s3.yandexcloud.net`.

## Правила

- Task создаёт только `rkit run`. Не вызывайте `Task.init` в скрипте эксперимента.
- `output_uri` должен указывать на S3, куда у процесса есть права записи.
- Креды не печатаются в логи, артефакты и отчёты; `rkit clearml show` и `--dry-run` маскируют их.
- Прогон без ClearML допустим: запись помечается `offline: true`, `rkit sync` догоняет позже. `--strict` превращает потерю связи в ошибку.

## Если не работает

- `clearml is not available` — SDK не установлен в окружение rkit: `./scripts/install.sh --with-clearml`.
- `clearml.project is not configured` — `rkit clearml init` или `RKIT_CLEARML_PROJECT`.
- `already exists` — конфиг уже есть; `--force` перезапишет, `--config-path` создаст отдельный.
- Task создаётся, но артефактов нет в S3 — проверьте `host`/`region` и права ключа на бакет.
