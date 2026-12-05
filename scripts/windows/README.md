# Скачивание `data/` из S3 на Windows

Скрипты для того, чтобы поднять локальную копию датасетов проекта `bfm_psf_ir`
на Windows-машине из Yandex Object Storage:

```
s3://bfm-deconv/bfm_psf_ir/data/   →   <Destination>\
```

Внутри — `processed/` (`image_corpus_256`, `psf_micro_grid_10k`, `minibench`)
и `raw/` (`div2k_train`, `div2k_val`, `celeba`, `iam_line`, `MANIFEST.json`).
Всего **447 842 объекта, 22.4 GiB** (23 999 509 343 байта).

| Файл | Что это |
|---|---|
| `Download-BfmData.ps1` | основной скрипт: синк + сверка с эталоном |
| `download-data.cmd` | обёртка для двойного клика и запуска из `cmd` |
| `Find-LocalData.ps1` | находит все локальные `data/` под папкой проекта и считает файлы (когда непонятно, куда шла загрузка) |
| `expected_manifest.json` | эталон: число объектов и байт по каждому подкаталогу |

Держите эти файлы рядом: скрипт ищет `expected_manifest.json` в своей папке.
Если он всё же скопирован в одиночку, скрипт не упадёт: скачает весь префикс
и предупредит, что сверки не будет (`-Only` в таком режиме не работает).

## Требования

* Windows 10/11, PowerShell 5.1 (встроенный) или PowerShell 7+.
* AWS CLI v2.
* Свободное место: **~25 ГБ** (данные плюс запас).

### Кодировка файла

`Download-BfmData.ps1` сохранён в **UTF-8 с BOM** — только так встроенный
PowerShell 5.1 читает кириллицу правильно. Если отредактировать файл в чём-то,
что сохранит его как ANSI или как UTF-8 **без** BOM, скрипт перестанет
разбираться: PS 5.1 прочитает UTF-8 байты как cp1251, и внутри строк появятся
«умные кавычки» — отсюда ошибки вида:

```
Непредвиденная лексема "РµРЅ. РЈСЃС‚Р°РЅРѕРІРёС‚Рµ AWS CLI..." в выражении или операторе
Отсутствует закрывающий знак "}" в блоке операторов
```

Лечение: пересохранить файл как «UTF-8 with BOM» (VS Code: *Change File
Encoding → UTF-8 with BOM*), либо просто взять файл из репозитория заново.
`download-data.cmd` при старте сам проверяет первые три байта и предупреждает,
если BOM пропал.

### AWS CLI

```powershell
winget install --id Amazon.AWSCLI -e
```

Или MSI с <https://aws.amazon.com/cli/>, либо `.\Download-BfmData.ps1 -InstallAws`
(скрипт сам вызовет winget, если `aws` не найден). Проверка: `aws --version`.

### Ключи доступа

Нужны static keys Yandex Object Storage (те же, что в `~/clearml.conf` в блоке
`sdk.aws.s3.credentials` на Linux-машине, либо из консоли Yandex Cloud:
*Object Storage → Access keys*).

Лучше завести **отдельный ключ только на чтение** этого бакета и не носить
рабочий ключ на ноутбук. Ключи не должны попадать в Git, в README и в чат.

## Быстрый старт

```powershell
# 1. ключи на текущую сессию PowerShell (в историю попадут строки — используйте
#    Read-Host, если это важно; см. «Безопасность»)
$env:AWS_ACCESS_KEY_ID     = '...'
$env:AWS_SECRET_ACCESS_KEY = '...'

# 2. скачать всё в D:\datasets\bfm_psf_ir\data
cd <этот каталог>
.\Download-BfmData.ps1 -Destination D:\datasets\bfm_psf_ir\data
```

Двойной клик по `download-data.cmd` сделает то же самое в `.\data` рядом со скриптом.

Если ключей в окружении нет, скрипт спросит их интерактивно (`Read-Host
-AsSecureString`, ввод не отображается и никуда не пишется).

### Если непонятно, куда уже качали

Первая строка шапки печатает версию и **полный путь** запущенного скрипта —
сразу видно, что вы запустили не старую копию:

```
== параметры
   версия   : 1.4  (...\scripts\windows\Download-BfmData.ps1)
   каталог  : C:\...\data
   текущий  : C:\...\scripts\windows
```

А этот помощник находит все локальные `data/` под папкой проекта и подсказывает,
какой из них самый полный:

```powershell
.\Find-LocalData.ps1
```

Дальше указывайте этот путь в `-Destination` **абсолютным**: `..\data` из разных
копий проекта даёт разные каталоги — на этом легко потерять уже скачанные 13 ГБ.

## Параметры

| Параметр | По умолчанию | Смысл |
|---|---|---|
| `-Destination` | `.\data` | куда качать |
| `-Only` | всё | подмножество: `-Only processed/minibench,raw/div2k_val` |
| `-ManifestPath` | рядом со скриптом | путь к `expected_manifest.json`, если он лежит в другом месте |
| `-Bucket` | `bfm-deconv` | бакет |
| `-Prefix` | `bfm_psf_ir/data` | префикс внутри бакета |
| `-Endpoint` | `https://s3.yandexcloud.net` | S3 endpoint |
| `-Region` | `ru-central1` | регион |
| `-AwsProfile` | — | профиль из `%USERPROFILE%\.aws\credentials` |
| `-AccessKey` / `-SecretKey` | — | явные ключи (не рекомендуется) |
| `-Concurrency` | `48` | `s3.max_concurrent_requests`; на слабом канале 8–16 |
| `-HeartbeatSeconds` | `15` | как часто печатать прогресс |
| `-VerifyOnly` | — | ничего не качать, только сверить |
| `-DeepVerify` | — | сверить размер каждого файла по листингу S3 |
| `-Checksum` | — | сверить md5 (ETag) файлов, до 500 на подкаталог |
| `-SkipVerify` | — | не сверять |
| `-ListOnly` | — | показать состав бакета по манифесту и выйти |
| `-InstallAws` | — | поставить AWS CLI через winget, если нет |
| `-NoHeartbeat` | — | без прогресса (тише в логах CI) |
| `-Yes` | — | без вопросов; запрещает интерактивный ввод ключей |

## Примеры

```powershell
# только корпус (самое тяжёлое: 436 642 файла, 12.2 GiB)
.\Download-BfmData.ps1 -Only processed/image_corpus_256 -Destination D:\bfm\data

# PSF-сетка + мини-бенч
.\Download-BfmData.ps1 -Only processed/psf_micro_grid_10k,processed/minibench -Destination D:\bfm\data

# посмотреть, что вообще бывает, без сети и без ключей
.\Download-BfmData.ps1 -ListOnly

# проверить уже скачанное (в т.ч. побитово, для маленького подмножества)
.\Download-BfmData.ps1 -VerifyOnly -Destination D:\bfm\data
.\Download-BfmData.ps1 -VerifyOnly -DeepVerify -Checksum -Only processed/minibench -Destination D:\bfm\data

# через профиль в ~/.aws/credentials
.\Download-BfmData.ps1 -AwsProfile bfm -Destination D:\bfm\data

# из cmd / bat-файла
download-data.cmd -Only raw/div2k_val -Destination D:\bfm\data
```

## Что происходит внутри

1. Читает `expected_manifest.json` и выбирает подкаталоги.
2. Проверяет доступ к `s3://<bucket>/<prefix>/` (`aws s3 ls --summarize`).
3. Качает `aws s3 sync --size-only` по подкаталогам, печатая прогресс
   (число файлов на диске / ожидаемое, скорость, ETA).
4. Сверяет для каждого подкаталога число объектов и байт в бакете с эталоном
   и число файлов на диске.
5. Печатает итоговую таблицу `OK/FAIL`; код возврата `0` только если всё сошлось.

`-Destination` можно задавать относительным (`..\data`): скрипт сразу переводит
его в абсолютный путь от текущего каталога. Это важно, потому что .NET-вызовы
(`Directory.EnumerateFiles`) и дочерний `aws.exe` считают относительные пути от
каталога процесса, а PowerShell — от своей текущей локации; без нормализации
`..\data` уезжает в `C:\Windows\data`.

Ключи живут только в переменных окружения процесса: скрипт выставляет
`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` (или `AWS_PROFILE`), а в `finally`
возвращает окружение как было и удаляет временный `aws config` из `%TEMP%`.

### Докачка

`aws s3 sync --size-only` идемпотентен: повторный запуск после обрыва докачает
только отсутствующие или неполные файлы, ничего не перекачивая заново.
Если файл повредился (размер не тот) — он будет скачан заново.

### Время

Упирается в канал и в количество мелких файлов (436 тыс. по ~30 КБ).
Для ориентира: на Linux-машине при ~9 МБ/с загрузка всех 23 ГБ заняла ~28 минут.
На Windows добавьте время на антивирус: исключение для каталога данных
(`Windows Security → Virus & threat protection → Exclusions → Folder`) ускоряет
синк в разы.

## Почему `aws s3 sync`, а не ClearML

ClearML Dataset с этими данными не регистрировался — в ClearML лежат прогоны и
метрики, а данные живут в объектном хранилище (см. `AGENTS.md`, раздел 1).
Поэтому штатный путь — `aws s3 sync` (то же, что `provider: s3` в харнессе).

Если понадобится ClearML-датасет, его нужно сначала создать на сервере
(`clearml-data create --project bfm_psf_ir --name bfm_psf_ir_data`), добавить
файлы и закрыть (`clearml-data close`), после чего на Windows:

```powershell
pip install clearml
$env:CLEARML_API_HOST = 'http://<server>:8008'
$env:CLEARML_WEB_HOST = 'http://<server>:8080'
$env:CLEARML_FILES_HOST = 'http://<server>:8081'
$env:CLEARML_API_ACCESS_KEY = '...'
$env:CLEARML_API_SECRET_KEY = '...'
clearml-data get --id <dataset-id> --copy D:\bfm\data
```

Пока такого датасета нет — вариант с `aws` короче и не требует ClearML-ключей.

## Если что-то пошло не так

| Симптом | Причина / что делать |
|---|---|
| `AccessDenied` / `403` | не те ключи, нет прав на бакет, либо ключ без доступа к `bfm-deconv` |
| `SignatureDoesNotMatch` | уехали часы на машине; синхронизируйте время (`w32tm /resync`) |
| `aws s3 sync завершился с кодом` **без числа** | старая версия: в PS 5.1 `Start-Process -PassThru` не отдаёт `ExitCode`. Обновите файл — теперь код печатается |
| `warning: ... 'crt' s3 transfer client ... max_queue_size` | безобидно: это предупреждение AWS CLI. В текущей версии ключ не пишется; предупреждения печатаются как `[!]` и не считаются ошибкой |
| `код 1` + `download failed ... Could not create directory` | нет прав на запись в каталог или на месте папки лежит файл; проверьте `-Destination` и антивирус |
| `MISMATCH`, файлов в разы меньше ожидаемого | `-Destination` указывает не туда (часто качали в один каталог, а проверяем другой). Скрипт теперь сам об этом пишет и предлагает команду поиска |
| синк упал почти в конце (99%) | просто запустите снова: `--size-only` докачает остаток |
| `Непредвиденная лексема "РµРЅ..."`, `Отсутствует закрывающий знак "}"` | файл прочитан как ANSI: потерялся UTF-8 BOM. См. «Кодировка файла» |
| `Не удалось найти часть пути "C:\Windows\data\..."` | старая версия скрипта с относительным `-Destination`; обновите файл или задайте абсолютный путь |
| `for -ListOnly / -Only нужен expected_manifest.json` | положите `expected_manifest.json` рядом со скриптом или укажите `-ManifestPath` |
| `aws` не найден | `winget install --id Amazon.AWSCLI -e`, затем новый терминал |
| очень медленно | антивирус на 436k файлов (исключение для каталога), `-Concurrency 16` на слабом канале |
| `No space left on device` | нужно ~25 ГБ свободно |
| расхождения после скачивания | запустите ещё раз: недокачанное докачается; затем `-VerifyOnly -DeepVerify` |
| прервали Ctrl+C | запустите заново, докачает с места обрыва |
| длинные пути | у нас короткие имена, но если меняли `-Destination` в глубокую папку — включите `LongPathsEnabled` |

Логи каждого подкаталога (`*.out.log` / `*.err.log`) скрипт кладёт в
`%TEMP%\bfm-s3-logs-<guid>\` и печатает путь.

## Безопасность

* Скрипт не пишет ключи на диск и не печатает их.
* `-AccessKey`/`-SecretKey` оставляют след в истории PowerShell; предпочтительнее
  `$env:...`, `-AwsProfile` или интерактивный ввод.
* Не коммитьте ключи в репозиторий: `.env` и `.scratch/` в `.gitignore`.

## Проверено

Скрипт прогнан на PowerShell 7.4 против реального бакета:
скачивание `processed/minibench` (288 файлов), повторный запуск без трафика,
`-VerifyOnly`, `-DeepVerify`, `-Checksum` (md5 совпал с ETag), обнаружение
повреждённого и удалённого файла, восстановление повторным синком,
`-AwsProfile`, `-ListOnly`, работа без `expected_manifest.json` (одиночный
файл `.ps1` в чужой папке), относительный `-Destination ..\..\data` из
вложенного каталога и код возврата `1` при ошибке.

Отдельно проверено на подставном `aws`, который печатает `warning:` и
возвращает заданный код: предупреждение выводится как `[!]` и не влияет на
итог, код `7` доезжает до сообщения `завершился с кодом 7` и `exit 1`,
`warning:` не дублируется в хвосте ошибок. Также проверены путь с пробелами
(`.scratch/space dir/data`) и ситуация с двумя `aws` в `PATH` (берётся первый).

Дополнительно проверена сверка на полном масштабе (447 842 объекта)
против локальной копии — расхождений нет.
