#Requires -Version 5.1
<#
.SYNOPSIS
    Скачивает каталог data/ проекта bfm_psf_ir из Yandex Object Storage на Windows.

.DESCRIPTION
    Тянет объекты из s3://<Bucket>/<Prefix>/ (по умолчанию bfm-deconv / bfm_psf_ir/data)
    в локальный каталог через `aws s3 sync --size-only`, поэтому повторный запуск
    докачивает только недостающее и не перекачивает уже скачанное.

    После синка сверяет число объектов и суммарный объём каждого подкаталога
    с эталоном из expected_manifest.json (лежит рядом со скриптом).

    Секреты не сохраняются на диск: ключи берутся из переменных окружения,
    из -AccessKey/-SecretKey, из профиля AWS (-AwsProfile) или запрашиваются
    интерактивно (Read-Host -AsSecureString) и живут только в памяти процесса.

.PARAMETER Destination
    Куда качать. По умолчанию .\data в текущем каталоге.

.PARAMETER Only
    Подмножество подкаталогов, например -Only processed/minibench,raw/div2k_val.
    Без параметра качается всё, что есть в манифесте.

.PARAMETER AwsProfile
    Имя профиля из %USERPROFILE%\.aws\credentials.

.PARAMETER AccessKey
    Access key id. В интерактиве не используйте: попадёт в историю PowerShell.
    Предпочтительнее переменные окружения или профиль.

.PARAMETER Concurrency
    s3.max_concurrent_requests (по умолчанию 48). На медленном канале снижайте до 8-16.

.PARAMETER SkipVerify
    Не сверять результат с манифестом.

.PARAMETER DeepVerify
    Сверять не только итоги, но и каждый файл (размер) по листингу S3.

.PARAMETER Checksum
    Дополнительно сверять md5 (ETag) каждого файла: один запрос head-object на файл,
    поэтому число файлов ограничено (см. -Only).

.PARAMETER VerifyOnly
    Ничего не качать, только сверить уже скачанное.

.PARAMETER ListOnly
    Показать, что лежит в бакете согласно манифесту, и выйти (сеть не нужна).

.PARAMETER InstallAws
    Попытаться установить AWS CLI через winget, если его нет.

.PARAMETER Yes
    Не задавать уточняющих вопросов.

.EXAMPLE
    .\Download-BfmData.ps1 -Destination D:\datasets\bfm_psf_ir\data

.EXAMPLE
    $env:AWS_ACCESS_KEY_ID='...'; $env:AWS_SECRET_ACCESS_KEY='...'
    .\Download-BfmData.ps1 -Only processed/image_corpus_256 -Destination D:\bfm\data

.EXAMPLE
    .\Download-BfmData.ps1 -VerifyOnly -Destination D:\bfm\data -DeepVerify

.NOTES
    Скрипт идемпотентен: прерванный запуск можно повторить, лишнего не скачается.
#>
[CmdletBinding()]
param(
    [string]$Destination = (Join-Path (Get-Location).Path 'data'),

    [string]$Bucket = 'bfm-deconv',
    [string]$Prefix = 'bfm_psf_ir/data',
    [string]$Endpoint = 'https://s3.yandexcloud.net',
    [string]$Region = 'ru-central1',

    [string[]]$Only = @(),

    [string]$ManifestPath = '',

    [string]$AwsProfile = '',
    [string]$AccessKey = '',
    [string]$SecretKey = '',

    [int]$Concurrency = 48,
    [int]$HeartbeatSeconds = 15,

    [switch]$SkipVerify,
    [switch]$DeepVerify,
    [switch]$Checksum,
    [switch]$VerifyOnly,
    [switch]$ListOnly,
    [switch]$InstallAws,
    [switch]$Yes,
    [switch]$NoHeartbeat
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------- утилиты ----

function Write-Step {
    param([string]$Message)
    Write-Host ''
    Write-Host "== $Message" -ForegroundColor Cyan
}

function Write-Info { param([string]$Message) Write-Host "   $Message" }
function Write-Ok { param([string]$Message) Write-Host "   [+] $Message" -ForegroundColor Green }
function Write-Warn2 { param([string]$Message) Write-Host "   [!] $Message" -ForegroundColor Yellow }
function Write-Fail { param([string]$Message) Write-Host "   [x] $Message" -ForegroundColor Red }

function Format-Bytes {
    param([double]$Bytes)
    $units = @('B', 'KiB', 'MiB', 'GiB', 'TiB')
    $value = $Bytes
    $idx = 0
    while ($value -ge 1024 -and $idx -lt ($units.Count - 1)) {
        $value = $value / 1024
        $idx++
    }
    if ($idx -eq 0) { return ('{0:N0} {1}' -f $Bytes, $units[$idx]) }
    return ('{0:N1} {1}' -f $value, $units[$idx])
}

function Format-Count {
    param([long]$Count)
    $text = '{0:N0}' -f $Count
    return $text.Replace([string][char]0x00A0, ' ').Replace([string][char]0x202F, ' ')
}

function Resolve-FullPath {
    param([string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path)) { return $Path }
    try {
        # разворачивает относительно текущей локации PowerShell и понимает ".."
        $unresolved = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
    }
    catch {
        throw ("не удалось разобрать путь '{0}': {1}" -f $Path, $_.Exception.Message)
    }
    return [System.IO.Path]::GetFullPath($unresolved)
}

$script:AwsExe = $null
$script:TempFiles = New-Object 'System.Collections.Generic.List[string]'
$script:SavedEnv = @{}

function Set-ProcessEnv {
    param([string]$Name, [string]$Value)
    if (-not $script:SavedEnv.ContainsKey($Name)) {
        $script:SavedEnv[$Name] = [System.Environment]::GetEnvironmentVariable($Name, 'Process')
    }
    [System.Environment]::SetEnvironmentVariable($Name, $Value, 'Process')
}

function Restore-ProcessEnv {
    foreach ($name in @($script:SavedEnv.Keys)) {
        [System.Environment]::SetEnvironmentVariable($name, $script:SavedEnv[$name], 'Process')
    }
    $script:SavedEnv.Clear()
}

function Remove-TempFiles {
    foreach ($path in @($script:TempFiles)) {
        if (Test-Path -LiteralPath $path) {
            Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
        }
    }
    $script:TempFiles.Clear()
}

function Read-SecretString {
    param([string]$PromptText)
    $secure = Read-Host -Prompt $PromptText -AsSecureString
    $bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        return [System.Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    }
    finally {
        [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
}

function Measure-LocalFiles {
    param([string]$Path)
    $count = [long]0
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) { return $count }
    try {
        $iterator = [System.IO.Directory]::EnumerateFiles($Path, '*', [System.IO.SearchOption]::AllDirectories)
        foreach ($item in $iterator) { $count++ }
    }
    catch {
        Write-Warn2 "не удалось до конца прочитать $Path : $($_.Exception.Message)"
    }
    return $count
}

function Measure-LocalBytes {
    param([string]$Path)
    $bytes = [long]0
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) { return $bytes }
    $iterator = [System.IO.Directory]::EnumerateFiles($Path, '*', [System.IO.SearchOption]::AllDirectories)
    foreach ($file in $iterator) {
        try { $bytes += (New-Object System.IO.FileInfo $file).Length } catch { }
    }
    return $bytes
}

function Measure-LocalItem {
    param([string]$Path)
    $files = [long]0
    $bytes = [long]0
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        return @{ Files = [long]1; Bytes = [long](New-Object System.IO.FileInfo $Path).Length }
    }
    if (Test-Path -LiteralPath $Path -PathType Container) {
        $files = Measure-LocalFiles $Path
        $bytes = Measure-LocalBytes $Path
    }
    return @{ Files = $files; Bytes = $bytes }
}

# ------------------------------------------------------------ aws cli tool ----

function Resolve-AwsCli {
    # Get-Command может вернуть несколько aws (два aws.exe в PATH) - берём первый,
    # иначе в $script:AwsExe окажется массив и вызов упадёт
    $commands = @(Get-Command aws -CommandType Application -ErrorAction SilentlyContinue)
    if ($commands.Count -gt 0) { return $commands[0].Source }

    $roots = @()
    if ($env:ProgramFiles) { $roots += $env:ProgramFiles }
    $programFilesX86 = [System.Environment]::GetEnvironmentVariable('ProgramFiles(x86)', 'Process')
    if ($programFilesX86) { $roots += $programFilesX86 }
    if ($env:LOCALAPPDATA) { $roots += (Join-Path $env:LOCALAPPDATA 'Programs') }

    foreach ($root in $roots) {
        $candidate = Join-Path $root 'Amazon\AWSCLIV2\aws.exe'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    return $null
}

function Install-AwsCli {
    $winget = Get-Command winget -CommandType Application -ErrorAction SilentlyContinue
    if (-not $winget) {
        throw 'winget не найден. Установите AWS CLI вручную: https://aws.amazon.com/cli/ (MSI Windows x64).'
    }
    Write-Info 'ставлю AWS CLI через winget (Amazon.AWSCLI)...'
    & $winget.Source install --id Amazon.AWSCLI -e --source winget --accept-source-agreements --accept-package-agreements
    if ($LASTEXITCODE -ne 0) {
        throw "winget вернул код $LASTEXITCODE. Поставьте AWS CLI вручную: https://aws.amazon.com/cli/"
    }
}

function Invoke-Aws {
    param(
        [string[]]$Arguments,
        [switch]$AllowFailure
    )
    $output = & $script:AwsExe @Arguments 2>&1
    $code = $LASTEXITCODE
    if ($code -ne 0 -and -not $AllowFailure) {
        $text = ($output | Out-String).Trim()
        throw ("aws {0} завершился с кодом {1}`n{2}" -f ($Arguments -join ' '), $code, $text)
    }
    return @{ ExitCode = $code; Output = @($output) }
}

function New-AwsConfigFile {
    param(
        [string]$ProfileName,
        [int]$MaxConcurrentRequests
    )

    $sourcePath = $env:AWS_CONFIG_FILE
    if ([string]::IsNullOrEmpty($sourcePath)) {
        $sourcePath = Join-Path ([System.Environment]::GetFolderPath('UserProfile')) '.aws\config'
    }

    $lines = @()
    if (Test-Path -LiteralPath $sourcePath -PathType Leaf) {
        $lines = @(Get-Content -LiteralPath $sourcePath -Encoding UTF8)
    }

    $header = '[default]'
    if (-not [string]::IsNullOrEmpty($ProfileName)) { $header = "[profile $ProfileName]" }

    # только ключи, которые поддерживает новый 'crt' transfer-клиент AWS CLI v2
    # (max_queue_size он игнорирует и печатает warning)
    $tuning = @(
        's3 =',
        ('    max_concurrent_requests = {0}' -f $MaxConcurrentRequests),
        '    multipart_threshold = 64MB',
        '    multipart_chunksize = 64MB'
    )

    $headerIndex = -1
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i].Trim() -ieq $header) { $headerIndex = $i; break }
    }

    $alreadyTuned = $false
    if ($headerIndex -ge 0) {
        for ($j = $headerIndex + 1; $j -lt $lines.Count; $j++) {
            $trimmed = $lines[$j].Trim()
            if ($trimmed.StartsWith('[')) { break }
            if ($trimmed -match '^s3\s*=') { $alreadyTuned = $true; break }
        }
    }

    if ($headerIndex -lt 0) {
        $lines = @($lines) + @('', $header) + $tuning
    }
    elseif (-not $alreadyTuned) {
        $before = @()
        if ($headerIndex -gt 0) { $before = $lines[0..($headerIndex - 1)] }
        $after = @()
        if (($headerIndex + 1) -lt $lines.Count) { $after = $lines[($headerIndex + 1)..($lines.Count - 1)] }
        $lines = @($before) + @($lines[$headerIndex]) + $tuning + @($after)
    }
    else {
        Write-Warn2 ("в $sourcePath для $header уже есть секция s3 - -Concurrency не применится")
    }

    $tempPath = Join-Path ([System.IO.Path]::GetTempPath()) ('bfm-aws-config-' + [Guid]::NewGuid().ToString('N') + '.ini')
    Set-Content -LiteralPath $tempPath -Value $lines -Encoding Ascii
    $script:TempFiles.Add($tempPath)
    return $tempPath
}

# -------------------------------------------------------------- манифест ----

function Read-Manifest {
    param([string]$ExplicitPath)

    $candidates = @()
    if (-not [string]::IsNullOrEmpty($ExplicitPath)) { $candidates += $ExplicitPath }
    if ($PSScriptRoot) { $candidates += (Join-Path $PSScriptRoot 'expected_manifest.json') }
    $candidates += (Join-Path (Get-Location).Path 'expected_manifest.json')

    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return (Get-Content -LiteralPath $candidate -Raw -Encoding UTF8 | ConvertFrom-Json)
        }
    }
    return $null
}

function Select-Targets {
    param($Manifest, [string[]]$Requested)

    $all = @($Manifest.prefixes)
    if ($Requested.Count -eq 0) {
        return @($all | Where-Object { [long]$_.objects -gt 0 })
    }

    $selected = @()
    $flat = @()
    foreach ($item in $Requested) {
        # при запуске через -File (из .cmd) "a,b" приходит одной строкой - режем и так
        foreach ($piece in ($item -split ',')) {
            if (-not [string]::IsNullOrWhiteSpace($piece)) { $flat += $piece }
        }
    }

    foreach ($item in $flat) {
        $clean = $item.Trim().Trim('/').Replace('\', '/')
        $found = @($all | Where-Object { $_.path -eq $clean })
        if ($found.Count -eq 0) {
            $known = ($all | ForEach-Object { '     ' + $_.path }) -join "`n"
            throw ("неизвестный подкаталог '{0}'. Известные:`n{1}" -f $clean, $known)
        }
        $selected += $found[0]
    }
    return $selected
}

# ------------------------------------------------------------------ sync ----

function Start-CliProcess {
    param(
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$WorkingDirectory
    )

    # System.Diagnostics.Process вместо Start-Process: у объекта от -PassThru
    # в PowerShell 5.1 ExitCode часто остаётся $null, и успешный синк
    # помечался бы как проваленный.
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $FilePath
    $info.Arguments = ($Arguments -join ' ')
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    # без этого PowerShell 5.1 декодирует вывод дочернего процесса кодировкой консоли
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $info.StandardOutputEncoding = $utf8
    $info.StandardErrorEncoding = $utf8
    if (-not [string]::IsNullOrEmpty($WorkingDirectory)) { $info.WorkingDirectory = $WorkingDirectory }

    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $info
    if (-not $process.Start()) { throw "не удалось запустить $FilePath" }

    return @{
        Process = $process
        StdOut  = $process.StandardOutput.ReadToEndAsync()
        StdErr  = $process.StandardError.ReadToEndAsync()
    }
}

function Invoke-S3SyncWithProgress {
    param(
        [string]$S3Uri,
        [string]$LocalPath,
        [long]$ExpectedObjects,
        [string]$LogDirectory
    )

    if (-not (Test-Path -LiteralPath $LocalPath -PathType Container)) {
        New-Item -ItemType Directory -Path $LocalPath -Force | Out-Null
    }

    $label = ($LocalPath -replace '[^\w\.\-]', '_')
    $stdOut = Join-Path $LogDirectory ($label + '.out.log')
    $stdErr = Join-Path $LogDirectory ($label + '.err.log')

    $arguments = @(
        's3', 'sync',
        ('"' + $S3Uri + '"'),
        ('"' + $LocalPath + '"'),
        '--size-only',
        '--only-show-errors'
    )

    Write-Info ("{0} -> {1}" -f $S3Uri, $LocalPath)
    $started = Start-CliProcess -FilePath $script:AwsExe -Arguments $arguments `
        -WorkingDirectory ([System.Environment]::CurrentDirectory)
    $process = $started.Process

    $lastCount = Measure-LocalFiles $LocalPath
    $lastTick = Get-Date

    while (-not $process.HasExited) {
        if ($NoHeartbeat) {
            $process.WaitForExit()
            break
        }
        Start-Sleep -Seconds $HeartbeatSeconds
        $process.Refresh()
        if ($process.HasExited) { break }

        $now = Get-Date
        $current = Measure-LocalFiles $LocalPath
        $delta = $current - $lastCount
        $elapsed = ($now - $lastTick).TotalSeconds
        if ($elapsed -le 0) { $elapsed = 1 }
        $rate = $delta / $elapsed

        if ($ExpectedObjects -gt 0) {
            $percent = [Math]::Min(100.0, 100.0 * $current / [Math]::Max($ExpectedObjects, 1))
            $etaText = 'n/a'
            if ($rate -gt 0 -and $ExpectedObjects -gt $current) {
                $eta = [TimeSpan]::FromSeconds(($ExpectedObjects - $current) / $rate)
                $etaText = ('{0:hh\:mm\:ss}' -f $eta)
            }
            Write-Host ("      {0} / {1} файлов ({2:N1}%), +{3} за {4:N0} c, ETA {5}" -f `
                    (Format-Count $current), (Format-Count $ExpectedObjects), $percent, (Format-Count ([long]$delta)), $elapsed, $etaText)
        }
        else {
            Write-Host ("      {0} файлов, +{1} за {2:N0} c" -f (Format-Count $current), (Format-Count ([long]$delta)), $elapsed)
        }

        $lastCount = $current
        $lastTick = $now
    }

    $process.WaitForExit()
    $exitCode = $process.ExitCode
    $finalCount = Measure-LocalFiles $LocalPath

    $stdoutText = ''
    $stderrText = ''
    try { $stdoutText = [string]$started.StdOut.Result } catch { }
    try { $stderrText = [string]$started.StdErr.Result } catch { }
    Set-Content -LiteralPath $stdOut -Value $stdoutText -Encoding UTF8
    Set-Content -LiteralPath $stdErr -Value $stderrText -Encoding UTF8

    # предупреждения aws (например про неподдерживаемые ключи конфига) - не ошибка
    foreach ($line in ($stderrText -split "`r?`n")) {
        if ($line -match '^\s*warning:') { Write-Warn2 $line.Trim() }
    }

    if ($null -eq $exitCode) {
        if ($ExpectedObjects -gt 0 -and $finalCount -ge $ExpectedObjects) {
            Write-Warn2 'aws не вернул код возврата, но файлов на диске столько же, сколько ожидалось - считаю синк успешным'
            $exitCode = 0
        }
        else {
            $exitCode = -1
        }
    }

    if ($exitCode -ne 0) {
        Write-Fail ("aws s3 sync завершился с кодом {0}: {1} файлов на диске" -f $exitCode, (Format-Count $finalCount))
        $tail = @($stderrText -split "`r?`n" | Where-Object { $_.Trim() -ne '' -and $_.Trim() -notmatch '^warning:' } | Select-Object -Last 10)
        foreach ($line in $tail) { Write-Host ("      " + $line) }
        if ($stdoutText.Trim()) {
            Write-Host ("      " + (($stdoutText -split "`r?`n" | Select-Object -Last 5) -join "`n      "))
        }
        throw ("скачивание прервано (код {0}). Логи: {1} , {2}" -f $exitCode, $stdOut, $stdErr)
    }

    Write-Ok ("готово: {0} файлов на диске" -f (Format-Count $finalCount))
    return @{ ExitCode = $exitCode; Files = $finalCount; StdOut = $stdOut; StdErr = $stdErr }
}

function Invoke-S3DownloadFile {
    param([string]$S3KeyUri, [string]$LocalPath)

    $parent = Split-Path -Parent $LocalPath
    if ($parent -and -not (Test-Path -LiteralPath $parent -PathType Container)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    $result = Invoke-Aws -Arguments @('s3', 'cp', $S3KeyUri, $LocalPath, '--only-show-errors') -AllowFailure
    if ($result.ExitCode -ne 0) {
        throw ("не удалось скачать {0}`n{1}" -f $S3KeyUri, (($result.Output | Out-String).Trim()))
    }
    Write-Ok ("{0} -> {1}" -f $S3KeyUri, $LocalPath)
}

# ------------------------------------------------------------- проверки ----

function Get-S3PrefixStats {
    param([string]$S3Uri)

    $result = Invoke-Aws -Arguments @('s3', 'ls', $S3Uri, '--recursive', '--summarize')
    $objects = [long]-1
    $bytes = [long]-1

    foreach ($line in $result.Output) {
        $text = [string]$line
        if ($text -match 'Total Objects:\s*([\d\.,]+)') {
            $objects = [long]($Matches[1] -replace '[^\d]', '')
        }
        elseif ($text -match 'Total Size:\s*([\d\.,]+)') {
            $bytes = [long]($Matches[1] -replace '[^\d]', '')
        }
    }
    return @{ Objects = $objects; Bytes = $bytes }
}

function Get-S3FileSizes {
    param([string]$S3Uri)

    $result = Invoke-Aws -Arguments @('s3', 'ls', $S3Uri, '--recursive')
    $map = @{}
    foreach ($line in $result.Output) {
        $text = [string]$line
        if ($text -match '^\s*\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+(\d+)\s+(.+)$') {
            $map[$Matches[2]] = [long]$Matches[1]
        }
    }
    return $map
}

function Get-Md5 {
    param([string]$Path)
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        $md5 = [System.Security.Cryptography.MD5]::Create()
        try {
            $hash = $md5.ComputeHash($stream)
        }
        finally {
            $md5.Dispose()
        }
        return ([System.BitConverter]::ToString($hash) -replace '-', '').ToLowerInvariant()
    }
    finally {
        $stream.Dispose()
    }
}

function Test-DownloadedPrefix {
    param(
        $Target,
        [string]$S3Uri,
        [string]$LocalPath,
        [int]$Index,
        [int]$Total
    )

    Write-Host ("   [{0}/{1}] {2}" -f $Index, $Total, $Target.path) -NoNewline

    $stats = Get-S3PrefixStats -S3Uri $S3Uri
    $local = Measure-LocalItem -Path $LocalPath

    $report = [pscustomobject]@{
        Path   = $Target.path
        Remote = [long]$stats.Objects
        Local  = [long]$local.Files
        Bytes  = [long]$local.Bytes
        Ok     = $false
        Detail = ''
    }

    $remoteMatches = ($stats.Objects -eq [long]$Target.objects) -and ($stats.Bytes -eq [long]$Target.bytes)
    $localMatches = ($report.Local -eq [long]$Target.objects)

    if (-not $remoteMatches) {
        $report.Detail = ('в бакете {0} объектов / {1}, в манифесте {2} / {3}' -f `
                $stats.Objects, (Format-Bytes $stats.Bytes), $Target.objects, (Format-Bytes ([double]$Target.bytes)))
    }
    elseif (-not $localMatches) {
        $report.Detail = ('на диске {0} файлов, в бакете {1}' -f (Format-Count $report.Local), (Format-Count ([long]$Target.objects)))
    }
    else {
        $report.Ok = $true
        $report.Detail = ('{0} файлов, {1}' -f (Format-Count $report.Local), (Format-Bytes $report.Bytes))
    }

    if ($report.Ok) { Write-Host '  OK' -ForegroundColor Green }
    else { Write-Host '  MISMATCH' -ForegroundColor Red }

    return $report
}

function Test-DeepVerify {
    param($Target, [string]$S3Uri, [string]$KeyBase, [string]$LocalPath)

    $remote = Get-S3FileSizes -S3Uri $S3Uri
    $problems = New-Object 'System.Collections.Generic.List[string]'
    $checked = 0

    if (-not (Test-Path -LiteralPath $LocalPath)) {
        $problems.Add("нет локально: $LocalPath")
        return @{ Checked = 0; Mismatches = @($problems) }
    }

    if (Test-Path -LiteralPath $LocalPath -PathType Leaf) {
        $size = (New-Object System.IO.FileInfo $LocalPath).Length
        $checked = 1
        if (-not $remote.ContainsKey($KeyBase)) {
            $problems.Add("нет в бакете: $KeyBase")
        }
        elseif ($remote[$KeyBase] -ne $size) {
            $problems.Add(("размер {0} != {1}: {2}" -f $size, $remote[$KeyBase], $KeyBase))
        }
        return @{ Checked = $checked; Mismatches = @($problems) }
    }

    $localRoot = (Resolve-Path -LiteralPath $LocalPath).Path.TrimEnd('\', '/')
    foreach ($file in [System.IO.Directory]::EnumerateFiles($localRoot, '*', [System.IO.SearchOption]::AllDirectories)) {
        $relative = $file.Substring($localRoot.Length).TrimStart('\', '/').Replace('\', '/')
        $key = $KeyBase + '/' + $relative
        $size = (New-Object System.IO.FileInfo $file).Length
        $checked++

        if (-not $remote.ContainsKey($key)) {
            $problems.Add("нет в бакете: $relative")
        }
        elseif ($remote[$key] -ne $size) {
            $problems.Add(("размер {0} != {1}: {2}" -f $size, $remote[$key], $relative))
        }
        if ($problems.Count -gt 50) { break }
    }

    # локальных файлов меньше, чем в бакете: что-то не докачалось
    if ($problems.Count -eq 0 -and $remote.Count -ne $checked) {
        $problems.Add(("в бакете {0} файлов, локально {1}" -f $remote.Count, $checked))
    }
    return @{ Checked = $checked; Mismatches = @($problems) }
}

function Test-Checksums {
    param($Target, [string]$KeyBase, [string]$LocalPath, [int]$Limit)

    $problems = New-Object 'System.Collections.Generic.List[string]'
    $checked = 0
    $skippedMultipart = 0

    if (-not (Test-Path -LiteralPath $LocalPath)) {
        return @{ Checked = 0; Skipped = 0; Mismatches = @("нет локально: $LocalPath") }
    }

    # набираем не больше $Limit пар (файл, ключ), чтобы не держать в памяти 436k путей
    $candidates = New-Object 'System.Collections.Generic.List[object]'
    if (Test-Path -LiteralPath $LocalPath -PathType Leaf) {
        $candidates.Add([pscustomobject]@{ Path = $LocalPath; Key = $KeyBase })
    }
    else {
        $localRoot = (Resolve-Path -LiteralPath $LocalPath).Path.TrimEnd('\', '/')
        foreach ($file in [System.IO.Directory]::EnumerateFiles($localRoot, '*', [System.IO.SearchOption]::AllDirectories)) {
            $relative = $file.Substring($localRoot.Length).TrimStart('\', '/').Replace('\', '/')
            $candidates.Add([pscustomobject]@{ Path = $file; Key = ($KeyBase + '/' + $relative) })
            if ($candidates.Count -ge $Limit) { break }
        }
    }

    foreach ($candidate in $candidates) {
        if ($checked -ge $Limit) { break }
        $file = $candidate.Path
        $key = $candidate.Key

        $head = Invoke-Aws -Arguments @('s3api', 'head-object', '--bucket', $Bucket, '--key', $key, '--query', 'ETag', '--output', 'text') -AllowFailure
        if ($head.ExitCode -ne 0) {
            $problems.Add("head-object не удался: $key")
            continue
        }
        $etag = ([string](($head.Output | Out-String))).Trim().Trim('"').ToLowerInvariant()
        if ($etag.Length -ne 32) {
            $skippedMultipart++
            continue
        }
        $localMd5 = Get-Md5 $file
        $checked++
        if ($localMd5 -ne $etag) { $problems.Add("md5 не совпал: $key") }
        if ($problems.Count -gt 50) { break }
    }
    return @{ Checked = $checked; Skipped = $skippedMultipart; Mismatches = @($problems) }
}

# ------------------------------------------------------------------ старт ----

$ScriptVersion = '1.4'
$exitCode = 0

try {
    # PowerShell не синхронизирует текущий каталог процесса с Set-Location,
    # а [System.IO.Directory]::EnumerateFiles и дочерний aws.exe используют
    # именно каталог процесса. Поэтому сразу переводим всё в абсолютные пути
    # (иначе -Destination ..\data уезжает в C:\Windows\data).
    $processCwd = [System.Environment]::CurrentDirectory
    $sessionCwd = (Get-Location).ProviderPath
    if ($processCwd -ne $sessionCwd) {
        [System.Environment]::CurrentDirectory = $sessionCwd
    }

    $Destination = Resolve-FullPath -Path $Destination
    if (-not [string]::IsNullOrEmpty($ManifestPath)) {
        $ManifestPath = Resolve-FullPath -Path $ManifestPath
    }

    Write-Step 'параметры'
    Write-Info ("версия   : {0}  ({1})" -f $ScriptVersion, $PSCommandPath)
    Write-Info ("bucket   : s3://{0}/{1}" -f $Bucket, $Prefix)
    Write-Info ("endpoint : {0}  ({1})" -f $Endpoint, $Region)
    Write-Info ("каталог  : {0}" -f $Destination)
    Write-Info ("текущий  : {0}" -f $sessionCwd)

    $manifest = Read-Manifest -ExplicitPath $ManifestPath
    $targets = @()
    $selObjects = [long]0
    $selBytes = [long]0

    if ($manifest) {
        $targets = @(Select-Targets -Manifest $manifest -Requested $Only)
        if ($targets.Count -eq 0) { throw 'не выбрано ни одного подкаталога' }
        foreach ($target in $targets) {
            $selObjects += [long]$target.objects
            $selBytes += [long]$target.bytes
        }
        Write-Info ("выбрано  : {0} шт., {1} файлов, {2}" -f $targets.Count, (Format-Count $selObjects), (Format-Bytes ([double]$selBytes)))
    }
    else {
        Write-Warn2 'expected_manifest.json не найден (ни рядом со скриптом, ни в текущем каталоге)'
        if ($Only.Count -gt 0) {
            throw 'без манифеста -Only не работает: положите expected_manifest.json рядом со скриптом (или укажите -ManifestPath)'
        }
        if ($ListOnly) {
            throw 'для -ListOnly нужен expected_manifest.json (или -ManifestPath)'
        }
        Write-Warn2 'качаю весь префикс целиком, без сверки с эталоном'
    }

    if ($ListOnly) {
        Write-Step 'содержимое бакета (по манифесту)'
        foreach ($item in @($manifest.prefixes)) {
            Write-Host ("   {0,-34} {1,9} файлов  {2,12}" -f $item.path, (Format-Count ([long]$item.objects)), (Format-Bytes ([double]$item.bytes)))
        }
        Write-Host ("   {0,-34} {1,9} файлов  {2,12}" -f 'ИТОГО', (Format-Count ([long]$manifest.totals.objects)), (Format-Bytes ([double]$manifest.totals.bytes)))
        if (@($manifest.empty_dirs).Count -gt 0) {
            Write-Info ("пустые каталоги (в S3 их нет): {0}" -f (@($manifest.empty_dirs) -join ', '))
        }
        return
    }

    Write-Step 'aws cli'
    $script:AwsExe = Resolve-AwsCli
    if (-not $script:AwsExe -and $InstallAws) {
        Install-AwsCli
        $script:AwsExe = Resolve-AwsCli
    }
    if (-not $script:AwsExe) {
        throw 'AWS CLI не найден. Поставьте его: winget install --id Amazon.AWSCLI -e   (или MSI с https://aws.amazon.com/cli/)'
    }
    $versionText = ((& $script:AwsExe --version 2>&1) | Out-String).Trim()
    Write-Ok ("{0}  ({1})" -f $script:AwsExe, $versionText)

    Write-Step 'учётные данные'
    $credSource = ''
    if (-not [string]::IsNullOrEmpty($AccessKey) -and -not [string]::IsNullOrEmpty($SecretKey)) {
        Set-ProcessEnv 'AWS_ACCESS_KEY_ID' $AccessKey
        Set-ProcessEnv 'AWS_SECRET_ACCESS_KEY' $SecretKey
        $credSource = '-AccessKey/-SecretKey (не рекомендуется: остаётся в истории команд)'
    }
    elseif (-not [string]::IsNullOrEmpty($AccessKey) -or -not [string]::IsNullOrEmpty($SecretKey)) {
        throw 'нужно передать и -AccessKey, и -SecretKey (или ни одного)'
    }
    elseif ($env:AWS_ACCESS_KEY_ID -and $env:AWS_SECRET_ACCESS_KEY) {
        $credSource = 'переменные окружения AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY'
    }
    elseif (-not [string]::IsNullOrEmpty($AwsProfile)) {
        Set-ProcessEnv 'AWS_PROFILE' $AwsProfile
        $credSource = "профиль AWS '$AwsProfile'"
    }
    elseif ($Yes) {
        throw 'ключей нет, а -Yes запрещает интерактивный ввод. Задайте $env:AWS_ACCESS_KEY_ID / $env:AWS_SECRET_ACCESS_KEY или -AwsProfile.'
    }
    else {
        Write-Info 'ключей нет - спрошу интерактивно (ввод не отображается и никуда не пишется)'
        $AccessKey = Read-SecretString 'Access key id'
        $SecretKey = Read-SecretString 'Secret access key'
        if ([string]::IsNullOrEmpty($AccessKey) -or [string]::IsNullOrEmpty($SecretKey)) { throw 'ключи не введены' }
        Set-ProcessEnv 'AWS_ACCESS_KEY_ID' $AccessKey
        Set-ProcessEnv 'AWS_SECRET_ACCESS_KEY' $SecretKey
        $credSource = 'интерактивный ввод'
    }
    Write-Ok "источник: $credSource"

    Set-ProcessEnv 'AWS_DEFAULT_REGION' $Region
    Set-ProcessEnv 'AWS_ENDPOINT_URL' $Endpoint
    Set-ProcessEnv 'AWS_EC2_METADATA_DISABLED' 'true'
    Set-ProcessEnv 'AWS_PAGER' ''
    Set-ProcessEnv 'AWS_RETRY_MODE' 'standard'
    Set-ProcessEnv 'AWS_MAX_ATTEMPTS' '10'
    Set-ProcessEnv 'AWS_CONFIG_FILE' (New-AwsConfigFile -ProfileName $AwsProfile -MaxConcurrentRequests $Concurrency)

    Write-Step 'проверка доступа'
    $probe = Invoke-Aws -Arguments @('s3', 'ls', ('s3://{0}/{1}/' -f $Bucket, $Prefix), '--summarize') -AllowFailure
    if ($probe.ExitCode -ne 0) {
        throw ("нет доступа к s3://{0}/{1}:`n{2}" -f $Bucket, $Prefix, (($probe.Output | Out-String).Trim()))
    }
    Write-Ok 'доступ есть'

    if (-not $VerifyOnly) {
        Write-Step 'скачивание'
        $logDir = Join-Path ([System.IO.Path]::GetTempPath()) ('bfm-s3-logs-' + [Guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $logDir -Force | Out-Null
        Write-Info ("логи: {0}" -f $logDir)

        $started = Get-Date
        if (-not $manifest) {
            # без манифеста: один синк всего префикса, без ожидаемых счётчиков
            Invoke-S3SyncWithProgress -S3Uri ('s3://{0}/{1}' -f $Bucket, $Prefix) `
                -LocalPath $Destination -ExpectedObjects ([long]0) -LogDirectory $logDir | Out-Null
        }
        else {
            foreach ($target in $targets) {
            $relative = $target.path.Replace('/', [System.IO.Path]::DirectorySeparatorChar)
            $localPath = Join-Path $Destination $relative
            $s3Uri = ('s3://{0}/{1}/{2}' -f $Bucket, $Prefix, $target.path)

            $isFile = $false
            if ($target.PSObject.Properties.Name -contains 'file') { $isFile = [bool]$target.file }
            if (-not $isFile -and (Split-Path -Leaf $target.path).Contains('.')) { $isFile = $true }

            if ($isFile) {
                Invoke-S3DownloadFile -S3KeyUri $s3Uri -LocalPath $localPath
            }
            else {
                Invoke-S3SyncWithProgress -S3Uri $s3Uri -LocalPath $localPath -ExpectedObjects ([long]$target.objects) -LogDirectory $logDir | Out-Null
            }
            }
        }
        $spent = (Get-Date) - $started
        Write-Ok ("скачивание заняло {0:hh\:mm\:ss}" -f $spent)
    }

    if ($SkipVerify) {
        Write-Step 'итог'
        Write-Ok 'скачивание завершено, сверка пропущена (-SkipVerify)'
        return
    }

    if (-not $manifest) {
        Write-Step 'итог'
        Write-Ok 'скачано (сверка недоступна: рядом нет expected_manifest.json)'
        Write-Info 'положите expected_manifest.json рядом со скриптом и запустите с -VerifyOnly'
        $resolvedSimple = Resolve-Path -LiteralPath $Destination -ErrorAction SilentlyContinue
        if ($resolvedSimple) { Write-Info ("каталог: {0}" -f $resolvedSimple.Path) }
        return
    }

    Write-Step 'сверка с эталоном'
    $reports = @()
    $verifyTargets = @($targets | Where-Object { [long]$_.objects -gt 0 })
    $index = 0
    foreach ($target in $verifyTargets) {
        $index++
        $relative = $target.path.Replace('/', [System.IO.Path]::DirectorySeparatorChar)
        $localPath = Join-Path $Destination $relative
        $s3Uri = ('s3://{0}/{1}/{2}' -f $Bucket, $Prefix, $target.path)
        $reports += Test-DownloadedPrefix -Target $target -S3Uri $s3Uri -LocalPath $localPath -Index $index -Total $verifyTargets.Count
    }

    if ($DeepVerify -or $Checksum) {
        Write-Step 'пофайловая сверка'
        $checksumLimit = 500
        foreach ($target in $verifyTargets) {
            $relative = $target.path.Replace('/', [System.IO.Path]::DirectorySeparatorChar)
            $localPath = Join-Path $Destination $relative
            $s3Uri = ('s3://{0}/{1}/{2}' -f $Bucket, $Prefix, $target.path)
            $keyBase = ('{0}/{1}' -f $Prefix, $target.path)

            if ($DeepVerify) {
                $deep = Test-DeepVerify -Target $target -S3Uri $s3Uri -KeyBase $keyBase -LocalPath $localPath
                if (@($deep.Mismatches).Count -eq 0) {
                    Write-Ok ("{0}: размеры совпали ({1} файлов)" -f $target.path, (Format-Count ([long]$deep.Checked)))
                }
                else {
                    $exitCode = 1
                    Write-Fail ("{0}: расхождений {1}" -f $target.path, @($deep.Mismatches).Count)
                    @($deep.Mismatches) | Select-Object -First 10 | ForEach-Object { Write-Host "      $_" }
                }
            }
            if ($Checksum) {
                $sums = Test-Checksums -Target $target -KeyBase $keyBase -LocalPath $localPath -Limit $checksumLimit
                if (@($sums.Mismatches).Count -eq 0) {
                    Write-Ok ("{0}: md5 совпал ({1} файлов, multipart пропущено {2})" -f $target.path, (Format-Count ([long]$sums.Checked)), $sums.Skipped)
                }
                else {
                    $exitCode = 1
                    Write-Fail ("{0}: md5-расхождений {1}" -f $target.path, @($sums.Mismatches).Count)
                    @($sums.Mismatches) | Select-Object -First 10 | ForEach-Object { Write-Host "      $_" }
                }
            }
        }
    }

    Write-Step 'итог'
    $failed = @($reports | Where-Object { -not $_.Ok })
    foreach ($report in $reports) {
        $mark = 'OK  '
        if (-not $report.Ok) { $mark = 'FAIL'; $exitCode = 1 }
        Write-Host ("   {0} {1,-32} {2,9} файлов  {3,12}" -f $mark, $report.Path, (Format-Count ([long]$report.Local)), (Format-Bytes ([double]$report.Bytes)))
    }

    # типичный случай: качали в один каталог, а проверяем другой
    $suspicious = @($reports | Where-Object { -not $_.Ok -and $_.Remote -gt 0 -and $_.Local -lt ([long]$_.Remote / 2) })
    if ($suspicious.Count -gt 0) {
        Write-Host ''
        Write-Warn2 ("в '{0}' файлов в разы меньше, чем в бакете ({1} против {2})" -f `
                $suspicious[0].Path, (Format-Count ([long]$suspicious[0].Local)), (Format-Count ([long]$suspicious[0].Remote)))
        Write-Warn2 ("проверьте, что -Destination указывает на нужный каталог; сейчас: {0}" -f $Destination)
        Write-Info 'найти каталог с уже скачанными данными:'
        Write-Info '  Get-ChildItem <база> -Directory -Filter data -Recurse -Depth 2 | ForEach-Object { "{0} {1}" -f (Get-ChildItem $_.FullName -Recurse -File).Count, $_.FullName }'
    }

    Write-Host ''
    if ($failed.Count -eq 0) {
        Write-Ok ("всё совпало с эталоном: {0} файлов" -f (Format-Count $selObjects))
        Write-Info 'повторный запуск докачает недостающее (aws s3 sync --size-only)'
        $resolved = Resolve-Path -LiteralPath $Destination -ErrorAction SilentlyContinue
        if ($resolved) { Write-Info ("каталог: {0}" -f $resolved.Path) }
    }
    else {
        Write-Fail ("расхождения в {0} подкаталог(ах) - см. таблицу выше" -f $failed.Count)
        Write-Info 'частые причины: обрыв канала, антивирус на 400k мелких файлов, нехватка места'
    }
}
catch {
    Write-Fail $_.Exception.Message
    $exitCode = 1
}
finally {
    Restore-ProcessEnv
    Remove-TempFiles
}

exit $exitCode
