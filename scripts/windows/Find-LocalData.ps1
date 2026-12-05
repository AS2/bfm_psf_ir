#Requires -Version 5.1
<#
.SYNOPSIS
    Ищет локальные каталоги data/ (копии датасетов bfm_psf_ir) и считает в них файлы.

.DESCRIPTION
    Проходит по родительским каталогам (до 4 уровней вверх от места скрипта)
    и находит все папки с именем data, выводя число файлов и объём.
    Нужен, когда непонятно, в какой каталог шла загрузка: относительный
    -Destination от разных папок даёт разные места.

.EXAMPLE
    .\Find-LocalData.ps1

.EXAMPLE
    .\Find-LocalData.ps1 -Root "C:\Users\Alex Sachuk\Documents\Github" -Depth 3
#>
[CmdletBinding()]
param(
    [string]$Root = '',
    [int]$Depth = 3,
    [int]$ExpectedFiles = 447842
)

$ErrorActionPreference = 'Stop'

function Count-Tree {
    param([string]$Path)
    $files = [long]0
    $bytes = [long]0
    try {
        foreach ($file in [System.IO.Directory]::EnumerateFiles($Path, '*', [System.IO.SearchOption]::AllDirectories)) {
            $files++
            try { $bytes += (New-Object System.IO.FileInfo $file).Length } catch { }
        }
    }
    catch {
        Write-Host ("   [!] {0}: {1}" -f $Path, $_.Exception.Message) -ForegroundColor Yellow
    }
    return @{ Files = $files; Bytes = $bytes }
}

function Format-Size {
    param([double]$Bytes)
    if ($Bytes -ge 1GB) { return ('{0:N1} ГБ' -f ($Bytes / 1GB)) }
    if ($Bytes -ge 1MB) { return ('{0:N1} МБ' -f ($Bytes / 1MB)) }
    if ($Bytes -ge 1KB) { return ('{0:N0} КБ' -f ($Bytes / 1KB)) }
    return ('{0:N0} Б' -f $Bytes)
}

function Format-Count {
    param([long]$Count)
    $text = '{0:N0}' -f $Count
    return $text.Replace([string][char]0x00A0, ' ').Replace([string][char]0x202F, ' ')
}

if ([string]::IsNullOrEmpty($Root)) {
    $bases = @()
    $cursor = $PSScriptRoot
    for ($i = 0; $i -lt 4 -and $cursor; $i++) {
        $parent = Split-Path -Parent $cursor
        if ([string]::IsNullOrEmpty($parent)) { break }
        $bases += $parent
        $cursor = $parent
    }
}
else {
    $bases = @((Resolve-Path -LiteralPath $Root).ProviderPath)
}

$bases = @($bases | Select-Object -Unique)
Write-Host 'Ищу каталоги data/ в:' -ForegroundColor Cyan
foreach ($base in $bases) { Write-Host ("   {0}" -f $base) }

$found = @()
$seen = New-Object 'System.Collections.Generic.HashSet[string]'
foreach ($base in $bases) {
    if (-not (Test-Path -LiteralPath $base -PathType Container)) { continue }
    $dirs = @(Get-ChildItem -LiteralPath $base -Directory -Filter 'data' -Recurse -Depth $Depth -ErrorAction SilentlyContinue)
    foreach ($dir in $dirs) {
        $full = $dir.FullName
        if ($seen.Contains($full)) { continue }
        [void]$seen.Add($full)
        $counts = Count-Tree -Path $full
        $found += [pscustomobject]@{
            Path  = $full
            Files = $counts.Files
            Bytes = $counts.Bytes
            Note  = ''
        }
    }
}

if ($found.Count -eq 0) {
    Write-Host ''
    Write-Host 'Каталогов data/ не найдено - вероятно, данные ещё не скачаны.' -ForegroundColor Yellow
    Write-Host 'Запустить загрузку: .\Download-BfmData.ps1 -Destination <абсолютный путь>\data'
    exit 1
}

Write-Host ''
Write-Host ("Найдено {0} каталог(ов):" -f $found.Count) -ForegroundColor Cyan
foreach ($item in @($found | Sort-Object -Property Files -Descending)) {
    $note = ''
    if ($item.Files -eq $ExpectedFiles) { $note = 'полный набор' }
    elseif ($item.Files -gt 0) { $note = 'неполный' }
    Write-Host ("   {0,9} файлов  {1,9}  {2}  {3}" -f (Format-Count $item.Files), (Format-Size $item.Bytes), $note, $item.Path)
}

$best = @($found | Sort-Object -Property Files -Descending)[0]
Write-Host ''
if ($best.Files -eq $ExpectedFiles) {
    Write-Host ("Самый полный каталог: {0}" -f $best.Path) -ForegroundColor Green
}
else {
    Write-Host ("Самый полный каталог содержит {0} из {1} файлов: {2}" -f (Format-Count $best.Files), (Format-Count $ExpectedFiles), $best.Path) -ForegroundColor Yellow
}
Write-Host 'Дальше указывайте этот путь в -Destination (абсолютным), чтобы не качать дважды:'
Write-Host ('   .\Download-BfmData.ps1 -Destination "{0}"' -f $best.Path) -ForegroundColor Cyan
