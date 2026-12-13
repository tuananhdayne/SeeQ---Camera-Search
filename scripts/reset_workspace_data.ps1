<#
.SYNOPSIS
Remove old video/demo/evaluation data while retaining application code and models.
.DESCRIPTION
Without -Apply this only prints a deletion plan. With -Apply it also clears this
Compose project's Redis/Qdrant volumes if they exist. Project containers must be
stopped first. Source videos and old Word/CSV/PDF reports are permanently deleted.
#>
[CmdletBinding()]
param([switch]$Apply)

$ErrorActionPreference = 'Stop'
$cleanupRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot)).Path.TrimEnd('\')
foreach ($required in @('docker-compose.yml', 'src\config.py', '.env')) {
    if (-not (Test-Path -LiteralPath (Join-Path $cleanupRoot $required))) { throw 'Run this script from the original project checkout.' }
}

function Assert-WorkspaceTarget([string]$Target) {
    $resolved = (Resolve-Path -LiteralPath $Target).Path
    if (-not $resolved.StartsWith($cleanupRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Deletion target is outside the project: $resolved"
    }
    $item = Get-Item -LiteralPath $resolved -Force
    $items = @($item)
    if ($item.PSIsContainer) { $items += @(Get-ChildItem -LiteralPath $resolved -Recurse -Force) }
    foreach ($child in $items) {
        if ($child.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Refusing to follow a link/junction: $($child.FullName)" }
    }
}

$targets = @()
foreach ($relative in @('data\raw', 'data\processed', 'data\tracking', 'data\tracking_v2', 'data\tracking_v3', 'data\attributes', 'data\privacy')) {
    $directory = Join-Path $cleanupRoot $relative
    if (Test-Path -LiteralPath $directory) {
        $targets += @(Get-ChildItem -LiteralPath $directory -Force | Where-Object { $_.Name -ne '.gitkeep' } | ForEach-Object { $_.FullName })
    }
}
foreach ($relative in @('data\index\qdrant', 'data\index\search_ui\demo', 'data\index\search_ui\workspace', 'data\index\search_ui\embeddings', 'data\index\search_ui\evaluation', 'eval\results', 'src\attributes\demo_review.json')) {
    $path = Join-Path $cleanupRoot $relative
    if (Test-Path -LiteralPath $path) { $targets += $path }
}
$targets += @(Get-ChildItem -LiteralPath (Join-Path $cleanupRoot 'data') -Directory | Where-Object {
    $_.Name -match '^tracking_(profile|sampling_eval)' -or $_.Name -eq 'report_preview_testcar'
} | ForEach-Object { $_.FullName })
$targets += @(Get-ChildItem -LiteralPath (Join-Path $cleanupRoot 'benchmarks') -Force | Where-Object { $_.Extension -ne '.py' } | ForEach-Object { $_.FullName })
# A leftover interrupted download is not a usable model weight.
$targets += @(Get-ChildItem -LiteralPath (Join-Path $cleanupRoot 'data\models') -File | Where-Object { $_.Extension -eq '.download' } | ForEach-Object { $_.FullName })
$targets = @($targets | Sort-Object -Unique)
$entries = @()
foreach ($target in $targets) {
    Assert-WorkspaceTarget $target
    $item = Get-Item -LiteralPath $target -Force
    $files = if ($item.PSIsContainer) { @(Get-ChildItem -LiteralPath $target -Recurse -Force -File) } else { @($item) }
    $entries += [pscustomobject]@{ path=$target; files=$files.Count; bytes=[long]($files | Measure-Object Length -Sum).Sum }
}
$entries | Select-Object @{Name='Path';Expression={$_.path.Substring($cleanupRoot.Length + 1)}}, files,
    @{Name='MiB';Expression={[math]::Round($_.bytes / 1MB, 2)}} | Format-Table -AutoSize
Write-Output ('Total: ' + ($entries | Measure-Object files -Sum).Sum + ' files; ' +
    [math]::Round(($entries | Measure-Object bytes -Sum).Sum / 1MB, 2) + ' MiB')
if (-not $Apply) { Write-Output 'Preview only. To delete the listed data, run this script with -Apply.'; return }

$models = @(Get-ChildItem -LiteralPath (Join-Path $cleanupRoot 'data\models') -Recurse -File | Where-Object { $_.Extension -ne '.download' } | ForEach-Object {
    [pscustomobject]@{path=$_.FullName; sha256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash}
})
$envHash = (Get-FileHash -LiteralPath (Join-Path $cleanupRoot '.env') -Algorithm SHA256).Hash
$libraryPath = Join-Path $cleanupRoot 'data\index\search_ui\workspace\library.json'
$oldVersion = if (Test-Path -LiteralPath $libraryPath) {
    (Get-Content -LiteralPath $libraryPath -Raw -Encoding utf8 | ConvertFrom-Json).version
} else { 0 }

Push-Location -LiteralPath $cleanupRoot
try {
    $running = @(docker compose ps -q --status running)
    if ($LASTEXITCODE -ne 0) { throw 'Docker is unavailable; start Docker Desktop so project workers/stores can be checked.' }
    if ($running.Count -gt 0) { throw 'Stop this project first with: docker compose stop' }
    $localWorkers = @(Get-CimInstance Win32_Process | Where-Object {
        $_.CommandLine -and $_.CommandLine.Contains($cleanupRoot) -and $_.CommandLine -match 'uvicorn|rq worker|src\.main|privacy_worker|auto_ingest'
    })
    if ($localWorkers.Count -gt 0) { throw 'A local project API/worker is still running. Stop it before resetting data.' }

    # Identify only this project's two data volumes. Never prune Docker globally.
    $composeText = docker compose config --format json
    if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve Compose configuration.' }
    $compose = ($composeText -join "`n") | ConvertFrom-Json
    $knownVolumes = @(docker volume ls --format '{{.Name}}')
    if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect Docker volumes.' }
    $stores = @()
    foreach ($key in @('redis_data', 'qdrant_data')) {
        $name = $compose.volumes.$key.name
        if ($name -and $knownVolumes -contains $name) {
            $volumeText = docker volume inspect $name
            if ($LASTEXITCODE -ne 0) { throw "Cannot inspect volume: $name" }
            $volume = @(($volumeText -join "`n") | ConvertFrom-Json)[0]
            if ($volume.Labels.'com.docker.compose.project' -ne $compose.name -or $volume.Labels.'com.docker.compose.volume' -ne $key) {
                throw "Refusing to delete an unowned Docker volume: $name"
            }
            $stores += $name
        }
    }
    foreach ($target in $targets) { Assert-WorkspaceTarget $target }
    if ($stores.Count -gt 0) {
        docker compose rm --force redis qdrant
        if ($LASTEXITCODE -ne 0) { throw 'Cannot detach stopped Redis/Qdrant containers.' }
        foreach ($name in $stores) {
            docker volume rm $name
            if ($LASTEXITCODE -ne 0) { throw "Cannot remove the project data volume: $name" }
        }
    }
    foreach ($target in $targets) { Remove-Item -LiteralPath $target -Recurse -Force }
    foreach ($relative in @('data\raw', 'data\processed', 'data\attributes\cameras', 'data\index\qdrant',
        'data\index\search_ui\workspace\originals', 'data\index\search_ui\workspace\playback', 'data\index\search_ui\workspace\.tmp',
        'data\privacy\blurred\videos', 'data\privacy\blurred\images', 'data\privacy\jobs',
        'data\tracking_v3\frames\persons', 'data\tracking_v3\frames\vehicles', 'data\tracking_v3\tracks\persons', 'data\tracking_v3\tracks\vehicles')) {
        New-Item -ItemType Directory -Path (Join-Path $cleanupRoot $relative) -Force | Out-Null
    }
    $emptyLibrary = @{schema_version='1.0'; version=([int]$oldVersion + 1); cameras=@(); assets=@()} | ConvertTo-Json -Depth 4
    # Windows PowerShell 5.1 Set-Content -Encoding utf8 adds a BOM, which the
    # application's json.loads(read_text(encoding='utf-8')) rejects.
    $utf8WithoutBom = [Text.UTF8Encoding]::new($false)
    [IO.File]::WriteAllText($libraryPath, $emptyLibrary + "`n", $utf8WithoutBom)
    foreach ($model in $models) {
        if ((Get-FileHash -LiteralPath $model.path -Algorithm SHA256).Hash -ne $model.sha256) { throw "Model changed: $($model.path)" }
    }
    if ((Get-FileHash -LiteralPath (Join-Path $cleanupRoot '.env') -Algorithm SHA256).Hash -ne $envHash) { throw '.env changed.' }
    $report = [pscustomobject]@{workspace=$cleanupRoot; status='completed'; completed_at=[DateTime]::UtcNow.ToString('o');
        delete_source_videos=$true; entries=$entries; protected_models=$models; env_sha256=$envHash;
        total_files=($entries | Measure-Object files -Sum).Sum; total_bytes=($entries | Measure-Object bytes -Sum).Sum;
        removed_docker_volumes=$stores} | ConvertTo-Json -Depth 6
    [IO.File]::WriteAllText((Join-Path $cleanupRoot 'docs\cleanup_20261012.json'), $report + "`n", $utf8WithoutBom)
    Write-Output 'Reset complete: empty camera/video library, no old runtime data; model and .env checksums unchanged.'
} finally { Pop-Location }
