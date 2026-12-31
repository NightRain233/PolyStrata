# PolyStrata one-line installer for Windows (PowerShell 5.1+ / PowerShell 7+).
#
#   irm https://github.com/simplexai-labs/PolyStrata/releases/latest/download/polystrata-install.ps1 | iex
#
# Environment overrides (all optional, no administrator rights required):
#   $env:POLYSTRATA_VERSION      Release tag or version (default: latest; e.g. v0.2.20 or 0.2.20)
#   $env:POLYSTRATA_RELEASE_URL  Base URL of the release assets (overrides POLYSTRATA_VERSION URL)
#   $env:POLYSTRATA_INSTALL_DIR  Installation root (default: %LOCALAPPDATA%\PolyStrata)
#   $env:POLYSTRATA_PLATFORM     Platform override (windows-x86_64 or windows-x86_64-hip-<family>)
#   $env:POLYSTRATA_NO_PATH      Set to '1' to leave the user PATH unchanged
& {
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

function Die([string]$msg) {
    [Console]::Error.WriteLine("polystrata installer: $msg")
    throw "polystrata installer stopped"
}

function Test-SafeToken([string]$token) {
    if ([string]::IsNullOrWhiteSpace($token)) { return $false }
    if ($token -eq '.' -or $token -eq '..') { return $false }
    if ($token -match '\.\.') { return $false }
    return ($token -match '^[A-Za-z0-9._+-]+$')
}

function Write-Utf8NoBom([string]$path, [string[]]$lines) {
    $utf8NoBom = New-Object System.Text.UTF8Encoding $false
    [IO.File]::WriteAllLines($path, $lines, $utf8NoBom)
}

function ConvertTo-LongPath([string]$path) {
    if ($path.StartsWith('\\?\')) { return $path }
    if ($path.Length -lt 240) { return $path }
    if ($path.StartsWith('\\')) { return '\\?\UNC\' + $path.Substring(2) }
    return '\\?\' + $path
}

# Older Windows 10 builds default Windows PowerShell 5.1 to TLS 1.0/1.1, while GitHub requires TLS 1.2.
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }
# Honor enterprise proxy credentials without showing an interactive sign-in prompt.
try {
    if ([Net.WebRequest]::DefaultWebProxy) {
        [Net.WebRequest]::DefaultWebProxy.Credentials = [Net.CredentialCache]::DefaultNetworkCredentials
    }
} catch { }

function Fetch-File([string]$url, [string]$outPath, [bool]$showProgress = $false, [string]$label = '') {
    for ($attempt = 1; ; $attempt++) {
        try {
            $req = [Net.WebRequest]::Create($url)
            $req.Timeout = 15000
            if ($req -is [Net.HttpWebRequest]) {
                $req.ReadWriteTimeout = 60000
                $req.UserAgent = 'polystrata-installer'
                if ([Net.WebRequest]::DefaultWebProxy) {
                    $req.Proxy = [Net.WebRequest]::DefaultWebProxy
                }
            }
            $resp = $req.GetResponse()
            try {
                $totalBytes = [int64]$resp.ContentLength
                $readBytes = [int64]0
                $lastReportMs = [int64]0
                $lastReportedBytes = [int64]0
                $lastPct = -10
                $displayLabel = if ($label) { $label } else { [IO.Path]::GetFileName($outPath) }
                $sw = [Diagnostics.Stopwatch]::StartNew()
                $inv = [Globalization.CultureInfo]::InvariantCulture
                $stream = $resp.GetResponseStream()
                $fs = [IO.File]::Create($outPath)
                try {
                    $buf = New-Object byte[] 1048576
                    while (($n = $stream.Read($buf, 0, $buf.Length)) -gt 0) {
                        $fs.Write($buf, 0, $n)
                        $readBytes += $n
                        if ($showProgress) {
                            $elapsedMs = $sw.ElapsedMilliseconds
                            if ($totalBytes -gt 0) {
                                $pct = [int][math]::Floor(([double]$readBytes * 100.0) / [double]$totalBytes)
                                if ($pct -gt 100) { $pct = 100 }
                                if (($elapsedMs - $lastReportMs) -ge 2000 -or ($pct - $lastPct) -ge 10) {
                                    $dlMb = [string]::Format($inv, '{0:0.0}', [double]$readBytes / 1MB)
                                    $totMb = [string]::Format($inv, '{0:0.0}', [double]$totalBytes / 1MB)
                                    Write-Host "[polystrata] Downloading $displayLabel ... $dlMb MB / $totMb MB ($($pct)%)"
                                    $lastReportMs = $elapsedMs
                                    $lastReportedBytes = $readBytes
                                    $lastPct = $pct
                                }
                            } elseif (($elapsedMs - $lastReportMs) -ge 2000) {
                                $dlMb = [string]::Format($inv, '{0:0.0}', [double]$readBytes / 1MB)
                                Write-Host "[polystrata] Downloading $displayLabel ... $dlMb MB"
                                $lastReportMs = $elapsedMs
                                $lastReportedBytes = $readBytes
                            }
                        }
                    }
                    if ($showProgress -and $readBytes -gt $lastReportedBytes) {
                        $dlMb = [string]::Format($inv, '{0:0.0}', [double]$readBytes / 1MB)
                        if ($totalBytes -gt 0) {
                            $finalPct = [int][math]::Floor(([double]$readBytes * 100.0) / [double]$totalBytes)
                            if ($finalPct -gt 100) { $finalPct = 100 }
                            $totMb = [string]::Format($inv, '{0:0.0}', [double]$totalBytes / 1MB)
                            Write-Host "[polystrata] Downloading $displayLabel ... $dlMb MB / $totMb MB ($($finalPct)%)"
                        } else {
                            Write-Host "[polystrata] Downloading $displayLabel ... $dlMb MB"
                        }
                    }
                }
                finally {
                    $fs.Dispose()
                    $stream.Dispose()
                }
            }
            finally {
                $resp.Dispose()
            }
            return
        }
        catch {
            $ex = $_.Exception
            $timedOut = $false
            while ($ex) {
                if (($ex -is [Net.WebException] -and $ex.Status -eq [Net.WebExceptionStatus]::Timeout) -or
                    ($ex -is [TimeoutException]) -or
                    ($ex -is [IO.IOException] -and $ex.Message -match 'timed out|time out|timeout')) {
                    $timedOut = $true
                }
                $ex = $ex.InnerException
            }
            if ($attempt -lt 3 -and $timedOut) {
                Start-Sleep -Seconds 2
                continue
            }
            throw
        }
    }
}

# Updates HKCU\Environment\Path directly with REG_EXPAND_SZ so unexpanded %VAR% references
# and PATH values longer than 1024 characters are preserved intact.
function Add-ToUserPath([string]$dir, [string]$sub = 'Environment') {
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($sub, $true)
    if (-not $key) {
        $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($sub)
    }
    try {
        $raw = $key.GetValue('Path', $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        if ($null -eq $raw) { $raw = '' }
        $want = $dir.TrimEnd('\')
        foreach ($entry in ($raw -split ';')) {
            $e = $entry.Trim().Trim('"')
            if ($e -and [Environment]::ExpandEnvironmentVariables($e).TrimEnd('\') -ieq $want) {
                return $false
            }
        }
        $updated = if ($raw.Trim() -eq '') { $dir } elseif ($raw.EndsWith(';')) { $raw + $dir } else { $raw + ';' + $dir }
        $key.SetValue('Path', $updated, [Microsoft.Win32.RegistryValueKind]::ExpandString)
    }
    finally {
        $key.Close()
    }
    if ($sub -eq 'Environment') {
        try {
            [Environment]::SetEnvironmentVariable('PolyStrataInstallNotify', '1', 'User')
            [Environment]::SetEnvironmentVariable('PolyStrataInstallNotify', $null, 'User')
        } catch { }
    }
    return $true
}

function Expand-ZipSafely([string]$zipPath, [string]$destDir) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $fullDest = [IO.Path]::GetFullPath($destDir)
    $sep = [IO.Path]::DirectorySeparatorChar
    $destPrefix = if ($fullDest.EndsWith($sep)) { $fullDest } else { $fullDest + $sep }

    $archive = [IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        if ($archive.Entries.Count -eq 0) {
            Die 'the downloaded zip archive is empty.'
        }
        # Pass 1: validate every entry before writing a single byte to disk (Zip Slip protection).
        foreach ($entry in $archive.Entries) {
            $rawName = $entry.FullName
            if ($rawName.StartsWith('/') -or $rawName.StartsWith('\') -or $rawName -match '^[A-Za-z]:') {
                Die "unsafe archive path rejected before extraction: $rawName"
            }
            $normalizedParts = ($rawName -replace '\\', '/') -split '/'
            if ($normalizedParts -contains '..') {
                Die "unsafe archive path rejected before extraction: $rawName"
            }
            $targetPath = [IO.Path]::GetFullPath((Join-Path $fullDest $rawName))
            if (-not $targetPath.StartsWith($destPrefix, [StringComparison]::OrdinalIgnoreCase) -and
                -not $targetPath.Equals($fullDest, [StringComparison]::OrdinalIgnoreCase)) {
                Die "archive entry escapes installation directory: $rawName"
            }
        }
        # Pass 2: safe extraction with long-path support.
        foreach ($entry in $archive.Entries) {
            $targetPath = [IO.Path]::GetFullPath((Join-Path $fullDest $entry.FullName))
            $writePath = ConvertTo-LongPath $targetPath
            if ($entry.FullName.EndsWith('/') -or $entry.FullName.EndsWith('\') -or [string]::IsNullOrEmpty($entry.Name)) {
                [void][IO.Directory]::CreateDirectory($writePath)
            } else {
                $parent = [IO.Path]::GetDirectoryName($targetPath)
                if ($parent) {
                    [void][IO.Directory]::CreateDirectory((ConvertTo-LongPath $parent))
                }
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $writePath, $true)
            }
        }
    }
    finally {
        $archive.Dispose()
    }
}

function Write-WindowsWrapper([string]$rootDir, [string]$entryRel) {
    $binDir = Join-Path $rootDir 'bin'
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    $cmdPath = Join-Path $binDir 'polystrata.cmd'
    # Build each command string outside @(...) because PowerShell's comma operator (,) has
    # higher precedence than (+). Use UTF-8 (no BOM) + chcp 65001 and label jumps (no %VAR%
    # inside parenthesized blocks) so non-ASCII paths and real exit codes work reliably on cmd.exe.
    $entryPath = '%ROOT%\' + $entryRel
    $runSystem = 'python "' + $entryPath + '" %*'
    $runEnv = '"%POLYSTRATA_PYTHON%" "' + $entryPath + '" %*'
    $runBundled = '"%ROOT%\python\python.exe" "' + $entryPath + '" %*'
    $lines = @(
        '@echo off',
        'setlocal',
        'chcp 65001 >nul',
        'set "ROOT=%~dp0.."',
        'if "%~1"=="--version" goto :show_ver',
        'if "%~1"=="-V" goto :show_ver',
        'if defined POLYSTRATA_PYTHON goto :run_env',
        'if exist "%ROOT%\python\python.exe" goto :run_bundled',
        $runSystem,
        'exit /b %ERRORLEVEL%',
        ':run_env',
        $runEnv,
        'exit /b %ERRORLEVEL%',
        ':run_bundled',
        'set "PYTHONNOUSERSITE=1"',
        'set "PYTHONHOME="',
        'set "PYTHONPATH="',
        $runBundled,
        'exit /b %ERRORLEVEL%',
        ':show_ver',
        'if not exist "%ROOT%\VERSION" goto :show_ver_unknown',
        'set "PS_VER="',
        'set /p PS_VER=<"%ROOT%\VERSION"',
        'if not defined PS_VER goto :show_ver_unknown',
        'echo PolyStrata %PS_VER%',
        'exit /b 0',
        ':show_ver_unknown',
        'echo PolyStrata unknown',
        'exit /b 0'
    )
    Write-Utf8NoBom $cmdPath $lines
}

# ---- 1. platform & hardware detection
if ([Environment]::OSVersion.Platform -ne 'Win32NT') {
    Die 'this is the Windows installer; on Linux or macOS use polystrata-install.sh.'
}
$arch = $env:PROCESSOR_ARCHITEW6432
if (-not $arch) { $arch = $env:PROCESSOR_ARCHITECTURE }
if ($arch -ne 'AMD64') {
    Die "unsupported Windows architecture ($arch). PolyStrata for Windows requires x64 (AMD64)."
}
$platform = 'windows-x86_64'

$gpu = ''
$cards = @()
try {
    $cards = @(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -and $_.Name -notmatch 'Basic|Remote' })
    $gpu = ($cards | Sort-Object @{ Expression = {
        if ($_.Name -match 'NVIDIA|GeForce|RTX|GTX|Quadro|Radeon (RX|PRO|AI)|Arc|Instinct') { 0 }
        elseif ($_.Name -match '8060S|8050S|8040S|890M|880M|780M') { 1 }
        else { 2 }
    } } | Select-Object -First 1 -ExpandProperty Name)
} catch { }

function Detect-WindowsHipFamily([object[]]$videoCards) {
    if (-not $videoCards -or $videoCards.Count -eq 0) { return '' }
    foreach ($c in $videoCards) {
        if ($c.Name -match 'NVIDIA|GeForce|RTX|GTX|Quadro') { return '' }
    }
    # Scan all adapters and prefer discrete/higher-tier Radeon over integrated GPU
    # (rdna4 > rdna3 [incl. Strix Halo 8060S/VEN_1002&DEV_1586] > rdna2 > rdna1 > igpu).
    $rankMap = @{ 'rdna4' = 5; 'rdna3' = 4; 'rdna2' = 3; 'rdna1' = 2; 'igpu' = 1 }
    $bestFam = ''
    $bestRank = 0
    foreach ($c in $videoCards) {
        $n = [string]$c.Name
        $pnp = [string]$c.PNPDeviceID
        $cand = ''
        if ($n -match 'RX 9070|RX 9060|R9700') { $cand = 'rdna4' }
        elseif ($pnp -match 'VEN_1002&DEV_1586' -or $n -match '8060S|8050S|8040S|RX 7900|RX 7800|RX 7700|RX 7600|W7900|W7800|W7700|W7600') { $cand = 'rdna3' }
        elseif ($n -match 'RX 6950|RX 6900|RX 6800|RX 6750|RX 6700|RX 6650|RX 6600') { $cand = 'rdna2' }
        elseif ($n -match 'RX 5700|RX 5600|RX 5500') { $cand = 'rdna1' }
        elseif ($n -match '890M|880M|780M|760M') { $cand = 'igpu' }
        if ($cand -and $rankMap[$cand] -gt $bestRank) {
            $bestFam = $cand
            $bestRank = $rankMap[$cand]
        }
    }
    return $bestFam
}

$explicitPlatform = $false
$fallbackPlatform = ''
$validWinPlatforms = @(
    'windows-x86_64',
    'windows-x86_64-hip-rdna4',
    'windows-x86_64-hip-rdna3',
    'windows-x86_64-hip-igpu',
    'windows-x86_64-hip-rdna2',
    'windows-x86_64-hip-rdna1'
)
if ($env:POLYSTRATA_PLATFORM) {
    $explicitPlatform = $true
    $platform = $env:POLYSTRATA_PLATFORM.Trim()
    if ($validWinPlatforms -notcontains $platform) {
        Die "unsupported POLYSTRATA_PLATFORM: $platform (expected windows-x86_64 or windows-x86_64-hip-<family>)"
    }
} else {
    $hipFamily = Detect-WindowsHipFamily $cards
    if ($hipFamily) {
        $platform = "windows-x86_64-hip-$hipFamily"
        $fallbackPlatform = 'windows-x86_64'
    }
}

$reqVersion = $env:POLYSTRATA_VERSION
if ($env:POLYSTRATA_RELEASE_URL) {
    $releaseUrl = $env:POLYSTRATA_RELEASE_URL.TrimEnd('/')
} elseif ($reqVersion -and $reqVersion -ne 'latest') {
    if (-not (Test-SafeToken $reqVersion)) { Die "invalid POLYSTRATA_VERSION: $reqVersion" }
    $releaseTag = 'v' + $reqVersion.TrimStart('v')
    $releaseUrl = "https://github.com/simplexai-labs/PolyStrata/releases/download/$releaseTag"
} else {
    $releaseUrl = 'https://github.com/simplexai-labs/PolyStrata/releases/latest/download'
}
if (-not $releaseUrl) { Die 'POLYSTRATA_RELEASE_URL is empty.' }

if (-not $env:POLYSTRATA_INSTALL_DIR -and -not $env:LOCALAPPDATA) {
    Die 'LOCALAPPDATA is not set. Set $env:POLYSTRATA_INSTALL_DIR to a directory you own and run again.'
}
$installDir = if ($env:POLYSTRATA_INSTALL_DIR) { $env:POLYSTRATA_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'PolyStrata' }

Write-Host 'PolyStrata installer'
Write-Host "  System: Windows $arch ($platform)$(if ($gpu) { ", GPU: $gpu" })"
Write-Host "  Source: $releaseUrl"
Write-Host "  Target: $installDir"

$work = Join-Path ([IO.Path]::GetTempPath()) ('polystrata-install-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $work | Out-Null
$incoming = ''
try {
    # ---- 2. fetch manifest (fallback SHA256SUMS.txt)
    $version = ''
    $filename = ''
    $want = ''
    $size = ''
    $versionFromFallback = $false

    $manifestPath = Join-Path $work 'manifest.txt'
    $sumsPath = Join-Path $work 'SHA256SUMS.txt'
    $gotManifest = $false
    try {
        Fetch-File "$releaseUrl/polystrata-manifest.txt" $manifestPath
        $gotManifest = $true
    } catch { }

    if ($gotManifest) {
        $platPattern = '^' + [regex]::Escape($platform) + '\s+'
        $line = Get-Content -LiteralPath $manifestPath | Where-Object {
            $t = $_.Trim()
            $t -and -not $t.StartsWith('#') -and ($t -match $platPattern)
        } | Select-Object -First 1
        if (-not $line -and -not $explicitPlatform -and $fallbackPlatform) {
            Write-Host "  Note: release manifest has no $platform bundle; falling back to $fallbackPlatform."
            $platform = $fallbackPlatform
            $platPattern = '^' + [regex]::Escape($platform) + '\s+'
            $line = Get-Content -LiteralPath $manifestPath | Where-Object {
                $t = $_.Trim()
                $t -and -not $t.StartsWith('#') -and ($t -match $platPattern)
            } | Select-Object -First 1
        }
        if (-not $line) { Die "release manifest has no entry for $platform." }
        $parts = -split $line.Trim()
        if ($parts.Count -lt 4) { Die "malformed manifest entry for $platform." }
        $version = $parts[1]
        $filename = $parts[2]
        $want = $parts[3].ToLowerInvariant()
        if ($parts.Count -ge 5) { $size = $parts[4] }
    } else {
        try {
            Fetch-File "$releaseUrl/SHA256SUMS.txt" $sumsPath
        } catch {
            [Console]::Error.WriteLine("    $($_.Exception.Message)")
            Die "could not download polystrata-manifest.txt or SHA256SUMS.txt from $releaseUrl. Check your network connection and try again."
        }
        function Find-WinSumEntry([string]$platName, [string]$path) {
            $exName = "polystrata-$platName.zip"
            $escapedPlat = [regex]::Escape($platName)
            $fb = $null
            foreach ($rawLine in (Get-Content -LiteralPath $path)) {
                $t = $rawLine.Trim()
                if (-not $t -or $t.StartsWith('#')) { continue }
                $parts = -split $t
                if ($parts.Count -lt 2) { continue }
                $f = $parts[1].TrimStart('*')
                if ($f.StartsWith('./')) { $f = $f.Substring(2) }
                if ($f -eq $exName) { return @($parts[0], $f) }
                if (-not $fb -and $f -match "^polystrata-[A-Za-z0-9._+-]+-$escapedPlat\.zip$") {
                    $fb = @($parts[0], $f)
                }
            }
            return $fb
        }
        $chosen = Find-WinSumEntry $platform $sumsPath
        if (-not $chosen -and -not $explicitPlatform -and $fallbackPlatform) {
            Write-Host "  Note: SHA256SUMS.txt has no $platform archive; falling back to $fallbackPlatform."
            $platform = $fallbackPlatform
            $chosen = Find-WinSumEntry $platform $sumsPath
        }
        $exactName = "polystrata-$platform.zip"
        if (-not $chosen) { Die "SHA256SUMS.txt has no polystrata archive for $platform." }
        $want = $chosen[0].ToLowerInvariant()
        $filename = $chosen[1]
        if ($reqVersion -and $reqVersion -ne 'latest') {
            $version = $reqVersion.TrimStart('v')
        } elseif ($filename -ne $exactName) {
            $v = $filename.Substring('polystrata-'.Length)
            $v = $v.Substring(0, $v.Length - ("-$platform.zip").Length)
            $version = $v.TrimStart('v')
        } else {
            $version = 'latest'
            $versionFromFallback = $true
        }
    }

    if (-not (Test-SafeToken $version)) { Die "unsafe version token in release metadata: $version" }
    if (-not (Test-SafeToken $filename)) { Die "unsafe filename in release metadata: $filename" }
    if ($want -notmatch '^[0-9a-f]{64}$') { Die 'invalid SHA-256 digest in release metadata.' }

    if ($size -match '^\d+$') {
        Write-Host "  Package: $filename ($version, $([math]::Round([double]$size / 1MB)) MB)"
    } else {
        Write-Host "  Package: $filename ($version)"
    }

    # ---- 3. download & mandatory SHA-256 verification
    Write-Host "Downloading $filename..."
    $zip = Join-Path $work 'archive.zip'
    try {
        Fetch-File "$releaseUrl/$filename" $zip $true $filename
    } catch {
        [Console]::Error.WriteLine("    $($_.Exception.Message)")
        Die "failed to download $releaseUrl/$filename. Nothing was installed."
    }

    $got = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLowerInvariant()
    if ($got -ne $want) {
        Die "SHA-256 mismatch for $filename (got $got, expected $want). Refusing to install."
    }
    Write-Host '  SHA-256 verified.'

    # ---- 4. Zip Slip check & safe unpack into versions\.incoming-<id>
    $current = Join-Path $installDir 'current'
    if (Test-Path -LiteralPath $current) {
        $curItem = Get-Item -LiteralPath $current -Force
        $isReparse = (($curItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)
        $isManagedFallback = Test-Path -LiteralPath (Join-Path $current 'current.txt')
        if (-not $isReparse -and -not $isManagedFallback) {
            Die "$current exists and is neither a junction nor a managed PolyStrata launcher; refusing to overwrite user data."
        }
    }

    $versionsDir = Join-Path $installDir 'versions'
    New-Item -ItemType Directory -Force -Path $versionsDir | Out-Null
    $incoming = Join-Path $versionsDir ('.incoming-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
    New-Item -ItemType Directory -Force -Path $incoming | Out-Null

    Expand-ZipSafely $zip $incoming

    # Unwrap single top-level directory if present.
    if (-not (Test-Path -LiteralPath (Join-Path $incoming 'bin\polystrata.cmd')) -and
        -not (Test-Path -LiteralPath (Join-Path $incoming 'polystrata.py')) -and
        -not (Test-Path -LiteralPath (Join-Path $incoming 'terminal\polystrata.py'))) {
        $children = @(Get-ChildItem -LiteralPath $incoming -Force)
        if ($children.Count -eq 1 -and $children[0].PSIsContainer) {
            $unwrap = Join-Path $versionsDir ('.unwrap-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
            Move-Item -LiteralPath $children[0].FullName -Destination $unwrap
            Remove-Item -Recurse -Force -LiteralPath $incoming
            Move-Item -LiteralPath $unwrap -Destination $incoming
        }
    }

    if (-not (Test-Path -LiteralPath (Join-Path $incoming 'bin\polystrata.cmd'))) {
        if (Test-Path -LiteralPath (Join-Path $incoming 'polystrata.py')) {
            Write-WindowsWrapper $incoming 'polystrata.py'
        } elseif (Test-Path -LiteralPath (Join-Path $incoming 'terminal\polystrata.py')) {
            Write-WindowsWrapper $incoming 'terminal\polystrata.py'
        } else {
            Die 'archive does not contain bin\polystrata.cmd or polystrata.py. Nothing was installed.'
        }
    }

    if ($versionFromFallback -and (Test-Path -LiteralPath (Join-Path $incoming 'VERSION'))) {
        $verLines = @(Get-Content -LiteralPath (Join-Path $incoming 'VERSION') -TotalCount 1 -ErrorAction SilentlyContinue)
        if ($verLines.Count -gt 0 -and -not [string]::IsNullOrWhiteSpace([string]$verLines[0])) {
            $verFile = ([string]$verLines[0]).Trim().TrimStart('v')
            if (Test-SafeToken $verFile) {
                $version = $verFile
            }
        }
    }

    # ---- 5. idempotent version placement with lock safety & rollback
    $dest = Join-Path $versionsDir $version
    $backup = Join-Path $versionsDir ('.backup-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
    if (Test-Path -LiteralPath $dest) {
        try {
            Move-Item -LiteralPath $dest -Destination $backup
        } catch {
            Die "PolyStrata $version is currently in use by a running process (cannot replace $dest). Close PolyStrata and retry; existing installation was kept."
        }
        try {
            Move-Item -LiteralPath $incoming -Destination $dest
            $incoming = ''
            Remove-Item -Recurse -Force -LiteralPath $backup -ErrorAction SilentlyContinue
        } catch {
            try { Move-Item -LiteralPath $backup -Destination $dest } catch { }
            Die "failed to install PolyStrata $version ($($_.Exception.Message)); previous installation was restored."
        }
    } else {
        Move-Item -LiteralPath $incoming -Destination $dest
        $incoming = ''
    }

    # ---- 6. update current pointer (NTFS junction via New-Item, safe non-recursive delete, UTF-8 launcher fallback)
    if (Test-Path -LiteralPath $current) {
        $curItem = Get-Item -LiteralPath $current -Force
        if (($curItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
            [IO.Directory]::Delete($current, $false)
        } else {
            Remove-Item -Recurse -Force -LiteralPath $current
        }
    }

    $junctionOk = $false
    try {
        New-Item -ItemType Junction -Path $current -Target $dest -ErrorAction Stop | Out-Null
        if (Test-Path -LiteralPath (Join-Path $current 'bin\polystrata.cmd')) {
            $junctionOk = $true
        }
    } catch {
        $junctionOk = $false
    }

    if (-not $junctionOk) {
        try {
            if (Test-Path -LiteralPath $current) {
                $curItem = Get-Item -LiteralPath $current -Force
                if (($curItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                    [IO.Directory]::Delete($current, $false)
                } else {
                    Remove-Item -Recurse -Force -LiteralPath $current -ErrorAction SilentlyContinue
                }
            }
            New-Item -ItemType Directory -Force -Path (Join-Path $current 'bin') | Out-Null
            $callLine = 'call "' + (Join-Path $dest 'bin\polystrata.cmd') + '" %*'
            Write-Utf8NoBom (Join-Path $current 'bin\polystrata.cmd') @(
                '@echo off',
                'chcp 65001 >nul',
                $callLine,
                'exit /b %ERRORLEVEL%'
            )
            Write-Utf8NoBom (Join-Path $current 'current.txt') @($dest)
            Write-Host '  (junction unavailable on this volume; created a lightweight launcher instead)'
        } catch {
            Die "PolyStrata was unpacked to $dest, but current pointer could not be created ($($_.Exception.Message))."
        }
    }

    # ---- 7. update user PATH (REG_EXPAND_SZ, idempotent, preserves >1024 chars and %VAR% entries)
    $binPath = Join-Path $current 'bin'
    if ($env:POLYSTRATA_NO_PATH -ne '1') {
        try {
            [void](Add-ToUserPath $binPath)
        } catch {
            Write-Host "  (could not update user PATH: $($_.Exception.Message). Add $binPath to PATH manually.)"
        }
        $sessionEntries = ($env:Path -split ';') | ForEach-Object { $_.Trim().Trim('"').TrimEnd('\') }
        if ($sessionEntries -notcontains $binPath.TrimEnd('\')) {
            $env:Path = "$env:Path;$binPath"
        }
    }

    Write-Host "Installed PolyStrata $version -> $dest"
    if ($env:POLYSTRATA_NO_PATH -eq '1') {
        $cmdFull = Join-Path $binPath 'polystrata.cmd'
        Write-Host '  Note: user PATH was not modified because POLYSTRATA_NO_PATH=1.'
        Write-Host "  Run: & `"$cmdFull`" --version"
        Write-Host '  Next steps:'
        Write-Host "    & `"$cmdFull`" setup --yes -d"
        Write-Host "    & `"$cmdFull`" serve C:\path\to\model.gguf -d"
        Write-Host "    & `"$cmdFull`" claude"
        Write-Host "  (or add $binPath to PATH manually)"
    } else {
        Write-Host 'Run: polystrata --version'
        Write-Host 'Next steps:'
        Write-Host '  polystrata setup --yes -d                 # download and start a model in background'
        Write-Host '  polystrata serve C:\path\to\model.gguf -d # or serve a local GGUF directly'
        Write-Host '  polystrata claude                         # connect Claude Code (also: codex, opencode)'
        Write-Host '  (open a new terminal window if polystrata is not recognized immediately)'
    }
}
finally {
    if ($incoming -and (Test-Path -LiteralPath $incoming)) {
        Remove-Item -Recurse -Force -LiteralPath $incoming -ErrorAction SilentlyContinue
    }
    Remove-Item -Recurse -Force -LiteralPath $work -ErrorAction SilentlyContinue
}
}
