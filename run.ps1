# normiebench bootstrap for windows
#   irm https://normiebench.com/run.ps1 | iex
# env: NORMIEBENCH_DEVICE=cpu|gpu, NORMIEBENCH_GPU_INDEX=1,
#      NORMIEBENCH_SINGLE_GPU=1, NORMIEBENCH_BACKEND=auto|cpu|cuda|rocm|sycl|vulkan|metal

# iex runs in the caller's scope, so wrap the body or these prefs leak into
# their session
& {
    $ErrorActionPreference = "Stop"
    $ProgressPreference = "SilentlyContinue"
    # -bor, not =, or this turns off tls 1.3 for the session
    [Net.ServicePointManager]::SecurityProtocol =
        [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    function Stop-NormieBench {
        param([string]$Message)
        throw "normiebench: $Message"
    }

    $version = "7.0.0-alpha.1"

    # checks run before any download and a silent console looks hung
    Write-Host ""
    Write-Host "                   _     _               _"     -ForegroundColor DarkGray
    Write-Host " ___ ___ ___ _____|_|___| |_ ___ ___ ___| |_"    -ForegroundColor Gray
    Write-Host "|   | . |  _|     | | -_| . | -_|   |  _|   |"   -ForegroundColor Gray
    Write-Host "|_|_|___|_| |_|_|_|_|___|___|___|_|_|___|_|_|"   -ForegroundColor DarkGray
    Write-Host ""
    Write-Host "  the one-command local LLM benchmark for normal hardware" -ForegroundColor DarkGray
    Write-Host "  bootstrap $version - normiebench.com" -ForegroundColor DarkGray
    Write-Host ""

    $nativeArchitecture = if ($env:PROCESSOR_ARCHITEW6432) {
        $env:PROCESSOR_ARCHITEW6432
    } else {
        $env:PROCESSOR_ARCHITECTURE
    }
    if ([string]::IsNullOrWhiteSpace($nativeArchitecture)) {
        Stop-NormieBench "could not detect the Windows architecture"
    }
    switch ($nativeArchitecture.ToUpperInvariant()) {
        "AMD64" { $artifact = "normiebench-windows-x86_64.exe" }
        "ARM64" { $artifact = "normiebench-windows-aarch64.exe" }
        default { Stop-NormieBench "Windows $nativeArchitecture is not supported. A 64-bit OS is required." }
    }

    # the engines need the vc++ runtime, which isn't part of windows. without it
    # every backend dies with STATUS_DLL_NOT_FOUND, so check before pulling
    # 4.36 gib. we don't ship the dlls: ms limits who may redistribute them and
    # app-local copies stop getting patched.
    function Test-NormieBenchRuntime {
        @("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll") |
            Where-Object { -not (Test-Path (Join-Path $env:SystemRoot "System32\$_")) }
    }

    $runtimeMissing = Test-NormieBenchRuntime
    if ($runtimeMissing) {
        if ($nativeArchitecture.ToUpperInvariant() -eq "ARM64") {
            $redistId = "Microsoft.VCRedist.2015+.arm64"
            $redistUrl = "https://aka.ms/vs/17/release/vc_redist.arm64.exe"
        } else {
            $redistId = "Microsoft.VCRedist.2015+.x64"
            $redistUrl = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
        }

        Write-Host ""
        Write-Host "The Microsoft Visual C++ Redistributable is required and is missing:" -ForegroundColor Yellow
        $runtimeMissing | ForEach-Object { Write-Host "  $_" }
        Write-Host ""
        Write-Host "It is not part of Windows, and the benchmark engine cannot start without it."
        Write-Host "It comes from Microsoft and Windows Update keeps it patched."
        Write-Host ""

        # ask, don't assume. scripts answer up front with
        # NORMIEBENCH_INSTALL_VCREDIST=1; non-interactive gets instructions
        # rather than a prompt nobody can see.
        $consented = $env:NORMIEBENCH_INSTALL_VCREDIST -eq "1"
        if (-not $consented) {
            $canAsk = [Environment]::UserInteractive -and -not [Console]::IsInputRedirected
            if ($canAsk) {
                $answer = Read-Host "Install it now from Microsoft? This needs administrator approval. [Y/n]"
                $consented = [string]::IsNullOrWhiteSpace($answer) -or $answer -match '^(y|yes)$'
            }
        }

        if (-not $consented) {
            Write-Host "Install it once, then run normiebench again:"
            Write-Host ""
            Write-Host "    winget install --id $redistId" -ForegroundColor Cyan
            Write-Host ""
            Write-Host "Or download it from $redistUrl"
            Stop-NormieBench "the Visual C++ Redistributable is not installed"
        }

        # winget isn't on every windows build, so fall back to ms's installer.
        # either way the bytes come from microsoft.
        $installed = $false
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            Write-Host "Installing $redistId via winget..." -ForegroundColor Cyan
            & winget install --id $redistId --exact --accept-source-agreements --accept-package-agreements
            $installed = $LASTEXITCODE -eq 0
            if (-not $installed) { Write-Host "winget returned $LASTEXITCODE; trying the direct installer." }
        }
        if (-not $installed) {
            $redistExe = Join-Path ([IO.Path]::GetTempPath()) "normiebench-vc_redist.exe"
            Write-Host "Downloading the Visual C++ Redistributable from Microsoft..." -ForegroundColor Cyan
            Invoke-WebRequest $redistUrl -OutFile $redistExe -UseBasicParsing
            Write-Host "Running the installer. Approve the administrator prompt if it appears."
            $process = Start-Process $redistExe -ArgumentList "/install", "/passive", "/norestart" -Wait -PassThru
            Remove-Item -LiteralPath $redistExe -Force -ErrorAction SilentlyContinue
            # 3010 = worked, wants a reboot. the dll check decides.
            if ($process.ExitCode -notin @(0, 3010)) {
                Write-Host "The installer exited with $($process.ExitCode)."
            }
        }

        # an installer can claim success and still not put it where we look
        $runtimeMissing = Test-NormieBenchRuntime
        if ($runtimeMissing) {
            Write-Host ""
            Write-Host "Still missing after the install attempt:" -ForegroundColor Yellow
            $runtimeMissing | ForEach-Object { Write-Host "  $_" }
            Write-Host "Install it manually, then run normiebench again:"
            Write-Host "    winget install --id $redistId" -ForegroundColor Cyan
            Stop-NormieBench "the Visual C++ Redistributable is still not installed"
        }
        Write-Host "Visual C++ Redistributable installed." -ForegroundColor Green
        Write-Host ""
    }

    $baseUrl = "https://normiebench.com/downloads/$version"
    $localAppData = [Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
    if ([string]::IsNullOrWhiteSpace($localAppData)) {
        Stop-NormieBench "could not determine the per-user local application data directory"
    }
    $installDirectory = Join-Path $localAppData "NormieBench\bin"
    $executable = Join-Path $installDirectory $artifact
    $checksumFile = "$executable.sha256"
    $temporary = "$executable.download"
    New-Item -ItemType Directory -Path $installDirectory -Force | Out-Null

    try {
        $expected = $null
        for ($attempt = 1; $attempt -le 5; $attempt++) {
            try {
                # -UseBasicParsing or ps 5.1 routes through the ie engine and
                # dies where ie was never opened
                Invoke-WebRequest "$baseUrl/$artifact.sha256" -OutFile $checksumFile -UseBasicParsing
                $checksumText = Get-Content -LiteralPath $checksumFile -Raw
                if (-not [string]::IsNullOrWhiteSpace($checksumText)) {
                    $candidate = (($checksumText.Trim() -split "\s+")[0]).ToLowerInvariant()
                    if ($candidate -match "^[a-f0-9]{64}$") {
                        $expected = $candidate
                        break
                    }
                }
            } catch {
                # retry below, fail closed
            }
            if ($attempt -lt 5) { Start-Sleep -Seconds ([Math]::Min([Math]::Pow(2, $attempt - 1), 8)) }
        }
        if (-not $expected) {
            throw "checksum unavailable or invalid after 5 attempts"
        }

        $needsDownload = -not (Test-Path -LiteralPath $executable)
        if (-not $needsDownload) {
            $actual = (Get-FileHash -LiteralPath $executable -Algorithm SHA256).Hash.ToLowerInvariant()
            $needsDownload = $actual -ne $expected
        }
        if ($needsDownload) {
            Write-Host "Downloading normiebench $version..." -ForegroundColor Cyan
            $verified = $false
            for ($attempt = 1; $attempt -le 5; $attempt++) {
                try {
                    Invoke-WebRequest "$baseUrl/$artifact" -OutFile $temporary -UseBasicParsing
                    $actual = (Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash.ToLowerInvariant()
                    if ($actual -eq $expected) {
                        $verified = $true
                        break
                    }
                } catch {
                    # retry below, never run an unverified download
                }
                Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
                if ($attempt -lt 5) { Start-Sleep -Seconds ([Math]::Min([Math]::Pow(2, $attempt - 1), 8)) }
            }
            if (-not $verified) {
                throw "download unavailable or checksum mismatch after 5 attempts"
            }
            Move-Item -LiteralPath $temporary -Destination $executable -Force
        }
    } catch {
        Stop-NormieBench "could not install the verified runner: $($_.Exception.Message)"
    }

    $requestedDevice = "$($env:NORMIEBENCH_DEVICE)".Trim().ToLowerInvariant()
    $device = if ($requestedDevice -in @("cpu", "gpu")) { $requestedDevice } else { "auto" }
    $arguments = @("--device", $device)
    if ($env:NORMIEBENCH_BACKEND -match "^(auto|cpu|cuda|rocm|sycl|vulkan|metal)$") {
        $arguments += @("--backend", $env:NORMIEBENCH_BACKEND.ToLowerInvariant())
    }
    if ($env:NORMIEBENCH_GPU_INDEX -match "^\d+$") {
        $arguments += @("--gpu-index", $env:NORMIEBENCH_GPU_INDEX)
    }
    if ($env:NORMIEBENCH_SINGLE_GPU -eq "1") { $arguments += "--single-gpu" }
    if ($env:NORMIEBENCH_NO_SUBMIT -eq "1") { $arguments += "--no-submit" }

    & $executable @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "normiebench runner exited with code $LASTEXITCODE"
    }
}
