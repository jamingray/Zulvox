param(
    [string]$OutDir = "target/ci-release-gate",
    [switch]$SkipClippy,
    [switch]$SkipWorkspaceTests
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    Write-Host "=== [1/9] Formatting & Lint ==="
    cargo fmt --all -- --check
    if ($LASTEXITCODE -ne 0) { throw "cargo fmt --check failed" }

    if (-not $SkipClippy) {
        cargo clippy --locked --offline --workspace --all-targets
        if ($LASTEXITCODE -ne 0) { throw "cargo clippy failed" }
        cargo clippy --locked --offline -p zulvox-playtest -p zulvox-export --all-targets --no-deps -- -D warnings
        if ($LASTEXITCODE -ne 0) { throw "cargo clippy (-D warnings on release crates) failed" }
    }

    if (-not $SkipWorkspaceTests) {
        Write-Host "=== [2/9] Locked Offline Workspace Tests ==="
        cargo test --locked --offline --workspace --no-fail-fast
        if ($LASTEXITCODE -ne 0) { throw "cargo test --workspace failed" }
    }

    Write-Host "=== [3/9] Build Release CLI & Player ==="
    cargo build --locked --offline --release -p zulvox-runtime -p zulvox-player
    if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }

    $ZulvoxExe = Join-Path $RepoRoot "target\release\zulvox.exe"
    $PlayerExe = Join-Path $RepoRoot "target\release\zulvox-player.exe"
    if (-not (Test-Path $ZulvoxExe)) { throw "Missing $ZulvoxExe" }
    if (-not (Test-Path $PlayerExe)) { throw "Missing $PlayerExe" }

    Write-Host "=== [4/9] Record GPU Adapter / Backend / Driver / Paths ==="
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    $GfxJson = & $ZulvoxExe graphics-info --json | Out-String
    if ($LASTEXITCODE -ne 0) { throw "zulvox graphics-info failed" }
    $GfxCaps = $GfxJson | ConvertFrom-Json
    Write-Host ("Adapter: {0} | Backend: {1} | Vendor: {2}" -f $GfxCaps.adapter, $GfxCaps.backend, $GfxCaps.vendorName)
    Write-Host ("Zulvox CLI: {0}" -f $ZulvoxExe)
    Write-Host ("Zulvox Player: {0}" -f $PlayerExe)

    Write-Host "=== [5/9] Docgen & Contract Freeze (v3.4.0 + Extended) ==="
    $TmpDoc = Join-Path $OutDir "zulvox-for-ai.md"
    & $ZulvoxExe docgen --out $TmpDoc
    if ($LASTEXITCODE -ne 0) { throw "zulvox docgen failed" }
    $ExpectedDoc = (Get-Content -Raw "docs\for-ai\zulvox-for-ai.md") -replace "`r`n", "`n"
    $ActualDoc = (Get-Content -Raw $TmpDoc) -replace "`r`n", "`n"
    if ($ExpectedDoc -ne $ActualDoc) { throw "docgen output differs from docs/for-ai/zulvox-for-ai.md" }

    & $ZulvoxExe contract-freeze --check "docs\contract\v3.4.0-freeze.json"
    if ($LASTEXITCODE -ne 0) { throw "v3.4.0-freeze.json check failed" }

    & $ZulvoxExe contract-freeze --extended --check "docs\contract\v3.4.0-extended-freeze.json"
    if ($LASTEXITCODE -ne 0) { throw "v3.4.0-extended-freeze.json check failed" }

    Write-Host "=== [6/9] Validate All 26 Scenes & Build All 22 Projects (--require-tsc) ==="
    $Projects = Get-ChildItem -Path "games", "benchmarks" -Directory | Where-Object { Test-Path (Join-Path $_.FullName "zulvox.project.json") } | Sort-Object FullName
    $SceneFiles = Get-ChildItem -Path "games", "benchmarks" -Recurse -Filter "*.scene.json" | Where-Object { $_.FullName -notmatch "\\\.zulvox\\|\\target\\|\\dist\\|\\export\\" } | Sort-Object FullName
    $Selftests = Get-ChildItem -Path "games", "benchmarks" -Recurse -Filter "*.json" | Where-Object { $_.DirectoryName -match "selftest$" } | Sort-Object FullName
    Write-Host ("Discovered: {0} projects, {1} scenes, {2} selftest scenarios" -f $Projects.Count, $SceneFiles.Count, $Selftests.Count)

    foreach ($sc in $SceneFiles) {
        & $ZulvoxExe validate $sc.FullName --json | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "zulvox validate failed for $($sc.FullName)" }
    }
    foreach ($proj in $Projects) {
        & $ZulvoxExe build $proj.FullName --require-tsc --json | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "zulvox build --require-tsc failed for $($proj.FullName)" }
    }

    Write-Host "=== [7/9] Run All 20 Selftest Scenarios + Packaged Windows Title -> Solve ==="
    foreach ($st in $Selftests) {
        $ProjDir = Split-Path -Parent (Split-Path -Parent $st.FullName)
        & $ZulvoxExe run $ProjDir --headless --self-test $st.FullName | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "zulvox run --self-test failed for $($st.FullName)" }
    }

    foreach ($game in @("aether-observatory-3d", "verdant-spire-2d")) {
        $GameDir = Join-Path $RepoRoot "games\$game"
        $GameOut = Join-Path $OutDir "win-$game"
        & $ZulvoxExe export $GameDir --target windows --out $GameOut --profile release --player-bin $PlayerExe --require-tsc --json | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Windows export failed for $game" }
        $Slug = $game
        $GameExe = Join-Path $GameOut "$Slug.exe"
        & $GameExe --verify-pak | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "--verify-pak failed for $GameExe" }
        & $GameExe --scene "scenes/title.scene.json" --frames 5 | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "packaged title run failed for $GameExe" }
        & $GameExe --self-test solve | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "packaged solve run failed for $GameExe" }
        $Shot = Join-Path $GameOut "rendered_frame.png"
        & $GameExe --offscreen --frames 2 --screenshot $Shot | Out-Null
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Shot)) { throw "packaged offscreen screenshot failed for $GameExe" }
    }

    Write-Host "=== [8/9] Export Matrix (Windows + Web) ==="
    $MatrixOut = Join-Path $OutDir "matrix"
    & $ZulvoxExe export-matrix --out $MatrixOut --targets windows,web --profile release --player-bin $PlayerExe --require-tsc
    if ($LASTEXITCODE -ne 0) { throw "zulvox export-matrix failed" }

    Write-Host "=== [9/9] Headless Browser Verification (tools/browser-verify.mjs) ==="
    foreach ($pair in @("games\aether-observatory-3d", "games\verdant-spire-2d", "benchmarks\key-door-3d")) {
        $ProjDir = Join-Path $RepoRoot $pair
        $Leaf = Split-Path -Leaf $pair
        $WebOut = Join-Path $OutDir "web-$Leaf"
        & $ZulvoxExe export $ProjDir --target web --out $WebOut --profile release --require-tsc --json | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Web export failed for $pair" }
        $BvOut = node "tools/browser-verify.mjs" $WebOut | Out-String
        if ($LASTEXITCODE -ne 0) { throw "browser-verify.mjs failed for ${pair}: $BvOut" }
        $Bv = $BvOut | ConvertFrom-Json
        Write-Host ("Browser verified {0}: backend={1}, adapter={2}, browser={3}, scenarios={4}, assertions={5}/{6}" -f $pair, $Bv.backend, $Bv.adapter, $Bv.browserPath, $Bv.scenarios.Count, $Bv.totalAssertionsPassed, $Bv.totalAssertionsChecked)
    }

    Write-Host "ALL RELEASE GATE CHECKS PASSED."
}
finally {
    Pop-Location
}
