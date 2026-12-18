# Play a best of 3 against the trained fighter on your own Windows computer.
#
#   .\play.bat <your Minecraft name> [best|late|middle|early]
#   powershell -ExecutionPolicy Bypass -File play.ps1 <your Minecraft name> [best|late|middle|early] [-Port 25570]
#
# Then open Minecraft 1.21.11, join localhost:25570 and type go in chat. Ctrl-C stops the fight and the server.
# The first run installs what it needs inside this folder and asks you to accept the Minecraft EULA.
# It does the same steps as play.sh, with Windows paths and no WSL. The live neuron page of play.sh is off here, because
# its feed uses a Unix socket that Windows Python does not have. The fight is the same.

param(
  [Parameter(Position = 0)] [string] $Player = '',
  [Parameter(Position = 1)] [string] $Level = 'best',
  [int] $Port = 0
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location -LiteralPath $PSScriptRoot

$Server = 'runs\one-v-one'
$Duel = 'bridge\danger_sensing_agents\demo\aggressive_fighter\duel.js'
$EulaUrl = 'https://aka.ms/MinecraftEULA'
$PaperVersion = '1.21.11'
$PaperApi = "https://fill.papermc.io/v3/projects/paper/versions/$PaperVersion/builds/latest"
$NodeMajor = 22
$JavaMajor = 21

function Stop-WithError([string] $Message) {
  [Console]::Error.WriteLine("Error: $Message")
  exit 1
}

# Runs a program and gives back its output as one string, or $null when it cannot run
function Get-Output([string] $Exe, [string[]] $Arguments) {
  $old = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try {
    $text = (& $Exe @Arguments 2>&1 | ForEach-Object { "$_" }) -join "`n"
    if ($LASTEXITCODE -ne 0) { return $null }
    return $text
  } catch {
    return $null
  } finally {
    $ErrorActionPreference = $old
  }
}

function Get-JavaMajor([string] $Exe) {
  $text = Get-Output $Exe @('-version')
  if ($text -and $text -match 'version "(\d+)(\.(\d+))?') {
    $major = [int] $Matches[1]
    if ($major -eq 1 -and $Matches[3]) { $major = [int] $Matches[3] }
    return $major
  }
  return 0
}

# The Java to run the server: JAVA_HOME, then java on the PATH, then the Java that the Minecraft launcher installs
function Find-Java {
  $candidates = @()
  if ($env:ONE_V_ONE_JAVA) { $candidates += $env:ONE_V_ONE_JAVA }
  if ($env:JAVA_HOME) { $candidates += (Join-Path $env:JAVA_HOME 'bin\java.exe') }
  $onPath = Get-Command java -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($onPath) { $candidates += $onPath.Source }
  $runtimes = @(
    (Join-Path $env:APPDATA '.minecraft\runtime'),
    (Join-Path $env:LOCALAPPDATA 'Packages\Microsoft.4297127D64EC6_8wekyb3d8bbwe\LocalCache\Local\runtime'),
    (Join-Path ${env:ProgramFiles(x86)} 'Minecraft Launcher\runtime')
  )
  foreach ($root in $runtimes) {
    if ($root -and (Test-Path -LiteralPath $root)) {
      $candidates += Get-ChildItem -LiteralPath $root -Recurse -Filter java.exe -ErrorAction SilentlyContinue |
        Where-Object { $_.Directory.Name -eq 'bin' } | Sort-Object FullName -Descending | ForEach-Object { $_.FullName }
    }
  }
  foreach ($exe in $candidates) {
    if ($exe -and (Test-Path -LiteralPath $exe) -and (Get-JavaMajor $exe) -ge $JavaMajor) { return $exe }
  }
  return $null
}

# A real Python 3, skipping the Microsoft Store shortcut that only says Python is missing
function Find-Python {
  foreach ($try in @(@('py', '-3'), @('python'), @('python3'))) {
    $exe = $try[0]
    $rest = @($try | Select-Object -Skip 1)
    if (-not (Get-Command $exe -CommandType Application -ErrorAction SilentlyContinue)) { continue }
    $version = Get-Output $exe ($rest + @('-c', 'import sys; print(sys.version_info[0])'))
    if ($version -and $version.Trim() -eq '3') { return , $try }
  }
  return $null
}

if (-not $Player) { Stop-WithError 'Usage: .\play.bat <your Minecraft name> [best|late|middle|early]' }
switch ($Level) {
  'best' { $Weights = 'weights/best_aggressive_1v1_demo/policy.npz' }
  { $_ -in @('late', 'middle', 'early') } { $Weights = "weights/training_stages/$Level/policy.npz" }
  default { Stop-WithError "The fighter can be best, late, middle or early, got $Level" }
}

if (-not (Get-Command node -CommandType Application -ErrorAction SilentlyContinue)) { Stop-WithError "node is required. Get Node $NodeMajor or newer from https://nodejs.org" }
if (-not (Get-Command npm.cmd -CommandType Application -ErrorAction SilentlyContinue)) { Stop-WithError 'npm is required. It comes with Node, from https://nodejs.org' }
$nodeFound = Get-Output 'node' @('-p', "process.versions.node.split('.')[0]")
if (-not $nodeFound -or [int] $nodeFound.Trim() -lt $NodeMajor) { Stop-WithError "Node $NodeMajor or newer is required." }

$Java = Find-Java
if (-not $Java) { Stop-WithError "Java $JavaMajor or newer is required. Get it from https://adoptium.net, or start Minecraft 1.21.11 once with the official launcher, which installs one." }

$Python = Find-Python
if (-not $Python) { Stop-WithError 'Python 3 is required. Get it from https://www.python.org' }

if (-not (Test-Path -LiteralPath 'bridge\node_modules\mineflayer')) {
  Write-Host "Installing the bot's packages."
  Push-Location bridge
  & npm.cmd ci --no-audit --no-fund --loglevel=error
  $code = $LASTEXITCODE
  Pop-Location
  if ($code -ne 0) { Stop-WithError 'npm ci failed in bridge.' }
}

$VenvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $VenvPython) -or $null -eq (Get-Output $VenvPython @('-c', 'import numpy'))) {
  Write-Host 'Installing numpy in .venv.'
  $pyExe = $Python[0]
  $pyRest = @($Python | Select-Object -Skip 1)
  & $pyExe @pyRest -m venv .venv
  if ($LASTEXITCODE -ne 0) { Stop-WithError 'Python could not make the .venv folder.' }
  & $VenvPython -m pip install --quiet --disable-pip-version-check numpy
  if ($LASTEXITCODE -ne 0) { Stop-WithError 'numpy could not be installed.' }
}

New-Item -ItemType Directory -Force -Path $Server | Out-Null
$paper = Get-ChildItem -LiteralPath $Server -Filter 'paper-*.jar' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $paper) {
  Write-Host "Downloading the Paper $PaperVersion server."
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
  $agent = 'play.ps1 (a local Minecraft fight launcher)'
  try {
    $build = Invoke-RestMethod -Uri $PaperApi -UserAgent $agent -UseBasicParsing -TimeoutSec 30
  } catch {
    Stop-WithError "Could not read build information from $PaperApi"
  }
  $file = $build.downloads.'server:default'
  if (-not $file -or -not $file.name -or -not $file.url -or -not $file.checksums.sha256) { Stop-WithError 'The build information is missing the file name, link or checksum.' }
  $name = [string] $file.name
  if ($name -notmatch '^[A-Za-z0-9_-][A-Za-z0-9._-]*\.jar$' -or $name.Contains('..')) { Stop-WithError "Unexpected file name in build information: $name" }
  $part = Join-Path $Server "$name.part"
  try {
    Invoke-WebRequest -Uri $file.url -OutFile $part -UserAgent $agent -UseBasicParsing -TimeoutSec 600
  } catch {
    Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
    Stop-WithError 'The server could not be downloaded.'
  }
  $actual = (Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($actual -ne ([string] $file.checksums.sha256).ToLowerInvariant()) {
    Remove-Item -LiteralPath $part -Force
    Stop-WithError "Checksum mismatch for $name. The file was not installed."
  }
  Move-Item -LiteralPath $part -Destination (Join-Path $Server $name) -Force
  $paper = Get-Item -LiteralPath (Join-Path $Server $name)
}

$eula = Join-Path $Server 'eula.txt'
$accepted = (Test-Path -LiteralPath $eula) -and (Select-String -LiteralPath $eula -Pattern '^eula=true$' -Quiet)
if (-not $accepted) {
  Write-Host "This runs a Minecraft server, which needs you to accept the Minecraft EULA: $EulaUrl"
  $answer = Read-Host 'Type yes if you have read it and accept it'
  if ($answer -ne 'yes') { Stop-WithError 'The EULA was not accepted, so nothing was started.' }
  [IO.File]::WriteAllText((Join-Path $PSScriptRoot $eula), "eula=true`n")
}

if ($Port -gt 0) {
  $env:ONE_V_ONE_PORT = "$Port"
  if (-not $env:ONE_V_ONE_CONSOLE_PORT) { $env:ONE_V_ONE_CONSOLE_PORT = "$($Port + 1)" }
}
$gamePort = if ($env:ONE_V_ONE_PORT) { $env:ONE_V_ONE_PORT } else { '25570' }

Write-Host "Starting the $Level fighter. Join localhost:$gamePort in Minecraft 1.21.11 as $Player and type go in chat."
$env:DEMO_PLAYER = $Player
$env:DEMO_NEURONS_PORT = '0'
$env:DEMO_PYTHON = $VenvPython
$env:DEMO_DUEL = Join-Path $PSScriptRoot $Duel
# No label after the fighter's name, as in play.sh. PowerShell cannot set an empty variable, and unset gives the same
Remove-Item Env:\DEMO_FIGHTER_LABEL -ErrorAction SilentlyContinue
$env:DEMO_PILLARS = '0'
$env:FIGHTER_WEIGHTS = $Weights
$env:ONE_V_ONE_PAPER = $paper.FullName
$env:ONE_V_ONE_JAVA = $Java
& node bridge\danger_sensing_agents\demo\one_v_one.js
exit $LASTEXITCODE
