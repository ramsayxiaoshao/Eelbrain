$ErrorActionPreference = 'Stop'

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$visualStudioPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $visualStudioPath) {
    throw 'Visual Studio C++ Build Tools were not found.'
}
$developerCommand = Join-Path $visualStudioPath 'Common7\Tools\VsDevCmd.bat'
$pythonExecutable = 'C:\Users\RTX5090\miniconda3\envs\eelbrain-pipeline\python.exe'
$buildCommand = "call `"$developerCommand`" -arch=x64 -host_arch=x64 && `"$pythonExecutable`" setup_claude.py build_ext --inplace"
& cmd.exe /d /c $buildCommand
if ($LASTEXITCODE) {
    exit $LASTEXITCODE
}
