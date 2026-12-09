# 把 WSL 发行版从系统盘迁到数据盘。
#
# 本复现踩到的场景：C 盘只剩 30.8 GB，而 WSL 的 ext4.vhdx 已占 16.55 GB，
# 且训练会持续往里写 checkpoint（每个约 1 GB）。迁移后 C 盘释放 16.55 GB。
#
# 流程：关机 -> 导出 tar 到目标盘 -> 注销(删除旧 vhdx) -> 从 tar 导入到目标盘
# tar 保留作为回滚备份，确认新发行版可用后再由人决定是否删除。
#
# ⚠️ 注销会删除旧 vhdx，所以必须先成功导出并校验 tar 体积。
#
# 用法:
#   pwsh -File env/migrate-wsl-to-d.ps1
#   pwsh -File env/migrate-wsl-to-d.ps1 -Distro Ubuntu-20.04 -TargetRoot 'D:\wsl'
param(
  [string]$Distro = 'Ubuntu-20.04',
  [string]$TargetRoot = 'D:\wsl',
  [string]$TarDir = 'D:\wsl-migrate',
  [int]$MinTarGB = 3
)

$ErrorActionPreference = 'Stop'

$tarPath = Join-Path $TarDir "$Distro.tar"
$newDir  = Join-Path $TargetRoot $Distro

Write-Host "=== 0. 参数 ==="
Write-Host "  发行版   : $Distro"
Write-Host "  目标目录 : $newDir"
Write-Host "  备份 tar : $tarPath"

Write-Host '=== 1. 关闭 WSL ==='
wsl.exe --shutdown
Start-Sleep -Seconds 5

Write-Host '=== 2. 当前状态 ==='
& wsl.exe -l -v

Write-Host '=== 3. 准备目录 ==='
New-Item -ItemType Directory -Path $TarDir -Force | Out-Null
New-Item -ItemType Directory -Path $newDir  -Force | Out-Null

Write-Host '=== 4. 导出到备份 tar ==='
$sw = [System.Diagnostics.Stopwatch]::StartNew()
wsl.exe --export $Distro $tarPath
$sw.Stop()
if (-not (Test-Path $tarPath)) { throw '导出失败：找不到 tar 文件' }
$tarGB = (Get-Item $tarPath).Length / 1GB
Write-Host ("  tar = {0:N2} GB，耗时 {1:N1} 分钟" -f $tarGB, $sw.Elapsed.TotalMinutes)
if ($tarGB -lt $MinTarGB) { throw "tar 体积异常（$tarGB GB），中止，未注销旧发行版" }

Write-Host '=== 5. 注销旧发行版（释放系统盘）==='
wsl.exe --unregister $Distro

Write-Host '=== 6. 从 tar 导入到目标目录 ==='
$sw2 = [System.Diagnostics.Stopwatch]::StartNew()
wsl.exe --import $Distro $newDir $tarPath --version 2
$sw2.Stop()
Write-Host ("  导入耗时 {0:N1} 分钟" -f $sw2.Elapsed.TotalMinutes)

Write-Host '=== 7. 校验 ==='
wsl.exe -d $Distro -u root -- bash -lc @'
echo "--- home ---"; ls -a ~ | head -10
echo "--- conda envs ---"; ls /opt/miniforge3/envs 2>/dev/null || echo "(无)"
echo "--- torch ---"; /opt/miniforge3/envs/robodiff-gpu/bin/python -c "import torch;print(torch.__version__, torch.cuda.is_available())" 2>/dev/null || echo "(未装)"
'@

Write-Host '=== 8. 结果 ==='
& wsl.exe -l -v
Get-ChildItem $TargetRoot -Recurse -File -ErrorAction SilentlyContinue |
  Select-Object FullName, @{n='GB';e={[math]::Round($_.Length/1GB,2)}} | Format-Table -AutoSize
Write-Host ('系统盘可用: {0:N1} GB' -f ((Get-PSDrive ($TargetRoot.Substring(0,1)) ).Free / 1GB))
Write-Host ''
Write-Host "回滚包保留在 $tarPath，确认新发行版可用后可自行删除。"
