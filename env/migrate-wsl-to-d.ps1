# 把 WSL 发行版从 C 盘迁到 D 盘（C 盘只剩 30.8 GB，vhdx 已占 16.55 GB）
#
# 顺序：关机 -> 导出到 D -> 注销(删 C 盘 vhdx) -> 从 D 的 tar 导入到 D
# tar 保留在 D 作为回滚备份，确认新发行版可用后再由人决定是否删除。
#
# 注意：注销会删除 C:\wsl\ubuntu-20.04\ext4.vhdx，所以必须先成功导出并校验 tar 大小。

$ErrorActionPreference = 'Stop'

$distro   = 'Ubuntu-20.04'
$tarDir   = 'D:\wsl-migrate'
$tarPath  = Join-Path $tarDir 'ubuntu-20.04.tar'
$newDir   = 'D:\wsl\ubuntu-20.04'

Write-Host '=== 1. 关闭 WSL ==='
wsl.exe --shutdown
Start-Sleep -Seconds 5

Write-Host '=== 2. 确认没有残留进程 ==='
$probe = (& wsl.exe -l -v 2>&1 | Out-String)
Write-Host $probe

Write-Host '=== 3. 准备 D 盘目录 ==='
New-Item -ItemType Directory -Path $tarDir -Force | Out-Null
New-Item -ItemType Directory -Path $newDir -Force | Out-Null

Write-Host '=== 4. 导出到 D 盘 ==='
$sw = [System.Diagnostics.Stopwatch]::StartNew()
wsl.exe --export $distro $tarPath
$sw.Stop()
if (-not (Test-Path $tarPath)) { throw '导出失败：找不到 tar 文件' }
$tarGB = (Get-Item $tarPath).Length / 1GB
Write-Host ("tar = {0:N2} GB，耗时 {1:N1} 分钟" -f $tarGB, $sw.Elapsed.TotalMinutes)
if ($tarGB -lt 3) { throw "tar 体积异常（$tarGB GB），中止，未注销旧发行版" }

Write-Host '=== 5. 注销旧发行版（释放 C 盘）==='
wsl.exe --unregister $distro

Write-Host '=== 6. 从 D 盘 tar 导入到 D 盘 ==='
$sw2 = [System.Diagnostics.Stopwatch]::StartNew()
wsl.exe --import $distro $newDir $tarPath --version 2
$sw2.Stop()
Write-Host ("导入耗时 {0:N1} 分钟" -f $sw2.Elapsed.TotalMinutes)

Write-Host '=== 7. 校验 ==='
wsl.exe -d $distro -u root -- bash -c "echo '--- 目录 ---'; ls /root/pusht; echo '--- 环境 ---'; ls /opt/miniforge3/envs; echo '--- torch ---'; /opt/miniforge3/envs/robodiff-gpu/bin/python -c 'import torch;print(torch.__version__, torch.cuda.is_available())'"

Write-Host '=== 8. 结果 ==='
wsl.exe -l -v
Get-ChildItem 'D:\wsl' -Recurse -File | Select-Object FullName, @{n='GB';e={[math]::Round($_.Length/1GB,2)}} | Format-Table -AutoSize
Write-Host ('C 盘可用: {0:N1} GB' -f ((Get-PSDrive C).Free / 1GB))
