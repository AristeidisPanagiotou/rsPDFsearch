$env:Path = 'C:\Users\Aris_\AppData\Local\Programs\WinLibs\mingw64\bin;' + $env:Path
$env:Path = 'C:\Users\Aris_\.cargo\bin;' + $env:Path
$log = Join-Path $PSScriptRoot ('e2e_rerank_run_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.log')
& (Join-Path $PSScriptRoot 'e2e_rerank.ps1') *>&1 | Tee-Object -FilePath $log | Select-String -Pattern '===|\[PASS\]|\[FAIL\]|hit rate|warm latency|ALL ACCEPTANCE|FAILED STAGES|error|panicked' | Select-Object -First 80
Write-Output ('--- tail of ' + $log + ' ---')
Get-Content $log -Tail 25
