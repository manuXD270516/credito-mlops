# Detiene el servidor de MLflow local (uvicorn y sus workers) iniciado con scripts/mlflow_local.sh.
$pids = (Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue).OwningProcess | Sort-Object -Unique
foreach ($p in $pids) {
  Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $p -or $_.CommandLine -like "*parent_pid=$p*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
}
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*mlflow server*' -or $_.CommandLine -like '*mlflow.server*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
