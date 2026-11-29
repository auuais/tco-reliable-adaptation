# Run the bare-template cold bootstrap with no network, GPU, checkpoints or room inputs.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$source = Join-Path $project 'reports/tco_frontier_v1/portability'
$receipt = Join-Path $source 'transfer.json'
$sourceHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $receipt).Hash.ToLowerInvariant()
$template = 'pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel@sha256:3d614dfd422b7e43647491cbf07d6acc516c032fc49c594a94afdebd52552fb9'
$flags = @('run', '--rm', '--pull=never', '--network=none', '--cpus=1', '--memory=3g',
           '--env=OPENBLAS_NUM_THREADS=1', '--env=OMP_NUM_THREADS=1', '--env=PYTHONDONTWRITEBYTECODE=1')
$binds = @{
    '/pilot/scripts' = (Join-Path $source 'bundle/scripts')
    '/pilot/third_party' = (Join-Path $source 'bundle/third_party')
    '/pilot/configs' = (Join-Path $source 'bundle/configs')
    '/pilot/manifests' = (Join-Path $source 'bundle/manifests')
    '/pilot/gsplat_cuda.so' = (Join-Path $source 'bundle/gsplat_cuda.so')
    '/incoming/transfer.json' = $receipt
    '/incoming/runtime.tar.gz' = (Join-Path $project 'cloud/tco_runtime.tar.gz')
    '/incoming/install_cloud_runtime.py' = (Join-Path $PSScriptRoot 'install_cloud_runtime.py')
    '/incoming/bootstrap.py' = (Join-Path $PSScriptRoot 'bootstrap_tco_frontier_portability.py')
}
foreach ($binding in $binds.GetEnumerator()) {
    $absolute = (Resolve-Path -LiteralPath $binding.Value).Path
    $flags += @('--mount', "type=bind,source=$absolute,target=$($binding.Key),readonly")
}
$stamp = [DateTimeOffset]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
$log = Join-Path $source "cold-rehearsal-$stamp.log"
$flags += @('--entrypoint', 'python', $template, '-B', '/incoming/bootstrap.py', 'rehearse',
            '--bundle', '/pilot', '--transfer', '/incoming/transfer.json', '--transfer-sha256', $sourceHash,
            '--runtime', '/incoming/runtime.tar.gz', '--installer', '/incoming/install_cloud_runtime.py',
            '--work', '/tmp/tco-cold-pilot')
& docker @flags *> $log
if ($LASTEXITCODE -ne 0) {
    Get-Content -LiteralPath $log -Tail 16
    throw "Offline cold rehearsal failed. Full output saved to $log"
}
Get-Content -LiteralPath $log -Tail 1
