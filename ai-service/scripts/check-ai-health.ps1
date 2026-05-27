# Exit codes: 0 = current AI build, 1 = unknown, 2 = stale/old build
param([int]$Port = 8000)

try {
    $uri = "http://127.0.0.1:$Port/health"
    $h = (Invoke-WebRequest -Uri $uri -UseBasicParsing -TimeoutSec 2).Content
    if ($h -match 'zeina_metrics' -or $h -notmatch 'pipeline_note') {
        exit 2
    }
    exit 0
}
catch {
    exit 1
}
