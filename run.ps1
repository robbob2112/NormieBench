# Run the local Python benchmark with the arguments supplied by the operator.
$runner = Join-Path $PSScriptRoot 'runner\normiebench.py'
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 $runner @args
} else {
    & python $runner @args
}
