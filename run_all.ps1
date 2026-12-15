# Run both methods with the same 3 seeds, then print the comparison table.
$seeds = 42, 43, 44

foreach ($seed in $seeds) {
    foreach ($method in "full", "lora") {
        python run_experiment.py --method $method --seed $seed
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Run failed: $method seed $seed"
            exit 1
        }
    }
}

python summarize.py