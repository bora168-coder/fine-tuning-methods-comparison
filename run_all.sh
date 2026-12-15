#!/usr/bin.env bash
# Run both methods with the same 3 seeds, then print the comparison table.
set -e # stop at the first error

for seedin 42 43 44; do
    python run_experiment.py --method full --sedd "$seed"
    python run_experiment.py --method lora --sedd "$seed"
done

python summarize.py