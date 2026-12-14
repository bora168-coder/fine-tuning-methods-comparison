# fine-tuning-methods-comparison

A controlled comparsion of two training method on the same pretrained Hugging Face model.

## Methods 
- **Control (Baseline):** Full fine-tuning
- **Experimental:** LoRA (parameter-efficient fine-tuning)

## What We Measure

- Accuracy and F1 score
- Training time
- Peak GPU memory (VRAM)
- Inference latency

## How to Run

1. Install the libraries:
   pip install -r requirements.txt
2. Run all experiments:
   bash run_all.sh

## Author

PONLOENG BORA, ACLEDA UNIVERSIT OF BUSINESS