import os
os.environ["LOGURU_LEVEL"] = "DEBUG"
os.environ["TRANSFORMERS_VERBOSITY"] = "debug"
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor import oneshot

recipe = [
    SmoothQuantModifier(smoothing_strength=0.8)
]

oneshot(
    model="/mnt/c/Users/uh/code/ckpt/Qwen2.5-0.5B-Instruct",
    dataset="open_platypus",
    recipe=recipe,
    output_dir="qwen-w8a8",
    max_seq_length=2048,
    num_calibration_samples=512,
)