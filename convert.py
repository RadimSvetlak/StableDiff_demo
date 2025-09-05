# coding=utf-8
"""Conversion script for the LDM checkpoints with safetensors + offline mode."""

import argparse
import importlib
import torch
from diffusers.pipelines.stable_diffusion.convert_from_ckpt import download_from_original_stable_diffusion_ckpt

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to the checkpoint to convert.")
    parser.add_argument("--original_config_file", type=str, required=True, help="YAML config file for the model.")
    parser.add_argument("--dump_path", type=str, required=True, help="Path to the output model folder.")
    parser.add_argument("--from_safetensors", action="store_true", help="Load checkpoint with safetensors.")
    parser.add_argument("--to_safetensors", action="store_true", help="Save pipeline in safetensors format.")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use (cpu or cuda).")
    parser.add_argument("--half", action="store_true", help="Save weights in half precision.")
    parser.add_argument("--pipeline_class_name", type=str, help="Optional pipeline class name.")

    args = parser.parse_args()

    # Dynamické načtení pipeline třídy (pokud je potřeba)
    if args.pipeline_class_name:
        library = importlib.import_module("diffusers")
        pipeline_class = getattr(library, args.pipeline_class_name)
    else:
        pipeline_class = None

    # Načtení checkpointu
    checkpoint_data = None
    if args.from_safetensors:
        from safetensors.torch import load_file as safe_load
        print(f"Loading safetensors checkpoint from {args.checkpoint_path} ...")
        checkpoint_data = safe_load(args.checkpoint_path, device=args.device)

    # Konverze – čistě offline
    pipe = download_from_original_stable_diffusion_ckpt(
        checkpoint_path_or_dict=checkpoint_data if checkpoint_data is not None else args.checkpoint_path,
        original_config_file=args.original_config_file,
        from_safetensors=args.from_safetensors,
        device=args.device,
        pipeline_class=pipeline_class,
        local_files_only=True,          # <<< offline režim
        load_safety_checker=False       # <<< vypne safety checker
    )

    if args.half:
        pipe.to(dtype=torch.float16)

    pipe.save_pretrained(args.dump_path, safe_serialization=args.to_safetensors)

    print(f"✅ Model converted and saved to: {args.dump_path}")