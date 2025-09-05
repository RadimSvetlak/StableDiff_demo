import torch
from diffusers import StableDiffusionPipeline

# Path to local converted model (Diffusers format)
MODEL_DIR = r"D:\Radim\blog\linkedin\sd\model"

print("=" * 50)
print("🖌  Stable Diffusion OFFLINE – Scene Builder")
print("=" * 50)
print("Press Enter to use the default value in [brackets].\n")

# Default values for the prompt
defaults = {
    "main_subject": "anthro Haflinger horse",
    "background": "medieval city street",
    "clothing": "wearing light armor",
    "action": "standing happily",
    "details": "cheerful atmosphere, realistic style, SFW, "
               "hyperrealistic, intricate details, 8k, ultra sharp"
}

# Ask user (Enter = use default)
main_subject = input(f"Main subject [{defaults['main_subject']}]: ") or defaults['main_subject']
background   = input(f"Background [{defaults['background']}]: ") or defaults['background']
clothing     = input(f"Clothing [{defaults['clothing']}]: ") or defaults['clothing']
action       = input(f"Action [{defaults['action']}]: ") or defaults['action']
details      = input(f"Details [{defaults['details']}]: ") or defaults['details']

# Build prompt
prompt_parts = [main_subject, background, clothing, action, details]
prompt = ", ".join([p for p in prompt_parts if p.strip()])
print("\n📜 Final prompt:\n" + prompt + "\n")

# Fixed generation settings
GUIDANCE_SCALE = 3
STEPS = 20
OUTPUT_FILE = "output.png"

# Load model (offline)
print("⏳ Loading model...")
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_DIR, torch_dtype=torch.float16
).to("cuda" if torch.cuda.is_available() else "cpu")
pipe.enable_attention_slicing()

# Generate image
print(f"🎨 Generating image with {STEPS} steps, guidance scale {GUIDANCE_SCALE}...")
image = pipe(
    prompt,
    num_inference_steps=STEPS,
    guidance_scale=GUIDANCE_SCALE
).images[0]

# Save result
image.save(OUTPUT_FILE)
print(f"✅ Done! Image saved as {OUTPUT_FILE}")