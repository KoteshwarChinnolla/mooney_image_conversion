
from pathlib import Path
from transformers import pipeline
from PIL import Image
import torch

# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]
INPUT_DIR = BASE_DIR / "mooney"
OUTPUT_DIR = BASE_DIR / "output" / "depth_mooney"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model configuration
checkpoint = "depth-anything/Depth-Anything-V2-base-hf"

print("Loading locally cached Depth Anything V2 model...")

device = 0 if torch.cuda.is_available() else -1

pipe = pipeline(
    "depth-estimation",
    model=checkpoint,
    device=device,
    kwargs={"local_files_only": True}
)

print("Model loaded successfully!")

# Supported image formats
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

image_files = [
    f for f in INPUT_DIR.iterdir()
    if f.is_file() and f.suffix.lower() in extensions
]

if not image_files:
    raise FileNotFoundError(f"No images found in {INPUT_DIR}")

print(f"Found {len(image_files)} images.")

# Run depth estimation
for image_path in image_files:

    print(f"Processing: {image_path.name}")

    image = Image.open(image_path).convert("RGB")

    result = pipe(image)

    # Extract predicted depth map
    depth_image = result["depth"]

    # Save depth map
    output_path = OUTPUT_DIR / f"{image_path.stem}_depth.png"

    depth_image.save(output_path)

    print(f"Saved: {output_path}")

print("\nDepth estimation completed!")
print(f"All results saved in: {OUTPUT_DIR}")
