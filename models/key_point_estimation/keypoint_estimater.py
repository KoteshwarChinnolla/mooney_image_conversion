
from pathlib import Path

import torch
import numpy as np
import cv2

from PIL import Image
from transformers import (
    AutoImageProcessor,
    SuperPointForKeypointDetection
)

# --------------------------------------------------
# 1. Project directories
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = BASE_DIR / "mooney"
OUTPUT_DIR = BASE_DIR / "output" / "superpoint_mooney"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Model configuration
# --------------------------------------------------

checkpoint = "magic-leap-community/superpoint"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")
print("Loading locally cached SuperPoint model...")

processor = AutoImageProcessor.from_pretrained(
    checkpoint
)

model = SuperPointForKeypointDetection.from_pretrained(
    checkpoint
)

model = model.to(device)
model.eval()

print("SuperPoint model loaded successfully!")

# --------------------------------------------------
# 3. Find input images
# --------------------------------------------------

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

image_files = sorted([
    f for f in INPUT_DIR.iterdir()
    if f.is_file() and f.suffix.lower() in extensions
])

if not image_files:
    raise FileNotFoundError(
        f"No images found in {INPUT_DIR}"
    )

print(f"Found {len(image_files)} images.")

# --------------------------------------------------
# 4. Keypoint detection and visualization
# --------------------------------------------------

for image_path in image_files:

    print(f"\nProcessing: {image_path.name}")

    image = Image.open(image_path).convert("RGB")

    # Prepare model input
    inputs = processor(
        image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Run inference
    with torch.inference_mode():
        outputs = model(**inputs)

    # Post-process keypoints
    image_sizes = [
        (image.height, image.width)
    ]

    results = processor.post_process_keypoint_detection(
        outputs,
        image_sizes
    )

    # Extract predictions
    keypoints = results[0]["keypoints"].detach().cpu().numpy()
    scores = results[0]["scores"].detach().cpu().numpy()
    descriptors = results[0]["descriptors"].detach().cpu().numpy()

    # --------------------------------------------------
    # 5. Draw keypoints
    # --------------------------------------------------

    output_image = np.array(image).copy()

    for (x, y), score in zip(keypoints, scores):

        cv2.circle(
            output_image,
            (int(round(x)), int(round(y))),
            2,
            (0, 255, 255),
            -1
        )

    # --------------------------------------------------
    # 6. Save visualization
    # --------------------------------------------------

    visualization_path = (
        OUTPUT_DIR / f"{image_path.stem}_superpoint.png"
    )

    Image.fromarray(output_image).save(visualization_path)

    # --------------------------------------------------
    # 7. Save numerical predictions
    # --------------------------------------------------

    data_path = (
        OUTPUT_DIR / f"{image_path.stem}_keypoints.npz"
    )

    np.savez_compressed(
        data_path,
        keypoints=keypoints,
        scores=scores,
        descriptors=descriptors
    )

    print(f"Detected keypoints: {len(keypoints)}")
    print(f"Saved visualization: {visualization_path.name}")
    print(f"Saved data: {data_path.name}")

print("\nSuperPoint inference completed!")
print(f"Results directory: {OUTPUT_DIR}")
