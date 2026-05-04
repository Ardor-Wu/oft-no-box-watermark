import os
import numpy as np
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm

# Load the dataset with the `large_random_1k` subset
dataset = load_dataset('poloclub/diffusiondb', 'large_random_1k')

# Directory to save images
output_dir = "${REPO_ROOT}/datasets/diffusiondb_images"
os.makedirs(output_dir, exist_ok=True)

# Save images as PNG files
for idx, item in tqdm(enumerate(dataset["train"])):
    image_array = np.array(item["image"])  # Extract image array
    image = Image.fromarray(image_array)  # Convert to PIL image

    # Create a filename and save as PNG
    filename = os.path.join(output_dir, f"image_{idx:04d}.png")
    image.save(filename, format="PNG")

    if idx % 100 == 0:
        print(f"Saved {idx + 1}/{len(dataset['train'])} images...")

print(f"All images saved to {output_dir}.")
