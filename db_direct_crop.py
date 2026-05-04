import json
import os
from typing import Any

from datasets import load_dataset
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


DEFAULT_COMMON_512_MANIFEST = (
    'data/DB_image_sample/poloclub___diffusiondb/large_random_1k/common_512_manifest.jsonl'
)


def _read_manifest_rows(manifest_path: str) -> list[dict[str, Any]]:
    with open(manifest_path, 'r', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_native_crop_metadata(row: dict[str, Any], crop_size: int) -> dict[str, Any]:
    width = int(row['width'])
    height = int(row['height'])
    crop_size = int(crop_size)

    if min(width, height) < crop_size:
        raise ValueError(
            f"Cannot take native crop {crop_size} from source {row['stable_id']} with size {width}x{height}"
        )

    left = (width - crop_size) // 2
    top = (height - crop_size) // 2

    return {
        'image_id': row['stable_id'],
        'source_index': int(row['source_index']),
        'source_config': row['source_config'],
        'source_split': row['source_split'],
        'source_width': width,
        'source_height': height,
        'crop_size': crop_size,
        'crop_width': crop_size,
        'crop_height': crop_size,
        'crop_left': left,
        'crop_top': top,
        'crop_right': left + crop_size,
        'crop_bottom': top + crop_size,
        'crop_policy': 'native_center_crop',
        'resize_applied': False,
        'resize_policy': 'none',
    }


def persist_native_crop_metadata(manifest_path: str, crop_size: int, output_path: str | None = None) -> str:
    manifest_path = os.path.abspath(manifest_path)
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(manifest_path),
            f'native_crop_{int(crop_size)}_metadata.jsonl',
        )

    rows = _read_manifest_rows(manifest_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as handle:
        for row in rows:
            _ = handle.write(json.dumps(build_native_crop_metadata(row, crop_size), sort_keys=True) + '\n')

    return output_path


def _native_center_crop(image: Image.Image, crop_size: int) -> Image.Image:
    width, height = image.size
    if min(width, height) < crop_size:
        raise ValueError(f'Cannot crop {crop_size} from image size {width}x{height}')
    left = (width - crop_size) // 2
    top = (height - crop_size) // 2
    return image.crop((left, top, left + crop_size, top + crop_size))


def _to_hidden_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    tensor = torch.tensor(array).permute(2, 0, 1) / 255.0
    tensor = (tensor - 0.5) / 0.5
    return tensor


class DiffusionDBManifestNativeCropDataset(Dataset[dict[str, Any]]):
    def __init__(self, manifest_path: str, crop_size: int, cache_dir: str = './data/DB_image_sample'):
        self.manifest_path: str = os.path.abspath(manifest_path)
        self.crop_size: int = int(crop_size)
        self.rows: list[dict[str, Any]] = _read_manifest_rows(self.manifest_path)
        if not self.rows:
            raise ValueError(f'Empty manifest: {self.manifest_path}')

        first_row = self.rows[0]
        self.hf_dataset: Any = load_dataset(
            first_row['source_dataset'],
            first_row['source_config'],
            split=first_row['source_split'],
            cache_dir=cache_dir,
        )
        self.metadata_path: str = persist_native_crop_metadata(self.manifest_path, self.crop_size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        item = self.hf_dataset[int(row['source_index'])]
        image = item['image']
        if image.size != (int(row['width']), int(row['height'])):
            raise ValueError(
                f"Manifest size mismatch for {row['stable_id']}: manifest={row['width']}x{row['height']} "
                f"dataset={image.size[0]}x{image.size[1]}"
            )

        crop_metadata = build_native_crop_metadata(row, self.crop_size)
        cropped = _native_center_crop(image, self.crop_size)

        return {
            'image': _to_hidden_tensor(cropped),
            'image_id': crop_metadata['image_id'],
            'crop_metadata': json.dumps(crop_metadata, sort_keys=True),
            'metadata_path': self.metadata_path,
        }
