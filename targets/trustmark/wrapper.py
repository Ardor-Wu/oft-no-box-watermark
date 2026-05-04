from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import torch
from PIL import Image


class TrustMarkModel:
    class Encoder:
        parent: "TrustMarkModel"

        def __init__(self, parent: "TrustMarkModel"):
            self.parent = parent

        def eval(self):
            pass

        def __call__(self, images: torch.Tensor, messages: torch.Tensor) -> torch.Tensor:
            if images.ndim == 3:
                images = images.unsqueeze(0)
            if messages.ndim == 1:
                messages = messages.unsqueeze(0)

            if images.shape[0] != messages.shape[0]:
                raise ValueError("images and messages must have the same batch size")

            encoded = []
            for image, message in zip(images, messages):
                cover = self.parent._tensor_to_pil(image)
                bitstring = self.parent._message_tensor_to_bitstring(message)
                stego = self.parent.tm.encode(cover, bitstring, MODE="binary")
                encoded.append(self.parent._pil_to_tensor(stego))

            return torch.stack(encoded, dim=0).to(images.device)

    class Decoder:
        parent: "TrustMarkModel"

        def __init__(self, parent: "TrustMarkModel"):
            self.parent = parent

        def eval(self):
            pass

        def __call__(self, images: torch.Tensor) -> torch.Tensor:
            if images.ndim == 3:
                images = images.unsqueeze(0)

            decoded = []
            for image in images:
                stego = self.parent._tensor_to_pil(image)
                secret, present, _schema = self.parent.tm.decode(stego, MODE="binary")
                decoded.append(self.parent._bitstring_to_tensor(secret if present else ""))

            return torch.stack(decoded, dim=0).to(images.device)

    device: torch.device | str
    tm_device: str
    tm: Any
    capacity: int
    encoder: "TrustMarkModel.Encoder"
    decoder: "TrustMarkModel.Decoder"

    def __init__(self, device: torch.device | str, verbose: bool = False):
        official_module = importlib.import_module("trustmark")
        OfficialTrustMark = official_module.TrustMark

        self.device = device
        self.tm_device = self._resolve_trustmark_device(device)
        self.tm = OfficialTrustMark(device=self.tm_device, verbose=verbose, loadRemover=False)
        self.capacity = self.tm.schemaCapacity()
        self.encoder = self.Encoder(self)
        self.decoder = self.Decoder(self)

    @staticmethod
    def _resolve_trustmark_device(device: torch.device | str) -> str:
        if isinstance(device, torch.device):
            requested = device.type
        else:
            requested = str(device)
        if requested.startswith("cuda") and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    @staticmethod
    def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
        tensor = image.detach().cpu().clamp(-1.0, 1.0)
        tensor = ((tensor + 1.0) * 127.5).round().to(torch.uint8)
        array = tensor.permute(1, 2, 0).numpy()
        return Image.fromarray(array, mode="RGB")

    @staticmethod
    def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
        array = np.asarray(image.convert("RGB"), dtype=np.float32)
        return torch.from_numpy(array).permute(2, 0, 1) / 127.5 - 1.0

    @staticmethod
    def _message_tensor_to_bitstring(message: torch.Tensor) -> str:
        bits = (message.detach().cpu().flatten() > 0.5).to(torch.int32).tolist()
        return "".join(str(bit) for bit in bits)

    def _bitstring_to_tensor(self, bitstring: str) -> torch.Tensor:
        bitstring = str(bitstring)[: self.capacity]
        padded = bitstring + ("0" * (self.capacity - len(bitstring)))
        bits = [float(bit == "1") for bit in padded]
        return torch.tensor(bits, dtype=torch.float32)
