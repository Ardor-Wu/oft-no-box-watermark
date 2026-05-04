import importlib
import numpy as np
import torch
from PIL import Image


_torchvision_lib = None


def _ensure_torchvision_nms_schema():
    global _torchvision_lib
    try:
        torch._C._dispatch_find_schema_or_throw("torchvision::nms", "")
        return
    except RuntimeError:
        pass

    _torchvision_lib = torch.library.Library("torchvision", "DEF")
    try:
        _torchvision_lib.define("nms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor")
    except RuntimeError:
        pass


_ensure_torchvision_nms_schema()
OfficialTrustMark = getattr(importlib.import_module("trustmark"), "TrustMark")


def _tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    image = image_tensor.detach().float().clamp(-1.0, 1.0)
    image = ((image + 1.0) * 127.5).round().to(torch.uint8)
    image = image.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(image, mode="RGB")


def _pil_to_tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    image_np = np.asarray(image.convert("RGB"), dtype=np.float32)
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1) / 127.5 - 1.0
    return image_tensor.to(device)


def _message_tensor_to_bitstring(message_tensor: torch.Tensor) -> str:
    bits = message_tensor.detach().cpu().numpy().astype(np.float32)
    return "".join("1" if bit > 0.5 else "0" for bit in bits.tolist())


def _bitstring_to_tensor(bitstring: str, payload_length: int, device: torch.device) -> torch.Tensor:
    if len(bitstring) != payload_length:
        bitstring = "0" * payload_length
    values = [float(bit == "1") for bit in bitstring]
    return torch.tensor(values, dtype=torch.float32, device=device)


class TrustMark:
    # Uses upstream TrustMark() defaults directly: Q variant, ECC BCH_5 over secret_len=100
    # (schemaCapacity()=61 here), with internal 256 encode / 245 decode resizing. Removal loads
    # upstream by default but is not exposed through this adapter.

    class Encoder:
        def __init__(self, parent):
            self.parent = parent

        def eval(self):
            return self

        def __call__(self, images: torch.Tensor, messages: torch.Tensor) -> torch.Tensor:
            if images.ndim == 3:
                images = images.unsqueeze(0)
            if messages.ndim == 1:
                messages = messages.unsqueeze(0)

            if images.shape[0] != messages.shape[0]:
                raise ValueError(
                    f"Batch size mismatch: got {images.shape[0]} images and {messages.shape[0]} messages."
                )
            if messages.shape[1] != self.parent.payload_length:
                raise ValueError(
                    "TrustMark default binary payload requires "
                    f"{self.parent.payload_length} bits, got {messages.shape[1]}."
                )

            encoded_images = []
            for image_tensor, message_tensor in zip(images, messages):
                cover = _tensor_to_pil(image_tensor)
                secret = _message_tensor_to_bitstring(message_tensor)
                stego = self.parent.tm.encode(cover, secret, MODE="binary")
                encoded_images.append(_pil_to_tensor(stego, images.device))

            return torch.stack(encoded_images, dim=0)

    class Decoder:
        def __init__(self, parent):
            self.parent = parent

        def eval(self):
            return self

        def __call__(self, images: torch.Tensor) -> torch.Tensor:
            if images.ndim == 3:
                images = images.unsqueeze(0)

            decoded_messages = []
            for image_tensor in images:
                stego = _tensor_to_pil(image_tensor)
                secret, present, _schema = self.parent.tm.decode(stego, MODE="binary")
                if not present:
                    secret = "0" * self.parent.payload_length
                decoded_messages.append(
                    _bitstring_to_tensor(secret, self.parent.payload_length, images.device)
                )

            return torch.stack(decoded_messages, dim=0)

    def __init__(self, device: torch.device):
        self.device = device
        self.tm = OfficialTrustMark(verbose=False)
        self.payload_length = self.tm.schemaCapacity()
        self.encoder = self.Encoder(self)
        self.decoder = self.Decoder(self)
