import torch
import numpy as np
import cv2
from PIL import Image

class VitAttentionRollout:
    def __init__(self, model, head_fusion="mean", filter_ratio=0.9):
        self.model = model
        self.head_fusion = head_fusion
        self.filter_ratio = filter_ratio
        self._hooks = []
        self.attentions = []

        # Attach hooks to attention blocks
        for blk in self.model.encoder.layers:
            self._hooks.append(
                blk.self_attention.attn_drop.register_forward_hook(self._hook)
            )

    def _hook(self, module, input, output):
        self.attentions.append(output.detach().cpu())

    def generate(self, image_tensor):
        _ = self.model(image_tensor)

        attn_mats = torch.stack(self.attentions).squeeze(1).numpy()
        self.attentions.clear()

        result = np.eye(attn_mats.shape[-1])

        for attn in attn_mats:
            if self.head_fusion == "mean":
                attn = attn.mean(axis=0)

            # Keep important attention values only
            flat = attn.reshape(-1)
            threshold = np.percentile(flat, (1 - self.filter_ratio) * 100)
            attn[attn < threshold] = 0

            attn = attn / attn.sum(axis=1, keepdims=True)
            result = result @ attn

        mask = result[0, 1:]
        size = int(np.sqrt(mask.shape[0]))
        mask = mask.reshape(size, size)

        mask = cv2.resize(mask, (224, 224))
        mask = (mask - mask.min()) / (mask.max() - mask.min())

        return mask
