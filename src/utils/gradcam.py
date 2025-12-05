import torch
import cv2
import numpy as np

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._save_activation)
        # register_full_backward_hook provides the full backward hook behavior
        # (and avoids missing grad_input when multiple autograd nodes exist).
        # Fall back to older register_backward_hook when not available.
        if hasattr(target_layer, "register_full_backward_hook"):
            target_layer.register_full_backward_hook(self._save_gradient)
        else:
            target_layer.register_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        # grad_output[0] should match the forward output shape for the layer.
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, smooth_n=1, smooth_sigma=0.0):
        """Generate Grad-CAM heatmap.

        Args:
            input_tensor: input batch tensor (1, C, H, W)
            smooth_n: number of noisy samples to average (SmoothGrad). 1 means no smoothing.
            smooth_sigma: standard deviation of Gaussian noise added to inputs when smoothing.
        """
        # get predicted class once (on original input)
        logits = self.model(input_tensor)
        pred_class = logits.argmax(dim=1).item()

        heatmaps = []

        for i in range(max(1, smooth_n)):
            if i == 0:
                inp = input_tensor
            else:
                noise = torch.randn_like(input_tensor) * smooth_sigma
                inp = input_tensor + noise

            # run forward -> backward per-sample
            out = self.model(inp)

            self.model.zero_grad()
            out[0, pred_class].backward()

            # Handle different activation/gradient shapes:
            # - Convolutional feature maps: gradients/activations are 4D (B, C, H, W)
            # - Vision Transformer tokens: gradients/activations are 3D (B, N, C)
            grads = self.gradients
            acts = self.activations

            if grads is None or acts is None:
                raise RuntimeError("Gradients or activations were not captured. Make sure hooks are registered on the correct layer and that backward() ran.")

            if grads.dim() == 4:
                # Standard Grad-CAM for CNNs
                weights = grads.mean(dim=(2, 3), keepdim=True)
                cam = (weights * acts).sum(dim=1).squeeze()
                heatmap = np.maximum(cam.cpu().numpy(), 0)

            elif grads.dim() == 3:
                # ViT-style tokens: (B, N, C). Compute channel weights by
                # averaging gradients over token (spatial) dimension.
                weights = grads.mean(dim=1)  # (B, C)
                weighted_acts = acts * weights.unsqueeze(1)  # (B, N, C)
                cam_tokens = weighted_acts.sum(dim=2).squeeze(0)  # (N,)

                # If class token exists at index 0, remove it
                if cam_tokens.shape[0] == acts.shape[1] and cam_tokens.shape[0] > 1:
                    cam_tokens = cam_tokens[1:]

                # reshape tokens to square grid (e.g., 14x14 for 224x224, patch 16)
                num_tokens = cam_tokens.shape[0]
                side = int(num_tokens ** 0.5)
                if side * side != num_tokens:
                    heatmap = np.maximum(cam_tokens.cpu().numpy(), 0)
                else:
                    cam_map = cam_tokens.reshape(side, side).cpu().numpy()
                    heatmap = np.maximum(cam_map, 0)

            else:
                raise RuntimeError(f"Unsupported gradient dimensionality: {grads.dim()}")

            # Normalize per-sample
            if heatmap.max() != 0:
                heatmap = heatmap / heatmap.max()

            heatmaps.append(heatmap)

        # Average heatmaps if smoothing used
        avg_heat = np.mean(np.stack(heatmaps, axis=0), axis=0)

        # Resize to match input image resolution (H, W)
        h, w = input_tensor.shape[-2], input_tensor.shape[-1]
        avg_heat = cv2.resize(avg_heat, (w, h))
        return avg_heat

def overlay_heatmap(image, heatmap, save_path):
    # Ensure image is same size as heatmap
    if hasattr(heatmap, 'shape'):
        h, w = heatmap.shape[0], heatmap.shape[1]
    else:
        h, w = 224, 224

    img = np.array(image.resize((w, h)))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
    cv2.imwrite(save_path, superimposed)
