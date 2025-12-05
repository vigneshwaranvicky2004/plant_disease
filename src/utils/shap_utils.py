import shap
import torch
import numpy as np
import matplotlib
# Use a non-interactive backend to avoid opening a GUI (Tk) from Flask threads
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.nn.functional as F
import time

def explain_with_shap(model, image_tensor, device="cpu", background_samples=8, downsample=56, steps=50, n_baselines=2, noise_samples=2, noise_sigma=0.01):
    """
    Generate SHAP values for ViT model.
    Uses Kernel SHAP since Vision Transformer has no direct DeepExplainer support.
    """

    # Prefer a gradient-based explainer: Integrated Gradients implemented here
    # since Kernel SHAP is slow and unstable for high-dim image inputs.
    def integrated_gradients(inp, target_class, baselines=None, steps=steps, noise_samples=noise_samples, noise_sigma=noise_sigma):
        # inp: (1, C, H, W)
        inp = inp.to(device)

        if baselines is None:
            baselines = [torch.zeros_like(inp).to(device) for _ in range(max(1, n_baselines))]

        total_attr = torch.zeros_like(inp).to(device)

        for baseline in baselines:
            grads_sum = torch.zeros_like(inp).to(device)

            for i in range(1, steps + 1):
                alpha = float(i) / steps
                scaled = baseline + alpha * (inp - baseline)
                # Optionally add small noise for smoothing
                for _ in range(max(1, noise_samples)):
                    if noise_sigma > 0:
                        noisy = scaled + torch.randn_like(scaled) * noise_sigma
                    else:
                        noisy = scaled

                    noisy.requires_grad_(True)
                    out = model(noisy)
                    score = out[0, target_class]
                    # Get gradient of score w.r.t. noisy input
                    grad = torch.autograd.grad(score, noisy, retain_graph=False)[0]
                    grads_sum += grad

            avg_grads = grads_sum / (steps * max(1, noise_samples))
            integrated = (inp - baseline) * avg_grads
            total_attr += integrated

        # Average across baselines
        total_attr = total_attr / max(1, len(baselines))
        return total_attr.squeeze(0).detach().cpu().numpy()

    # Compute Integrated Gradients on the full-resolution input for better fidelity
    try:
        # Determine predicted class
        model.eval()
        with torch.no_grad():
            out = model(image_tensor.to(device))
            pred = int(torch.softmax(out, dim=1).argmax().item())

        # Compute attributions with multiple baselines and noise smoothing
        baselines = None
        attributions = integrated_gradients(image_tensor, pred, baselines=baselines, steps=steps, noise_samples=noise_samples, noise_sigma=noise_sigma)
        # attributions shape: (3, H, W)
        return attributions, 224
    except Exception as e:
        # Fallback to Kernel SHAP on a downsampled grid (slower)
        small = F.interpolate(image_tensor, size=(downsample, downsample), mode="bilinear", align_corners=False)

        sample = small.view(small.size(0), -1).cpu().numpy()

        # Create random baseline reference pixels
        background = np.random.randn(background_samples, sample.shape[1])

        def predict_fn(input_numpy):
            # input_numpy: (n, features) where features == 3*downsample*downsample
            inp = torch.tensor(input_numpy, dtype=torch.float32).to(device)
            inp = inp.view(-1, 3, downsample, downsample)
            # Upsample back to model input size
            inp = F.interpolate(inp, size=(224, 224), mode="bilinear", align_corners=False)

            with torch.no_grad():
                probs = torch.softmax(model(inp), dim=1).cpu().numpy()
            return probs

        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer.shap_values(sample, nsamples=50)

        return shap_values, downsample


def save_shap_image(shap_values, image_tensor, class_index, out_path, downsample=56):
    """
    Converts SHAP output → visual heatmap and saves it.
    """

    # Get image back from tensor
    img = image_tensor.squeeze().permute(1, 2, 0).cpu().numpy()

    # Un-normalize (reverse preprocessing)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img * std) + mean
    img = np.clip(img, 0, 1)

    # Handle Integrated Gradients output (C, H, W) or Kernel SHAP outputs
    import cv2

    # If Integrated Gradients: numpy array with shape (C, H, W)
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3 and shap_values.shape[0] in (1, 3):
        # transpose to (H, W, C)
        if shap_values.shape[0] == 1:
            values_img = shap_values.squeeze(0)
            # values_img now (H, W)
        else:
            values_img = shap_values.transpose(1, 2, 0)  # (H, W, C)
            values_img = np.mean(values_img, axis=2)
        # If the attribution map is model output size (224), keep it; otherwise resize
        if values_img.shape != (224, 224):
            values_img = cv2.resize(values_img, (224, 224), interpolation=cv2.INTER_LINEAR)

    else:
        # Handle multi-class SHAP format (list or array of flattened features)
        if isinstance(shap_values, list):
            values = shap_values[class_index]
        else:
            values = shap_values

        flat = np.array(values).flatten()
        expected = 3 * downsample * downsample
        if flat.shape[0] < expected:
            pad = expected - flat.shape[0]
            flat = np.concatenate([flat, np.zeros(pad)])
        else:
            flat = flat[:expected]

        values_img = flat.reshape(downsample, downsample, 3)
        values_img = np.mean(values_img, axis=2)  # average across RGB
        values_img = cv2.resize(values_img, (224, 224), interpolation=cv2.INTER_LINEAR)

    # -- Plot SHAP overlay --
    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.imshow(values_img, cmap="coolwarm", alpha=0.55)
    plt.axis("off")
    plt.colorbar()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

    return out_path
