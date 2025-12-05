import sys
import os
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flask import Flask, request, jsonify, send_file
import torch
from torchvision import transforms
from PIL import Image
import numpy as np

from models.vit_model import ViTClassifier
from utils.gradcam import GradCAM, overlay_heatmap
from utils.shap_utils import explain_with_shap, save_shap_image
from utils.vit_attention import VitAttentionRollout

# -------------------------
# CONFIG
# -------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = Path("checkpoints/vit_best.pth")

UPLOADS = Path("uploads"); UPLOADS.mkdir(exist_ok=True)
RESULTS = Path("results"); RESULTS.mkdir(exist_ok=True)
Path("results/gradcam").mkdir(exist_ok=True)
Path("results/shap").mkdir(exist_ok=True)
Path("results/attention").mkdir(exist_ok=True)

# -------------------------
# IMAGE TRANSFORM
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# -------------------------
# LOAD MODEL
# -------------------------
print("🔍 Loading ViT Model...")

model = ViTClassifier(num_classes=13, pretrained=True).to(DEVICE)

if not CHECKPOINT.exists():
    raise FileNotFoundError("❌ Cannot load model. Train first: 'train_classifier.py'")

model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.eval()

print("✅ Model Ready on:", DEVICE)

app = Flask(__name__)

# Map class indices to human-readable disease names (must match training order)
CLASS_NAMES = [
    "Potato_Early_blight",
    "Potato_healthy",
    "Potato_Late_blight",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato_Target_Spot",
    "Tomato_Tomato_mosaic_virus",
    "Tomato_Tomato_Yellow_Leaf_Curl_Virus",
]


# -------------------------
# PREDICT ROUTE
# -------------------------
@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No file uploaded"}), 400

    img_path = UPLOADS / file.filename
    file.save(img_path)

    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        pred_idx = probs.argmax().item()
        confidence = float(probs[0][pred_idx])

    response = {
        "prediction_class_index": pred_idx,
        "confidence": confidence,
        "disease_name": CLASS_NAMES[pred_idx]
    }

    # -------------------------
    # GRADCAM
    # -------------------------
    if request.form.get("gradcam") == "true":
        print("📌 Generating GradCAM...")

        # Prefer hooking the patch projection conv for conventional Grad-CAM
        if hasattr(model.model, "conv_proj"):
            target_layer = model.model.conv_proj
        else:
            # Fallback to the last layer norm (token-based) if conv_proj unavailable
            target_layer = model.model.encoder.layers[-1].ln_1

        cam = GradCAM(model.model, target_layer)
        # Use SmoothGrad-style averaging for smoother maps
        heatmap = cam.generate(tensor, smooth_n=8, smooth_sigma=0.02)

        gradcam_output_path = f"results/gradcam/{file.filename}_gradcam.jpg"
        overlay_heatmap(img, heatmap, gradcam_output_path)

        # return a URL path for clients
        response["gradcam_path"] = f"/results/gradcam/{file.filename}_gradcam.jpg"


    # -------------------------
    # SHAP
    # -------------------------
    if request.form.get("shap") == "true":
        print("🧠 Computing SHAP... (this may take time)")

        # Use more accurate Integrated Gradients settings (may be slower)
        shap_vals, downsample = explain_with_shap(model, tensor, device=DEVICE, steps=100, n_baselines=3, noise_samples=2, noise_sigma=0.01)
        shap_output_path = f"results/shap/{file.filename}_shap.png"
        save_shap_image(shap_vals, tensor, pred_idx, shap_output_path, downsample=downsample)

        # Return a URL path clients can use to fetch the image
        response["shap_path"] = f"/results/shap/{file.filename}_shap.png"


    # -------------------------
    # ViT Attention Rollout
    # -------------------------
    if request.form.get("attention") == "true":
        print("🔎 Generating Attention Rollout...")

        rollout = VitAttentionRollout(model.model)
        mask = rollout.generate(tensor)

        mask = (mask * 255).astype("uint8")
        att_path = f"results/attention/{file.filename}_attention.jpg"

        Image.fromarray(mask).save(att_path)
        response["attention_rollout"] = f"/results/attention/{file.filename}_attention.jpg"

    return jsonify(response)



@app.route("/file", methods=["GET"])
def get_file():
    path = request.args.get("path")
    if not path or not Path(path).exists():
        return jsonify({"error": "File not found"}), 404

    return send_file(path)


@app.route("/results/<sub>/<path:fname>", methods=["GET"])
def get_result(sub, fname):
    # Serve files from results/<sub>/fname
    path = Path("results") / sub / fname
    if not path.exists():
        return jsonify({"error": "File not found"}), 404

    return send_file(str(path))



if __name__ == "__main__":
    app.run(port=5000, host="0.0.0.0")
