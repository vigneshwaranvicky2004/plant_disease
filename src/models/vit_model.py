from torchvision.models import vit_b_16, ViT_B_16_Weights
import torch.nn as nn

class ViTClassifier(nn.Module):
    def __init__(self, num_classes=13, pretrained=True):
        super().__init__()

        if pretrained:
            weights = ViT_B_16_Weights.IMAGENET1K_V1
            self.model = vit_b_16(weights=weights)
        else:
            self.model = vit_b_16(weights=None)

        # Replace classifier to output dataset classes
        self.model.heads.head = nn.Linear(self.model.heads.head.in_features, num_classes)

    def forward(self, x):
        return self.model(x)
