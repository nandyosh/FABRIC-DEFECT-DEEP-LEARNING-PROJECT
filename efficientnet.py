"""Version 7.0: EfficientNetB0 fabric classification."""
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

def build_model(num_classes, pretrained=True):
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    if pretrained:
        for param in model.parameters():
            param.requires_grad = False
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

def run(epochs=10, batch_size=16, learning_rate=.001, pretrained=True):
    from train import train
    return train("efficientnet", epochs, batch_size, pretrained, learning_rate)

if __name__ == "__main__":
    from train import cli
    cli("efficientnet")
