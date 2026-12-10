"""Version 8.0: ConvNeXt-Tiny fabric classification."""
from torch import nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

def build_model(num_classes, pretrained=True):
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
    if pretrained:
        for param in model.parameters():
            param.requires_grad = False
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    return model

def run(epochs=10, batch_size=16, learning_rate=.001, pretrained=True):
    from train import train
    return train("convnext", epochs, batch_size, pretrained, learning_rate)

if __name__ == "__main__":
    from train import cli
    cli("convnext")
