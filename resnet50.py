"""Version 6.0: ResNet50 fabric classification."""
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights

def build_model(num_classes, pretrained=True):
    model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
    if pretrained:
        for param in model.parameters():
            param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def run(epochs=10, batch_size=16, learning_rate=.001, pretrained=True):
    from train import train
    return train("resnet50", epochs, batch_size, pretrained, learning_rate)

if __name__ == "__main__":
    from train import cli
    cli("resnet50")
