import torch.nn as nn
MODELS={"convnext":"ConvNeXt-Tiny","efficientnet":"EfficientNetB0","resnet50":"ResNet50","mlp":"MLP Classifier","cnn":"Custom CNN"}

def build_model(kind,n,pretrained=True):
    if kind=="mlp":
        return nn.Sequential(nn.Flatten(),nn.Linear(3*64*64,256),nn.ReLU(),nn.Dropout(.25),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,n))
    if kind=="cnn":
        from CNN import build_model as build
    elif kind=="resnet50":
        from resnet50 import build_model as build
    elif kind=="efficientnet":
        from efficientnet import build_model as build
    elif kind=="convnext":
        from convnext import build_model as build
    else:
        raise ValueError(kind)
    return build(n,pretrained)
