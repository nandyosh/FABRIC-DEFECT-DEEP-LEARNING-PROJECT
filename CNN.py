import torch.nn as nn

class CustomCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        layers=[]
        for a,b in [(3,32),(32,64),(64,128)]:
            layers.extend([nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)])
        self.features=nn.Sequential(*layers,nn.AdaptiveAvgPool2d((4,4)))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(128*4*4,256),nn.ReLU(),nn.Dropout(.5),nn.Linear(256,num_classes))
    def forward(self,x):
        return self.classifier(self.features(x))

def build_model(num_classes, pretrained=False):
    return CustomCNN(num_classes)

def run(epochs=10,batch_size=8,learning_rate=.001):
    from train import train
    return train("cnn",epochs,batch_size,False,learning_rate)

if __name__=="__main__":
    from train import cli
    cli("cnn")
