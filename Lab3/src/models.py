"""The scratch baseline, both ResNet18 transfer configurations, and the 32×32 supplement."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class ScratchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        stages = []
        in_channels = 3
        for out_channels in (64, 128, 256):
            stages.extend([
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
            in_channels = out_channels
        self.features = nn.Sequential(*stages)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 10)
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


NATIVE_32 = ("resnet32_pretrained", "resnet32_scratch", "resnet32_pretrained_lr0.01")


def build_model(name, *, pretrained):
    if name == "scratch":
        return ScratchCNN()
    weights = None
    if pretrained and name != "resnet32_scratch":
        weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    if name in NATIVE_32:
        # 32×32 输入经 stride-2 的 conv1 和 maxpool 后，layer1 只剩 8×8。
        model.conv1.stride = (1, 1)
        model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 10)
    if name == "resnet_head":
        model.requires_grad_(False)
        model.fc.requires_grad_(True)
    return model


def set_training_mode(model, name):
    if name == "resnet_head":
        model.eval()
        model.fc.train()
    else:
        model.train()
