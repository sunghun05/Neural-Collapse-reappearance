import torch
import torch.nn as nn

# VGG16 구성: 숫자(채널 수), 'M'(Max Pooling)
vgg16_config = [64, 64, 'M', 128, 128,
                 'M', 256, 256, 256, 
                 'M', 512, 512, 512, 
                 'M', 512, 512, 512, 'M']

class VGG(nn.Module):
    def __init__(self, features, num_classes=10): # CIFAR-10이면 10으로 변경
        super(VGG, self).__init__()
        self.features = features
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )
        # 가중치 초기화 호출
        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1) # 배치 제외 평탄화
        x = self.classifier(x)
        return x
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # ReLU에 최적화된 He 초기화
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

def make_layers(cfg):
    layers = []
    in_channels = 3 # RGB 이미지 입력
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)

# 모델 생성
vgg16 = VGG(make_layers(vgg16_config), num_classes=1000)

# 테스트
device = "cuda" if torch.cuda.is_available() else "cpu"
model = vgg16.to(device)
test_input = torch.randn(1, 3, 224, 224).to(device)
output = model(test_input)
print(f"Output shape: {output.shape}") # torch.Size([1, 1000])