import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from tqdm import tqdm

import os
import torch

# 저장할 폴더 생성
save_dir = './nc_results'
os.makedirs(save_dir, exist_ok=True)

from models.vgg import *


def calculate_nc_statistics(model, loader, device, num_classes=10, feature_dim=4096):
    model.eval()
    
    # 1. 클래스별 특징 벡터 수집
    # (메모리가 충분하다면 stack을, 부족하다면 누적 계산 방식을 권장합니다)
    all_features = [[] for _ in range(num_classes)]
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            _ = model(inputs) # forward 수행 (hook을 통해 feature 추출)
            
            feat = activations['fc2'] # [Batch, 4096]
            for i in range(len(labels)):
                all_features[labels[i].item()].append(feat[i])

    # 2. Class Means (mu_c) 계산
    class_means = []
    for c in range(num_classes):
        c_feats = torch.stack(all_features[c]) # [N_c, d]
        class_means.append(torch.mean(c_feats, dim=0))
    
    class_means = torch.stack(class_means) # [C, d]
    
    # 3. Global Mean (mu_G) 계산
    global_mean = torch.mean(class_means, dim=0) # [d]

    # 4. Covariance Matrices 초기화 (d x d)
    # CPU 메모리로 옮겨서 계산하는 것이 GPU 메모리 관리에 유리할 수 있습니다.
    within_cov = torch.zeros(feature_dim, feature_dim).to(device)
    between_cov = torch.zeros(feature_dim, feature_dim).to(device)
    
    # 5. Within-class Covariance (Sigma_W) 계산
    # Sigma_W = (1/N) * sum_c sum_i (x_i,c - mu_c)(x_i,c - mu_c)^T
    total_samples = 0
    for c in range(num_classes):
        c_feats = torch.stack(all_features[c])
        centered_feat = c_feats - class_means[c] # 각 샘플에서 클래스 평균 차감
        within_cov += torch.matmul(centered_feat.T, centered_feat)
        total_samples += len(all_features[c])
    
    within_cov /= total_samples

    # 6. Between-class Covariance (Sigma_B) 계산
    # Sigma_B = (1/C) * sum_c (mu_c - mu_G)(mu_c - mu_G)^T
    centered_means = class_means - global_mean # 클래스 평균에서 전체 평균 차감
    between_cov = torch.matmul(centered_means.T, centered_means) / num_classes

    # 7. Total Covariance (Sigma_T)
    total_cov = within_cov + between_cov

    return {
        'class_means': class_means,
        'global_mean': global_mean,
        'within_cov': within_cov,
        'between_cov': between_cov,
        'total_cov': total_cov
    }

# 1. 데이터셋 준비 및 전처리
transform = transforms.Compose([
    transforms.Resize((224, 224)), # VGG 기본 입력 크기
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False)

# 2. 모델, 손실함수, 최적화 도구 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = vgg16.to(device) # 아까 만든 vgg16 인스턴스

criterion = nn.CrossEntropyLoss() # 분류 문제용 손실함수
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4) # 최적화 알고리즘

scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[150, 250], gamma=0.1)

# Activation Extraction
activations = {}

def get_activation(name):
    def hook(model, input, output):
        # output은 해당 레이어를 통과한 직후의 텐서입니다.
        activations[name] = output.detach()
    return hook

# 2. VGG16에서 추출하고 싶은 레이어 지정
target_layer = vgg16.classifier[4]
target_layer.register_forward_hook(get_activation('fc2'))

# 통계치를 저장할 리스트
mean_history = []
var_history = []


# 3. 학습 루프 (Training Loop)
epochs = 350
log_file = "train_log.txt"

# 1. 파일 초기화 (새로 시작할 때 헤더 작성)
if not os.path.exists(log_file):
    with open(log_file, 'w') as f:
        f.write("Training Start\n")
        f.write("="*50 + "\n")

pbar_epochs = tqdm(range(epochs), desc="Total Epochs", unit="epoch")

for epoch in pbar_epochs:
    running_loss = 0.0
    model.train()

    pbar_batches = tqdm(trainloader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
    
    for i, (inputs, labels) in enumerate(pbar_batches):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        current_loss = loss.item()
        running_loss += current_loss

        # 10 배치마다 진행 바에 실시간 로스 표시
        if i % 10 == 0:
            pbar_batches.set_postfix(loss=f"{current_loss:.4f}")

    # --- 에폭 종료 후 처리 ---
    avg_loss = running_loss / len(trainloader) # 에폭 전체 평균 로스

    current_lr = optimizer.param_groups[0]['lr']

    scheduler.step()
    
    # 2. 터미널(tmux)에 결과 한 줄 출력 (진행 바 깨짐 방지)
    pbar_epochs.write(f"Epoch [{epoch+1}/{epochs}] Avg Loss: {avg_loss:.6f}")

    # 3. 텍스트 파일에 이어서 저장 (모든 에폭 기록)
    with open(log_file, 'a') as f:
        f.write(f"Epoch: {epoch+1:03d} | Avg Loss: {avg_loss:.8f}\n")

    # 4. 5 에폭마다 NC 통계치 계산 및 저장
    if (epoch + 1) % 5 == 0:
        pbar_epochs.write(f"==> Calculating NC statistics for epoch {epoch+1}...")
        stats = calculate_nc_statistics(model, trainloader, device)
        
        file_name = f"nc_stats_epoch_{epoch+1}.pt"
        save_path = os.path.join(save_dir, file_name)
        
        torch.save({
            'epoch': epoch + 1,
            'class_means': stats['class_means'].cpu(),
            'global_mean': stats['global_mean'].cpu(),
            'within_cov': stats['within_cov'].cpu(),
            'between_cov': stats['between_cov'].cpu(),
        }, save_path)
        
        # NC 저장 완료 여부도 로그에 남기고 싶다면 추가
        with open(log_file, 'a') as f:
            f.write(f"--- NC stats saved at Epoch {epoch+1} ---\n")

print('학습 완료!')