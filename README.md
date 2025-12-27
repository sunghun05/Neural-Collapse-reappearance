# Neural Collapse (NC) Reappearance with VGG16
이 리포지토리는 Deep Learning의 학습 후반부(Terminal Phase of Training)에서 발생하는 Neural Collapse(NC) 현상을 VGG16 모델과 CIFAR-10 데이터셋을 통해 구현하고 관찰한 프로젝트입니다.

## 📌 개요
Neural Collapse는 모델이 훈련 데이터의 오차를 거의 0으로 줄였을 때(Zero Training Error), 마지막 레이어의 특징 벡터와 분류기 가중치가 정삼각형 형태의 기하학적 구조(Simplex ETF)로 수렴하는 현상을 말합니다.

본 프로젝트에서는 다음 지표들을 중점적으로 관찰합니다:

NC1 (Variability Collapse): 각 클래스 내 특징 벡터들의 분산이 0으로 수렴.

NC2 (Convergence to Simplex ETF): 클래스별 평균 벡터들이 서로 동일한 각도와 거리를 가짐.

NC3 (Self-Duality): 클래스 평균 벡터와 분류기 가중치 벡터가 일치.

## 📂 프로젝트 구조
제공된 스크린샷의 구조를 바탕으로 구성되었습니다.

```
VGGNC/
├── data/               # CIFAR-10 데이터셋 저장 경로
├── models/             # 모델 관련 정의
│   ├── __init__.py
│   └── vgg.py          # VGG16 모델 아키텍처 (BN 적용)
├── nc_results/         # 에폭별 NC 통계치(.pt) 및 시각화 결과 저장
│   └── run1/
│       └── nc_res_img/ # 생성된 그래프 및 GIF 이미지
├── train.py            # 메인 학습 및 NC 지표 수집 스크립트
├── nc_res_read.py      # 저장된 통계 데이터 분석 스크립트
├── loss_log_grapher.py # 학습 로스 시각화
├── visualize_ETF.py    # Simplex ETF 기하 구조 시각화 (2D/3D)
└── visualize_ETF_gif.py # 학습 과정에 따른 NC 진행 상황 GIF 생성
```
## 🛠️ 주요 기능
NC Statistics Collection: 학습 과정 중 5 에폭마다 클래스별 평균, 공분산(Within-class, Between-class)을 계산하여 .pt 파일로 보관합니다.

Multi-Step LR Scheduling: NC 관찰을 위해 150, 250 에폭에서 학습률을 감소시키며 350 에폭까지 정밀 학습을 진행합니다.

ETF Visualization: 클래스 평균 벡터들이 어떻게 Simplex ETF 구조로 수렴하는지 시각화합니다.

Automated Logging: train_log.txt를 통해 학습 진행 상황과 로스 변화를 실시간으로 기록합니다.

# 🚀 시작하기
환경 설정

```
Bash
pip install torch torchvision tqdm matplotlib numpy
```
학습 실행

tmux 환경에서 실행하는 것을 권장하며, tqdm을 통해 진행 상황을 확인할 수 있습니다.

```
Bash
python train.py
```
결과 시각화

학습이 완료된 후, 저장된 데이터를 바탕으로 그래프를 생성합니다.
```
Bash
로스 변화 그래프 생성
python loss_log_grapher.py
```

```
Neural Collapse 기하 구조 시각화
python visualize_ETF.py
```
📊 관찰 결과 (Example)
학습 후반부로 갈수록 클래스 내 분산(Within-class Variance)이 급격히 감소하며 NC1 현상이 나타남을 확인하였습니다.

학습률(Learning Rate)이 감소하는 시점 이후로 각 클래스 평균 간의 코사인 유사도가 일정해지며 NC2(Simplex ETF) 구조가 명확해집니다.
