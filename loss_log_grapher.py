import matplotlib.pyplot as plt
import re

def plot_loss(log_file_path):
    epochs = []
    losses = []
    
    # 에폭별 마지막으로 기록된 로스만 보관하기 위한 딕셔너리
    # (재시작으로 인해 중복된 에폭이 있을 경우를 대비)
    loss_dict = {}

    # 1. 파일 읽기 및 데이터 추출
    try:
        with open(log_file_path, 'r') as f:
            for line in f:
                # "Epoch: 001 | Avg Loss: 3.21534274" 형태의 라인 매칭
                match = re.search(r"Epoch:\s*(\d+)\s*\|\s*Avg Loss:\s*([\d.]+)", line)
                if match:
                    epoch = int(match.group(1))
                    loss = float(match.group(2))
                    loss_dict[epoch] = loss # 중복 에폭 발생 시 최신 값으로 덮어씀
    except FileNotFoundError:
        print(f"에러: {log_file_path} 파일을 찾을 수 없습니다.")
        return

    # 2. 데이터를 에폭 순서대로 정렬
    sorted_epochs = sorted(loss_dict.keys())
    sorted_losses = [loss_dict[e] for e in sorted_epochs]

    # 3. 그래프 그리기
    plt.figure(figsize=(10, 6))
    plt.plot(sorted_epochs, sorted_losses, marker='o', linestyle='-', color='b', markersize=4)
    
    # Neural Collapse 연구를 위해 로그 스케일 적용 (필요 시 주석 해제)
    # plt.yscale('log')
    
    plt.title('VGG16 Training Loss (CIFAR-10)', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Average Loss', fontsize=12)
    plt.grid(True, which="both", ls="-", alpha=0.5)
    
    # 4. 이미지 저장 및 출력
    save_path = 'loss_graph.png'
    plt.savefig(save_path)
    print(f"그래프가 저장되었습니다: {save_path}")
    plt.show()

# 실행
plot_loss('train_log_after5.txt')