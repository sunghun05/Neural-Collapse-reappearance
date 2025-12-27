import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# 1. 시각화할 에폭 파일 선택 (예: 가장 마지막 에폭)
file_path = './nc_results/nc_stats_epoch_350.pt' # 실제 경로에 맞춰 수정
data = torch.load(file_path, map_location='cpu')

mu_c = data['class_means']   # [10, 4096]
mu_g = data['global_mean']   # [4096]

# 2. 중심화 및 정규화 (Centered & Normalized)
centered_mu = mu_c - mu_g
norms = torch.norm(centered_mu, dim=1, keepdim=True)
normalized_mu = centered_mu / (norms + 1e-10)

# 3. 코사인 유사도 행렬 계산 (C x C)
# [C, d] @ [d, C] -> [C, C]
cos_sim_matrix = torch.mm(normalized_mu, normalized_mu.t()).numpy()

# 4. 히트맵 그리기
plt.figure(figsize=(10, 8))
sns.heatmap(cos_sim_matrix, 
            annot=True,      # 숫자 표시
            fmt=".2f",       # 소수점 둘째자리까지
            cmap='coolwarm', # 파란색(음수) ~ 빨간색(양수)
            xticklabels=[f'C{i}' for i in range(10)],
            yticklabels=[f'C{i}' for i in range(10)],
            vmin=-0.2, vmax=1.0) # NC2 확인을 위해 범위를 -0.2 정도로 설정

plt.title(f"Class Means Cosine Similarity (Epoch {data['epoch']})", fontsize=15)
plt.tight_layout()

# 5. 저장
plt.savefig('./nc_results/simplex_etf_heatmap.png', dpi=300)
print("히트맵 저장 완료: ./nc_results/simplex_etf_heatmap.png")