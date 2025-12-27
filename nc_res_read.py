import torch
import glob
import matplotlib.pyplot as plt
import os
import re

# 1. 파일 이름에서 숫자를 추출하여 숫자 순서대로 정렬하는 함수
def extract_number(f):
    s = re.findall(r"\d+", f)
    return int(s[-1]) if s else -1

save_dir = './nc_results'
files = glob.glob(os.path.join(save_dir, 'nc_stats_epoch_*.pt'))
# ★중요: 문자열 정렬이 아닌 숫자 크기순 정렬
files.sort(key=extract_number)

epochs, nc1_vals, nc2_norms, nc2_cosines = [], [], [], []

for f in files:
    try:
        data = torch.load(f, map_location='cpu')
        epochs.append(data['epoch'])
        
        # NC1 계산 (수치 안정성을 위해 로그 스케일용 처리)
        sw_tr = torch.trace(data['within_cov']).item()
        sb_tr = torch.trace(data['between_cov']).item()
        nc1_vals.append(sw_tr / (sb_tr + 1e-10)) # 0 나누기 방지
        
        # NC2 (Norm & Angle)
        mu_c = data['class_means'] # [10, 4096]
        mu_g = data['global_mean'] # [4096]
        centered_mu = mu_c - mu_g
        
        norms = torch.norm(centered_mu, dim=1)
        nc2_norms.append((torch.std(norms) / torch.mean(norms)).item())
        
        normed_mu = centered_mu / (norms.view(-1, 1) + 1e-10)
        cos_sim = torch.mm(normed_mu, normed_mu.t())
        mask = ~torch.eye(10, dtype=bool)
        nc2_cosines.append(torch.std(cos_sim[mask]).item())
    except Exception as e:
        print(f"Error loading {f}: {e}")

# 2. 그래프 그리기
plt.style.use('seaborn-v0_8-whitegrid') # 그래프 배경을 깔끔하게
fig, axes = plt.subplots(1, 3, figsize=(21, 6))

# Subplot 1: NC1 (반드시 꺾은선으로 보이게 linestyle='-' 추가)
axes[0].plot(epochs, nc1_vals, linestyle='-', marker='o', markersize=4, color='royalblue', label='NC1')
axes[0].set_yscale('log') # 값이 급격히 변하므로 로그 스케일 필수
axes[0].set_title('NC1: Variability Collapse', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epochs')
axes[0].set_ylabel('Log Scale Value')

# Subplot 2: NC2 (Norm)
axes[1].plot(epochs, nc2_norms, linestyle='-', marker='s', markersize=4, color='forestgreen', label='Norm')
axes[1].set_title('NC2: Norm Balance', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epochs')

# Subplot 3: NC2 (Cosine)
axes[2].plot(epochs, nc2_cosines, linestyle='-', marker='^', markersize=4, color='crimson', label='Angle')
axes[2].set_title('NC2: Angle Stability', fontsize=14, fontweight='bold')
axes[2].set_xlabel('Epochs')

for ax in axes:
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'nc_final_analysis.png'), dpi=300)
print("그래프 저장 완료: ./nc_results/nc_final_analysis.png")