import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import glob
import os
import re
import imageio.v2 as imageio # GIF 생성 라이브러리
from tqdm import tqdm

# 1. 파일 숫자 순서 정렬 함수
def extract_number(f):
    s = re.findall(r"\d+", f)
    return int(s[-1]) if s else -1

save_dir = './nc_results'
pt_files = sorted(glob.glob(os.path.join(save_dir, 'nc_stats_epoch_*.pt')), key=extract_number)
temp_images = [] # 생성된 이미지 경로를 담을 리스트

print("Creating heatmap frames...")
for f_path in tqdm(pt_files):
    # 데이터 로드
    data = torch.load(f_path, map_location='cpu')
    epoch = data['epoch']
    
    # 코사인 유사도 계산 로직
    mu_c = data['class_means']
    mu_g = data['global_mean']
    centered_mu = mu_c - mu_g
    normed_mu = centered_mu / (torch.norm(centered_mu, dim=1, keepdim=True) + 1e-10)
    cos_sim = torch.mm(normed_mu, normed_mu.t()).numpy()

    # 히트맵 그리기
    plt.figure(figsize=(8, 6))
    sns.heatmap(cos_sim, annot=True, fmt=".2f", cmap='coolwarm', vmin=-0.2, vmax=1.0, cbar=True)
    plt.title(f"Neural Collapse: Simplex ETF Formation (Epoch {epoch})")
    
    # 임시 이미지 파일로 저장
    temp_filename = f"temp_epoch_{epoch}.png"
    plt.savefig(temp_filename, dpi=100)
    plt.close()
    
    temp_images.append(temp_filename)

# 2. 이미지들을 모아 GIF로 변환
gif_path = os.path.join(save_dir, 'simplex_formation_evolution.gif')
print(f"Compiling GIF to {gif_path}...")

with imageio.get_writer(gif_path, mode='I', duration=0.2) as writer: # duration: 프레임당 시간(초)
    for filename in temp_images:
        image = imageio.imread(filename)
        writer.append_data(image)

# 3. 임시 파일 삭제 (정리)
for filename in temp_images:
    if os.path.exists(filename):
        os.remove(filename)

print("GIF creation complete!")