"""
fine_tune_encoder_only.py (含EOT)
載入預訓練的 FoundationModel，並使用 Encoder-Only 架構在新的 Unseen Route 資料上進行微調。
此版本使用結合損失函數來學習 EOT (End-of-Token)。
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import pickle
from tqdm import tqdm

# 導入更新後的模型架構
from model import FoundationModel, AGVNavigator_EncoderOnly

# =============================================================================
# 1. 結合損失函數
# =============================================================================
class TrajectoryLoss(nn.Module):
    """
    結合回歸損失 (MSE) 和分類損失 (BCE) 的損失函數
    - MSE for (X, Y, delta_t)
    - BCE for EOT_logit
    """
    def __init__(self, eot_weight=1.0):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.eot_weight = eot_weight
        print(f"✅ TrajectoryLoss 初始化，EOT 權重: {self.eot_weight}")

    def forward(self, predictions, targets):
        # predictions/targets shape: [B, L, 4]

        # 回歸部分
        pred_coords = predictions[:, :, :3]
        target_coords = targets[:, :, :3]
        regression_loss = self.mse_loss(pred_coords, target_coords)

        # 分類部分 (EOT)
        pred_eot = predictions[:, :, 3]
        target_eot = targets[:, :, 3]
        classification_loss = self.bce_loss(pred_eot, target_eot)

        # 結合損失
        total_loss = regression_loss + self.eot_weight * classification_loss
        return total_loss

# =============================================================================
# 2. 資料集與輔助函數
# =============================================================================
class TrajectoryDataset(Dataset):
    """為 Fine-tuning 準備的資料集"""
    def __init__(self, data_dict, coord_scaler):
        self.initial_states = torch.tensor(data_dict['X_initial_states'], dtype=torch.float32)
        self.segment_ids = torch.tensor(data_dict['X_segment_ids'], dtype=torch.long)
        self.trajectories = data_dict['y_trajectories']
        self.coord_scaler = coord_scaler
    def __len__(self):
        return len(self.initial_states)
    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        traj_norm = traj.copy()
        traj_norm[:, :2] = self.coord_scaler.transform(traj[:, :2])
        return {
            'initial_state': self.initial_states[idx],
            'segment_id': self.segment_ids[idx],
            'trajectory': torch.tensor(traj_norm, dtype=torch.float32)
        }

def collate_fn(batch):
    """處理可變長度軌跡的 Collate Function"""
    from torch.nn.utils.rnn import pad_sequence
    initial_states = torch.stack([item['initial_state'] for item in batch])
    segment_ids = torch.stack([item['segment_id'] for item in batch])
    trajectories = [item['trajectory'] for item in batch]
    padded_trajectories = pad_sequence(trajectories, batch_first=True, padding_value=0.0)
    return {
        'initial_state': initial_states,
        'segment_id': segment_ids,
        'trajectory': padded_trajectories
    }

# =============================================================================
# 3. 主執行流程
# =============================================================================
def main():
    print("🚀 開始 Encoder-Only 架構的 Fine-tuning 流程 (包含EOT)...")

    # --- 參數設定 ---
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FOUNDATION_MODEL_PATH = 'trained_models/foundation_model_federated.pt'
    PROCESSED_DATA_PATH = 'processed_data/unseen_route_processed.pt'
    COORD_SCALER_PATH = 'processed_data/unseen_coord_scaler.pkl'

    MODEL_DIM, N_HEAD, NUM_LAYERS = 128, 8, 4
    EPOCHS, BATCH_SIZE, LEARNING_RATE = 50, 16, 1e-4

    # --- 載入資料 ---
    print("\n🔄 載入 Fine-tuning 資料...")
    if not all([os.path.exists(p) for p in [FOUNDATION_MODEL_PATH, PROCESSED_DATA_PATH, COORD_SCALER_PATH]]):
        print("❌ 缺少必要的模型或資料檔案。")
        return

    data_dict = torch.load(PROCESSED_DATA_PATH)
    with open(COORD_SCALER_PATH, 'rb') as f:
        coord_scaler = pickle.load(f)

    dataset = TrajectoryDataset(data_dict, coord_scaler)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    # --- 建立模型並載入預訓練權重 ---
    print("\n🔧 建立模型並載入預訓練權重...")

    foundation_model = FoundationModel(input_dim=7, model_dim=MODEL_DIM, nhead=N_HEAD, num_encoder_layers=NUM_LAYERS, output_dim=7)
    foundation_model.load_state_dict(torch.load(FOUNDATION_MODEL_PATH))

    num_segments = data_dict['num_segments']
    navigator = AGVNavigator_EncoderOnly(foundation_model, num_segments, trajectory_dim=4)
    navigator.to(DEVICE)

    # --- 權重凍結 ---
    print("\n❄️ 凍結權重以進行 Few-Shot Fine-tuning...")
    for param in navigator.foundation_model.parameters():
        param.requires_grad = False
    for param in navigator.foundation_model.transformer_encoder.layers[-1].parameters():
        param.requires_grad = True

    print("   可訓練的參數:")
    for name, param in navigator.named_parameters():
        if param.requires_grad:
            print(f"   - {name}")

    # --- 訓練迴圈 ---
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, navigator.parameters()), lr=LEARNING_RATE)
    criterion = TrajectoryLoss(eot_weight=1.0)

    print("\n🚀 開始訓練...")
    for epoch in range(EPOCHS):
        navigator.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for batch in pbar:
            initial_state = batch['initial_state'].to(DEVICE)
            segment_id = batch['segment_id'].to(DEVICE)
            target_traj = batch['trajectory'].to(DEVICE)

            optimizer.zero_grad()

            # Teacher Forcing
            predictions = navigator(initial_state, segment_id, target_trajectory=target_traj, max_len=target_traj.size(1))

            min_len = min(predictions.size(1), target_traj.size(1))

            loss = criterion(predictions[:, :min_len, :], target_traj[:, :min_len, :])
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'Loss': f"{loss.item():.4f}"})

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{EPOCHS} - 平均訓練損失: {avg_loss:.6f}")

    # --- 保存微調後的模型 ---
    output_dir = 'trained_models'
    final_model_path = f'{output_dir}/navigator_finetuned_encoder_only_with_eot.pt'
    torch.save(navigator.state_dict(), final_model_path)
    print(f"\n✅ Fine-tuning 完成！💾 模型已保存至: {final_model_path}")

if __name__ == '__main__':
    main()
