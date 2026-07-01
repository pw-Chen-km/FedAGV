"""
fine_tune_encoder_decoder.py (含EOT)
載入預訓練的 FoundationModel，並使用 Encoder-Decoder 架構在新的 Unseen Route 資料上進行微調。
此版本使用結合損失函數來學習 EOT (End-of-Token)。
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import pickle
import sys
from tqdm import tqdm
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 導入更新後的模型架構
from model import FoundationModel, AGVNavigator_EncoderDecoder

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# =============================================================================
# 1. 結合損失函數 (與 Encoder-Only 版本相同)
# =============================================================================
class TrajectoryLoss(nn.Module):
    """
    多任務複合損失函數，符合技術規格要求
    L = L_mse_coord + β * L_mse_dt + α * L_bce_eos

    支援可變長度：可傳入 mask (batch_size, seq_len) 忽略 padding 步。
    """
    def __init__(self, alpha=1.0, beta=1.0):
        super().__init__()
        # 使用 reduction='none' 以便手動套用 mask
        self.mse_loss_elem = nn.MSELoss(reduction='none')
        self.bce_loss_elem = nn.BCEWithLogitsLoss(reduction='none')
        self.alpha = alpha  # EOS 損失權重
        self.beta = beta    # 時間間隔損失權重
        print(f"✅ TrajectoryLoss 初始化 - α(EOS權重): {self.alpha}, β(時間間隔權重): {self.beta}")

    def forward(self, predictions, targets, mask=None):
        """
        計算多任務複合損失

        Args:
            predictions: (batch_size, seq_len, 4) [x̂, ŷ, Δt̂, λ_EOS]
            targets: (batch_size, seq_len, 4) [x, y, Δt, is_eos]
            mask: (batch_size, seq_len) True 表有效步，False 為 padding

        Returns:
            total_loss: 總損失
        """
        # L_mse_coord: 座標 MSE 損失 (逐步)
        pred_coords = predictions[:, :, :2]
        target_coords = targets[:, :, :2]
        coord_mse_per_elem = self.mse_loss_elem(pred_coords, target_coords).mean(dim=2)  # (B, T)

        # L_mse_dt: 時間間隔 MSE 損失 (逐步)
        pred_dt = predictions[:, :, 2]
        target_dt = targets[:, :, 2]
        dt_mse_per_step = self.mse_loss_elem(pred_dt, target_dt)  # (B, T)

        # L_bce_eos: EOS 分類損失 (逐步)
        pred_eos_logits = predictions[:, :, 3]
        target_eos = targets[:, :, 3]
        eos_bce_per_step = self.bce_loss_elem(pred_eos_logits, target_eos)  # (B, T)

        if mask is not None:
            mask = mask.to(predictions.dtype)
            valid_count = mask.sum().clamp(min=1.0)
            coord_loss = (coord_mse_per_elem * mask).sum() / valid_count
            dt_loss = (dt_mse_per_step * mask).sum() / valid_count
            eos_loss = (eos_bce_per_step * mask).sum() / valid_count
        else:
            coord_loss = coord_mse_per_elem.mean()
            dt_loss = dt_mse_per_step.mean()
            eos_loss = eos_bce_per_step.mean()

        total_loss = coord_loss + self.beta * dt_loss + self.alpha * eos_loss

        return total_loss, {
            'coord_loss': float(coord_loss.detach().cpu().item()),
            'dt_loss': float(dt_loss.detach().cpu().item()),
            'eos_loss': float(eos_loss.detach().cpu().item()),
            'total_loss': float(total_loss.detach().cpu().item())
        }

# =============================================================================
# 2. 資料集與輔助函數 (與 Encoder-Only 版本相同)
# =============================================================================
class TrajectoryDataset(Dataset):
    """為 Fine-tuning 準備的資料集 (符合新的數據格式)"""
    def __init__(self, samples_list, coord_scaler):
        """
        Args:
            samples_list: 從 FineTuningPreprocessor 生成的樣本列表
            coord_scaler: 座標標準化器
        """
        self.samples = samples_list
        self.coord_scaler = coord_scaler

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 提取數據
        history_features = sample['history_features']  # (hist_len, 7)
        destination_id = sample['destination_id']
        future_points = sample['future_points'].copy()  # (future_len, 4)

        # 對座標進行標準化
        future_points[:, :2] = self.coord_scaler.transform(future_points[:, :2])

        return {
            'motion_history': torch.tensor(history_features, dtype=torch.float32),
            'destination_id': torch.tensor(destination_id, dtype=torch.long),
            'target_trajectory': torch.tensor(future_points, dtype=torch.float32)
        }

def collate_fn(batch):
    """處理可變長度軌跡的 Collate Function (符合新數據格式)"""
    from torch.nn.utils.rnn import pad_sequence

    motion_histories = torch.stack([item['motion_history'] for item in batch])
    destination_ids = torch.stack([item['destination_id'] for item in batch])
    trajectories = [item['target_trajectory'] for item in batch]
    lengths = torch.tensor([traj.size(0) for traj in trajectories], dtype=torch.long)
    padded_trajectories = pad_sequence(trajectories, batch_first=True, padding_value=0.0)

    return {
        'motion_history': motion_histories,
        'destination_id': destination_ids,
        'target_trajectory': padded_trajectories,
        'target_lengths': lengths
    }

# =============================================================================
# 3. 主執行流程
# =============================================================================
def main():
    print("🚀 開始 Encoder-Decoder 架構的 Fine-tuning 流程 (符合技術規格)...")

    # --- 參數設定 ---
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"💾 使用設備: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   記憶體: {torch.cuda.get_device_properties(0).total_memory // 1024**3} GB")
    FOUNDATION_MODEL_PATH = CHECKPOINT_DIR / 'foundation_model_mmm_federated.pt'  # 修正文件名
    PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / 'finetune_samples_out_with_eos.pt'  # 使用新格式數據
    COORD_SCALER_PATH = PROCESSED_DATA_DIR / 'finetune_coord_scaler.pkl'  # 新的標準化器

    MODEL_DIM, N_HEAD, NUM_ENCODER_LAYERS = 256, 8, 6  # 修正為與預訓練模型匹配的參數
    NUM_DECODER_LAYERS = 2 # Decoder 可以有不同的層數
    EPOCHS, BATCH_SIZE, LEARNING_RATE = 20, 2, 1e-4  # 進一步減少batch size避免OOM
    ACCUMULATION_STEPS = 2  # 梯度累積步數，有效batch size = 2 * 2 = 4

    # --- 載入資料 ---
    print("\n🔄 載入 Fine-tuning 資料...")
    if not os.path.exists(FOUNDATION_MODEL_PATH):
        print(f"❌ 預訓練模型檔案不存在: {FOUNDATION_MODEL_PATH}")
        return
    if not os.path.exists(PROCESSED_DATA_PATH):
        print(f"❌ 處理過的數據檔案不存在: {PROCESSED_DATA_PATH}")
        print("   請先運行 preprocess_unseen_route.py 生成符合規格的數據。")
        return

    # 載入樣本列表 (新格式)
    with open(PROCESSED_DATA_PATH, 'rb') as f:
        samples_list = pickle.load(f)

    # 如果沒有座標標準化器，創建一個簡單的
    if os.path.exists(COORD_SCALER_PATH):
        with open(COORD_SCALER_PATH, 'rb') as f:
            coord_scaler = pickle.load(f)
    else:
        print("⚠️ 座標標準化器不存在，創建臨時標準化器...")
        from sklearn.preprocessing import StandardScaler
        coord_scaler = StandardScaler()
        # 用所有樣本的座標來擬合標準化器
        all_coords = []
        for sample in samples_list:
            all_coords.extend(sample['future_points'][:, :2])
        coord_scaler.fit(np.array(all_coords))

    # 創建數據集和數據載入器
    dataset = TrajectoryDataset(samples_list, coord_scaler)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    # --- 建立模型並載入預訓練權重 ---
    print("\n🔧 建立模型並載入預訓練權重...")

    # 修正：FoundationModel 沒有 output_dim 參數
    foundation_model = FoundationModel(
        input_dim=7,
        model_dim=MODEL_DIM,
        nhead=N_HEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        dropout=0.1
    )
    foundation_model.load_state_dict(torch.load(FOUNDATION_MODEL_PATH, map_location=DEVICE))

    # 計算目標地點數量 (修正：使用最大ID+1確保嵌入層足夠大)
    dest_ids = [sample['destination_id'] for sample in samples_list]
    max_dest_id = max(dest_ids)
    num_destinations = max_dest_id + 1  # 確保可以嵌入最大的ID
    unique_dest_count = len(set(dest_ids))
    print(f"   檢測到 {unique_dest_count} 個不同的目標地點，ID範圍: 0~{max_dest_id}")
    print(f"   嵌入層大小設為: {num_destinations}")

    navigator = AGVNavigator_EncoderDecoder(
        foundation_model, num_destinations, NUM_DECODER_LAYERS, N_HEAD, trajectory_dim=4
    )

    # 安全地移動模型到CUDA
    try:
        navigator.to(DEVICE)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()  # 清空CUDA緩存
            print("✅ 模型已成功移動到GPU")
    except Exception as e:
        print(f"⚠️ 移動到GPU時出現問題: {e}")
        DEVICE = torch.device("cpu")
        navigator.to(DEVICE)
        print("🔄 自動切換為CPU模式")

    # --- 權重凍結 ---
    print("\n❄️ 凍結權重以進行 Few-Shot Fine-tuning...")
    # 凍結整個預訓練好的 Encoder
    for param in navigator.encoder.parameters():
        param.requires_grad = False

    print("   可訓練的參數 (Decoder 和 Adaptation Layers):")
    for name, param in navigator.named_parameters():
        if param.requires_grad:
            print(f"   - {name}")

    # --- 訓練迴圈 ---
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, navigator.parameters()), lr=LEARNING_RATE)
    criterion = TrajectoryLoss(alpha=1.0, beta=1.0)  # 使用新的多任務損失函數

    # 添加記憶體監控函數
    def print_gpu_memory():
        if DEVICE.type == "cuda":
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            reserved = torch.cuda.memory_reserved(0) / 1024**3
            print(f"GPU記憶體 - 已分配: {allocated:.2f}GB, 已保留: {reserved:.2f}GB")

    print("\n🚀 開始訓練...")
    print_gpu_memory()

    # 初始化梯度
    optimizer.zero_grad()

    for epoch in range(EPOCHS):
        navigator.train()
        total_loss = 0
        total_coord_loss = 0
        total_dt_loss = 0
        total_eos_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for batch_idx, batch in enumerate(pbar):
            # 使用新的數據格式
            motion_history = batch['motion_history'].to(DEVICE)
            destination_id = batch['destination_id'].to(DEVICE)
            target_traj = batch['target_trajectory'].to(DEVICE)
            target_lengths = batch['target_lengths'].to(DEVICE)

            # 使用新的模型簽名
            predictions = navigator(
                motion_history,
                destination_id,
                target_trajectory=target_traj,
                max_len=target_traj.size(1)
            )

            # 建立 padding mask：True 表示有效步
            max_len = target_traj.size(1)
            step_ids = torch.arange(max_len, device=DEVICE).unsqueeze(0)
            mask = step_ids < target_lengths.unsqueeze(1)

            # 使用新的損失函數（忽略 padding）
            loss, loss_details = criterion(
                predictions,
                target_traj,
                mask=mask
            )

            # 梯度累積
            loss = loss / ACCUMULATION_STEPS
            loss.backward()

            # 只在累積步數完成時更新參數
            if (batch_idx + 1) % ACCUMULATION_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()

            # 保存loss值用於顯示 (恢復真實的loss值)
            current_loss = loss.item() * ACCUMULATION_STEPS
            total_loss += current_loss
            total_coord_loss += loss_details['coord_loss']
            total_dt_loss += loss_details['dt_loss']
            total_eos_loss += loss_details['eos_loss']

            # 定期清理記憶體
            if DEVICE.type == "cuda":
                # 清理中間變量
                del motion_history, destination_id, target_traj, predictions, loss

                # 每10個batch清理一次緩存
                if (batch_idx + 1) % 10 == 0:
                    torch.cuda.empty_cache()

                # 每50個batch監控記憶體
                if (batch_idx + 1) % 50 == 0:
                    print_gpu_memory()

            pbar.set_postfix({
                'Total': f"{current_loss:.4f}",
                'Coord': f"{loss_details['coord_loss']:.3f}",
                'ΔT': f"{loss_details['dt_loss']:.3f}",
                'EOS': f"{loss_details['eos_loss']:.3f}"
            })

        avg_loss = total_loss / len(train_loader)
        avg_coord_loss = total_coord_loss / len(train_loader)
        avg_dt_loss = total_dt_loss / len(train_loader)
        avg_eos_loss = total_eos_loss / len(train_loader)

        print(f"Epoch {epoch+1}/{EPOCHS} - 總損失: {avg_loss:.6f} "
              f"(座標: {avg_coord_loss:.4f}, 時間: {avg_dt_loss:.4f}, EOS: {avg_eos_loss:.4f})")

        # 每個epoch結束後清理記憶體
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
            print_gpu_memory()

    # --- 保存微調後的模型 ---
    output_dir = CHECKPOINT_DIR
    os.makedirs(output_dir, exist_ok=True)
    final_model_path = output_dir / 'navigator_finetuned_encoder_decoder_with_eot.pt'
    torch.save(navigator.state_dict(), final_model_path)
    print(f"\n✅ Fine-tuning 完成！💾 模型已保存至: {final_model_path}")

if __name__ == '__main__':
    main()
