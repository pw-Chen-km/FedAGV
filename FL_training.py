"""
federated_training.py
模擬聯邦學習 (Federated Learning) 流程來預訓練 FoundationModel。
此版本使用 Masked Motion Modeling (MMM) 策略進行預訓練。
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import copy
import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 假設 model.py 和更新後的預處理腳本在同一目錄下
from model import FoundationModel, MaskedMotionModelingLoss
# 根據您儲存的檔名，可能需要修改 'preprocess_meta'
from preprocess_meta_learning import MetaLearningPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# --- 輔助函數 ---

def train_client_mmm(model, train_loader, epochs, learning_rate, device):
    """
    使用 Masked Motion Modeling 策略訓練客戶端模型
    """
    model.to(device)
    model.train()

    criterion = MaskedMotionModelingLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    epoch_losses = []

    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0

        for data_batch in train_loader:
            data = data_batch[0].to(device) #
            batch_size, seq_len, input_dim = data.shape

            optimizer.zero_grad()

            # 前向傳播：模型會自動生成遮罩並返回預測和遮罩
            predictions, mask = model(data)  # 自動生成遮罩

            # 計算MMM損失：只計算被遮罩位置的重建損失
            loss = criterion(predictions, data, mask)

            loss.backward()

            # 梯度裁剪，避免梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        epoch_losses.append(avg_loss)

        print(f"    Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f}")

    return model.state_dict(), epoch_losses

def federated_averaging(model_weights_list):
    """執行聯邦平均算法。"""
    avg_weights = copy.deepcopy(model_weights_list[0])
    for key in avg_weights.keys():
        for i in range(1, len(model_weights_list)):
            avg_weights[key] += model_weights_list[i][key]
        avg_weights[key] = torch.div(avg_weights[key], len(model_weights_list))
    return avg_weights

def evaluate_model_mmm(model, eval_loader, device):
    """
    評估模型在 MMM 任務上的表現
    """
    model.eval()
    criterion = MaskedMotionModelingLoss()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for data_batch in eval_loader:
            data = data_batch[0].to(device)
            # 使用固定的遮罩比例進行評估
            predictions, mask = model(data)
            loss = criterion(predictions, data, mask)

            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches if num_batches > 0 else float('inf')
    return avg_loss

# --- 主執行流程 ---

def main():
    """主執行函數"""
    # --- 1. 超參數設定 ---
    print("🔧 設定 Masked Motion Modeling 預訓練超參數...")
    NUM_ROUNDS = 100  # 增加輪數，因為MMM需要更多訓練
    LOCAL_EPOCHS = 5
    BATCH_SIZE = 16  # 稍微減少batch size以適應更複雜的模型
    LEARNING_RATE = 1e-4  # 降低學習率，更穩定的訓練
    SEQUENCE_LENGTH = 20

    # Early stopping 參數
    PATIENCE = 10  # 10個回合沒有改善就停止
    MIN_DELTA = 1e-6  # 改善閾值

    # MMM模型參數
    INPUT_DIM = 7  # [Δt, speed_L, speed_R, speed, heading, power, current]
    MODEL_DIM = 256  # 增加模型容量
    N_HEAD = 8
    NUM_LAYERS = 6  # 增加層數以學習更複雜的模式
    MASK_RATIO = 0.15  # 遮罩15%的tokens

    # 強制使用 CUDA，如果不可用則報錯
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用！請確保已安裝 CUDA 和對應的 PyTorch 版本。")

    DEVICE = torch.device("cuda")
    print(f"✅ 將使用 CUDA 設備: {DEVICE}")
    print(f"🔧 CUDA 設備名稱: {torch.cuda.get_device_name()}")
    print(f"🔧 CUDA 記憶體: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"MMM 設定: 輸入維度={INPUT_DIM}, 模型維度={MODEL_DIM}, 遮罩比例={MASK_RATIO}")
    print(f"🛑 Early Stopping: 耐心值={PATIENCE}, 改善閾值={MIN_DELTA}")

    # --- 2. 預處理所有客戶端的資料 ---
    print("\n🔄 [階段 1] 預處理所有客戶端的資料...")

    # 假設您的新資料檔案都放在當前目錄下
    client_data_paths = [
        RAW_DATA_DIR / 'client1.csv',
        RAW_DATA_DIR / 'client2.csv',
        RAW_DATA_DIR / 'client3.csv'
    ]

    processed_files_dir = PROCESSED_DATA_DIR

    for i, path in enumerate(client_data_paths):
        client_id = i + 1
        if not os.path.exists(path):
            print(f"⚠️ 警告: 資料檔案不存在 {path}，將跳過此客戶端。")
            continue

        print(f"  📊 處理客戶端 {client_id} 資料...")
        processor = MetaLearningPreprocessor()
        processor.process_client_data(
            file_path=path,
            sequence_length=SEQUENCE_LENGTH,
            client_id=client_id
        )

    # --- 3. 從預處理好的檔案創建 DataLoaders ---
    print("\n🔄 [階段 2] 從預處理檔案創建 DataLoaders...")
    client_dataloaders = []
    client_eval_loaders = []

    for i in range(len(client_data_paths)):
        client_id = i + 1
        processed_path = os.path.join(processed_files_dir, f'client_{client_id}_data.pt')

        if not os.path.exists(processed_path):
            print(f"⚠️ 警告: 找不到預處理檔案 {processed_path}，將跳過此客戶端。")
            continue

        # 載入為 MMM 準備的資料包
        data_package = torch.load(processed_path, weights_only=False)
        # X_scaled 是我們需要的序列資料，它的形狀是 [num_samples, seq_len, num_features]
        X_tensor = torch.tensor(data_package['X_scaled'], dtype=torch.float32)

        # 對於MMM，我們只需要X。TensorDataset只需要一個輸入。
        total_samples = len(X_tensor)
        if total_samples == 0:
            print(f"⚠️ 警告: 客戶端 {client_id} 的資料為空，跳過。")
            continue

        train_size = int(0.8 * total_samples)

        train_X = X_tensor[:train_size]
        eval_X = X_tensor[train_size:]

        # 創建數據集和加載器，注意 TensorDataset 只接收一個張量
        train_dataset = TensorDataset(train_X)
        eval_dataset = TensorDataset(eval_X)

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False)

        client_dataloaders.append(train_loader)
        client_eval_loaders.append(eval_loader)

        print(f"  ✅ 客戶端 {client_id}: 訓練序列={len(train_X)}, 驗證序列={len(eval_X)}")

    if not client_dataloaders:
        print("❌ 沒有可用的客戶端資料，無法進行聯邦學習。請檢查資料路徑和預處理步驟。")
        return

    # --- 4. 初始化全局模型 ---
    print("\n🔧 [階段 3] 初始化 MMM 全局模型...")
    global_model = FoundationModel(
        input_dim=INPUT_DIM,
        model_dim=MODEL_DIM,
        nhead=N_HEAD,
        num_encoder_layers=NUM_LAYERS,
        mask_ratio=MASK_RATIO
    ).to(DEVICE)  # 直接將模型移到 CUDA

    print(f"✅ 模型已載入到 CUDA 設備")
    print(f"🔧 模型參數數量: {sum(p.numel() for p in global_model.parameters()):,}")
    print(f"🔧 模型記憶體使用: {sum(p.numel() * p.element_size() for p in global_model.parameters()) / 1024**2:.1f} MB")

    # --- 5. 開始聯邦學習迴圈 ---
    print("\n🚀 [階段 4] 開始 MMM 聯邦學習訓練迴圈...")

    global_train_losses = []
    global_eval_losses = []

    # Early stopping 變數
    best_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    for round_num in range(NUM_ROUNDS):
        print(f"\n=============== 回合 {round_num + 1}/{NUM_ROUNDS} ================")
        local_model_weights = []
        round_train_losses = []

        # 客戶端本地訓練
        for client_id, train_loader in enumerate(client_dataloaders):
            print(f"  🤖 客戶端 {client_id + 1} 開始 MMM 本地訓練...")
            local_model = copy.deepcopy(global_model).to(DEVICE)  # 確保在 CUDA 上

            updated_weights, epoch_losses = train_client_mmm(
                model=local_model,
                train_loader=train_loader,
                epochs=LOCAL_EPOCHS,
                learning_rate=LEARNING_RATE,
                device=DEVICE
            )

            local_model_weights.append(updated_weights)
            round_train_losses.extend(epoch_losses)
            print(f"  ✅ 客戶端 {client_id + 1} 訓練完成，最終損失: {epoch_losses[-1]:.6f}")

        # 聯邦平均
        print("  🔄 執行聯邦平均...")
        global_weights = federated_averaging(local_model_weights)
        global_model.load_state_dict(global_weights)

        # 全局評估
        if client_eval_loaders:
            eval_losses = []
            for client_id, eval_loader in enumerate(client_eval_loaders):
                eval_loss = evaluate_model_mmm(global_model, eval_loader, DEVICE)
                eval_losses.append(eval_loss)
                print(f"  📊 客戶端 {client_id + 1} 評估損失: {eval_loss:.6f}")

            avg_eval_loss = np.mean(eval_losses)
            global_eval_losses.append(avg_eval_loss)
            print(f"  🌍 全局平均評估損失: {avg_eval_loss:.6f}")

        avg_train_loss = np.mean(round_train_losses)
        global_train_losses.append(avg_train_loss)
        print(f"  📈 回合平均訓練損失: {avg_train_loss:.6f}")

        # Early stopping 檢查
        if avg_train_loss < best_loss - MIN_DELTA:
            best_loss = avg_train_loss
            patience_counter = 0
            best_model_state = copy.deepcopy(global_model.state_dict())
            print(f"  🎯 新的最佳訓練損失: {best_loss:.6f} (回合 {round_num + 1})")
        else:
            patience_counter += 1
            print(f"  ⏳ 訓練損失未改善，耐心計數: {patience_counter}/{PATIENCE}")

        # Early stopping
        if patience_counter >= PATIENCE:
            print(f"\n🛑 Early Stopping 觸發！連續 {PATIENCE} 個回合沒有改善")
            print(f"   最佳訓練損失: {best_loss:.6f} (回合 {round_num - PATIENCE + 1})")
            break

    # --- 6. 保存最終的全局模型 ---
    print("\n✅ MMM 聯邦學習完成！")
    output_dir = CHECKPOINT_DIR
    os.makedirs(output_dir, exist_ok=True)

    # 保存最佳模型（基於訓練損失）
    if best_model_state is not None:
        best_model_path = os.path.join(output_dir, 'foundation_model_mmm_federated_best.pt')
        torch.save(best_model_state, best_model_path)
        print(f"🏆 最佳模型已保存至: {best_model_path}")
        print(f"   最佳訓練損失: {best_loss:.6f}")

    # 保存最終模型
    final_model_path = os.path.join(output_dir, 'foundation_model_mmm_federated.pt')
    torch.save(global_model.state_dict(), final_model_path)
    print(f"💾 最終的 MMM FoundationModel 已保存至: {final_model_path}")

    # --- 7. 保存訓練歷史 ---
    training_history = {
        'train_losses': global_train_losses,
        'eval_losses': global_eval_losses,
        'best_loss': best_loss,
        'best_round': len(global_train_losses) - patience_counter if patience_counter >= PATIENCE else len(global_train_losses),
        'early_stopped': patience_counter >= PATIENCE,
        'hyperparameters': {
            'num_rounds': NUM_ROUNDS,
            'local_epochs': LOCAL_EPOCHS,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'model_dim': MODEL_DIM,
            'num_layers': NUM_LAYERS,
            'mask_ratio': MASK_RATIO,
            'patience': PATIENCE,
            'min_delta': MIN_DELTA
        }
    }

    history_path = os.path.join(output_dir, 'mmm_training_history.pt')
    torch.save(training_history, history_path)
    print(f"📊 訓練歷史已保存至: {history_path}")

    print(f"\n🎯 最終結果:")
    print(f"   訓練損失: {global_train_losses[-1]:.6f}")
    if global_eval_losses:
        print(f"   評估損失: {global_eval_losses[-1]:.6f}")
    print(f"   最佳訓練損失: {best_loss:.6f}")
    if patience_counter >= PATIENCE:
        print(f"   訓練在第 {len(global_train_losses)} 回合因 Early Stopping 結束")
    else:
        print(f"   訓練完成所有 {len(global_train_losses)} 回合")

if __name__ == '__main__':
    main()
