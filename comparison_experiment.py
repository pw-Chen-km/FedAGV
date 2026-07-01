"""
comparison_experiment.py
比較實驗：預訓練模型 vs 從頭訓練模型在不同數據比例下的 Fine-tuning 表現

實驗設計：
1. 兩種模型：FL預訓練模型 vs 從頭訓練模型
2. 不同訓練數據比例：10%, 25%, 50%, 75%, 100%
3. 評估指標：座標MSE, 時間MSE, EOS準確率, ADE, FDE
4. 可視化：訓練損失收斂圖, 驗證表現比較圖
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
import copy
import sys
from tqdm import tqdm
from sklearn.metrics import accuracy_score
import seaborn as sns
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 導入模型和損失函數
from model import FoundationModel, AGVNavigator_EncoderDecoder
from ED_tune import TrajectoryLoss, TrajectoryDataset, collate_fn
from cuda_memory_optimizer import CUDAMemoryOptimizer, memory_monitor, cuda_memory_efficient

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

class TrajectoryLossNoDeltaT(nn.Module):
    """
    軌跡損失函數（不包含delta_t預測）
    只計算座標損失和EOS損失
    """
    def __init__(self, alpha=1.0):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.alpha = alpha  # EOS 損失權重
        print(f"✅ TrajectoryLossNoDeltaT 初始化 - α(EOS權重): {self.alpha}, 不再預測delta_t")

    def forward(self, predictions, targets):
        """
        計算軌跡損失（不包含delta_t）

        Args:
            predictions: (batch_size, seq_len, 3) [x̂, ŷ, λ_EOS]
            targets: (batch_size, seq_len, 4) [x, y, Δt, is_eos] 或 (batch_size, seq_len, 3) [x, y, is_eos]

        Returns:
            total_loss: 總損失
            loss_details: 損失詳情字典
        """
        # L_mse_coord: 座標 MSE 損失 (x̂, ŷ) vs (x, y)
        pred_coords = predictions[:, :, :2]  # (x̂, ŷ)
        target_coords = targets[:, :, :2]    # (x, y)
        coord_loss = self.mse_loss(pred_coords, target_coords)

        # L_bce_eos: EOS 分類損失 sigmoid(λ_EOS) vs is_eos
        pred_eos_logits = predictions[:, :, 2]  # λ_EOS (logits) - 現在是第3維

        # 處理targets的EOS維度（可能是第3維或第4維）
        if targets.size(-1) == 4:
            target_eos = targets[:, :, 3]  # 如果還是4維數據，EOS在第4維
        else:
            target_eos = targets[:, :, 2]  # 如果是3維數據，EOS在第3維

        eos_loss = self.bce_loss(pred_eos_logits, target_eos)

        # 總損失 = L_mse_coord + α * L_bce_eos (移除了delta_t損失)
        total_loss = coord_loss + self.alpha * eos_loss

        return total_loss, {
            'coord_loss': coord_loss.item(),
            'eos_loss': eos_loss.item(),
            'total_loss': total_loss.item()
        }

class ExperimentMetrics:
    """實驗評估指標計算"""

    @staticmethod
    def calculate_ade(pred_coords, true_coords):
        """Average Displacement Error - 平均位移誤差"""
        distances = torch.sqrt(torch.sum((pred_coords - true_coords) ** 2, dim=-1))
        return torch.mean(distances).item()

    @staticmethod
    def calculate_fde(pred_coords, true_coords):
        """Final Displacement Error - 最終位移誤差"""
        final_distances = torch.sqrt(torch.sum((pred_coords[:, -1] - true_coords[:, -1]) ** 2, dim=-1))
        return torch.mean(final_distances).item()

    @staticmethod
    def calculate_eos_accuracy(pred_eos_logits, true_eos):
        """EOS預測準確率"""
        pred_eos = torch.sigmoid(pred_eos_logits) > 0.5
        return accuracy_score(true_eos.cpu().numpy().flatten(), pred_eos.cpu().numpy().flatten())

class ComparisonExperiment:
    """比較實驗主類"""

    def __init__(self, config):
        self.config = config
        self.results = {
            'pretrained': {},
            'from_scratch': {}
        }

        # 初始化 CUDA 記憶體優化器
        self.memory_optimizer = CUDAMemoryOptimizer(verbose=True)
        self.device = self.memory_optimizer.device

        print(f"🚀 Experiment device: {self.device}")
        if self.device.type == "cuda":
            self.memory_optimizer.print_memory_stats("Initial")

    def load_data(self):
        """載入並準備實驗數據"""
        print("\n📊 Loading experiment data...")

        # 載入預處理過的數據
        with open(self.config['data_path'], 'rb') as f:
            samples_list = pickle.load(f)

        # 創建座標標準化器
        from sklearn.preprocessing import StandardScaler
        coord_scaler = StandardScaler()
        all_coords = []
        for sample in samples_list:
            all_coords.extend(sample['future_points'][:, :2])
        coord_scaler.fit(np.array(all_coords))

        # 創建完整數據集
        full_dataset = TrajectoryDataset(samples_list, coord_scaler)

        # 劃分訓練/驗證集 (80/20)
        total_size = len(full_dataset)
        train_size = int(0.8 * total_size)
        val_size = total_size - train_size

        indices = list(range(total_size))
        np.random.shuffle(indices)

        train_indices = indices[:train_size]
        val_indices = indices[train_size:]

        self.train_dataset = Subset(full_dataset, train_indices)
        self.val_dataset = Subset(full_dataset, val_indices)

        print(f"   Total samples: {total_size}")
        print(f"   Training set: {len(self.train_dataset)}")
        print(f"   Validation set: {len(self.val_dataset)}")

        return coord_scaler

    def create_data_subsets(self, ratios=[0.1, 0.25, 0.5, 0.75, 1.0]):
        """創建不同比例的訓練數據子集 - 使用累積覆蓋方式"""
        subsets = {}
        full_size = len(self.train_dataset)

        # 隨機打亂所有訓練資料的索引（一次性打亂，確保一致性）
        all_indices = list(range(len(self.train_dataset)))
        np.random.shuffle(all_indices)

        print("📊 Creating cumulative data subsets (larger sets include all data from smaller sets):")

        for ratio in ratios:
            subset_size = int(full_size * ratio)
            # 取前 subset_size 個索引（累積方式）
            subset_indices = all_indices[:subset_size]
            subsets[ratio] = Subset(self.train_dataset, subset_indices)
            print(f"   Data ratio {ratio*100:3.0f}%: {len(subsets[ratio])} samples (cumulative)")

        # 驗證累積覆蓋是否正確
        print("\n🔍 Verifying cumulative overlap:")
        sorted_ratios = sorted(ratios)
        for i in range(1, len(sorted_ratios)):
            smaller_ratio = sorted_ratios[i-1]
            larger_ratio = sorted_ratios[i]

            smaller_indices = set(all_indices[:int(full_size * smaller_ratio)])
            larger_indices = set(all_indices[:int(full_size * larger_ratio)])

            overlap = len(smaller_indices.intersection(larger_indices))
            expected_overlap = len(smaller_indices)

            if overlap == expected_overlap:
                print(f"   ✅ {smaller_ratio*100:.0f}% ⊆ {larger_ratio*100:.0f}%: {overlap}/{expected_overlap} samples overlap")
            else:
                print(f"   ❌ {smaller_ratio*100:.0f}% ⊄ {larger_ratio*100:.0f}%: {overlap}/{expected_overlap} samples overlap")

        return subsets

    def create_model(self, model_type, num_destinations):
        """創建模型 (預訓練 or 從頭開始)"""
        # 創建Foundation Model
        foundation_model = FoundationModel(
            input_dim=7,
            model_dim=self.config['model_dim'],
            nhead=self.config['n_head'],
            num_encoder_layers=self.config['num_encoder_layers'],
            dropout=0.1
        )

        if model_type == 'pretrained':
            # 載入預訓練權重
            if os.path.exists(self.config['pretrained_model_path']):
                checkpoint = torch.load(self.config['pretrained_model_path'], map_location=self.device)
                foundation_model.load_state_dict(checkpoint)
                # 確保載入的模型是 Float32
                foundation_model = foundation_model.float()
                print("✅ Pretrained weights loaded and converted to Float32")
            else:
                print("⚠️ Pretrained model not found, using random initialization")
        else:
            print("🔄 Using random initialization (from scratch)")
            foundation_model = foundation_model.float()

        # 創建導航模型 (移除delta_t維度，從4維改為3維)
        navigator = AGVNavigator_EncoderDecoder(
            foundation_model,
            num_destinations,
            self.config['num_decoder_layers'],
            self.config['n_head'],
            trajectory_dim=3  # [x, y, eos] 不再預測delta_t
        )

        # 使用記憶體優化器安全移動模型
        navigator = navigator.to(self.device)
        navigator = self.memory_optimizer.optimize_model_for_memory(navigator)

        # 確保所有參數都是 Float32
        for name, param in navigator.named_parameters():
            if param.dtype != torch.float32:
                print(f"⚠️ Parameter {name} has dtype {param.dtype}, converting to float32")
                param.data = param.data.float()

        if self.device.type == "cuda":
            self.memory_optimizer.aggressive_cleanup()
            self.memory_optimizer.print_memory_stats("After model creation")

        print(f"✅ Model created with {sum(p.numel() for p in navigator.parameters()):,} parameters")
        return navigator

    def train_model(self, model, train_loader, val_loader, model_type, data_ratio):
        """訓練模型並記錄過程"""
        print(f"\n🔥 Training {model_type} model (Data ratio: {data_ratio*100:.0f}%)...")

        # 凍結預訓練模型的編碼器
        if model_type == 'pretrained':
            for param in model.encoder.parameters():
                param.requires_grad = False
            print("❄️ Pretrained encoder frozen")

        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=self.config['learning_rate']
        )

        # 學習率調度器：每5個epoch降低學習率
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=5,  # 每5個epoch
            gamma=0.7     # 學習率乘以0.7 (降低30%)
        )

        criterion = TrajectoryLossNoDeltaT(alpha=1.0)  # 不再預測delta_t

        print(f"📅 Learning Rate Schedule:")
        print(f"   Initial LR: {self.config['learning_rate']}")
        print(f"   Step size: 5 epochs")
        print(f"   Decay factor: 0.7 (30% reduction)")
        print(f"   Loss weights - α(EOS): 1.0, Coordinate: 1.0 (移除delta_t預測)")

        train_losses = []
        val_losses = []
        val_metrics = []
        learning_rates = []  # 記錄學習率變化

        for epoch in range(self.config['epochs']):
            # 訓練階段
            model.train()
            epoch_train_loss = 0
            num_batches = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config['epochs']}", leave=False)
            for batch_idx, batch in enumerate(pbar):
                # 使用記憶體優化器的上下文管理器
                with self.memory_optimizer.memory_context(f"Batch {batch_idx+1}"):
                    motion_history = batch['motion_history'].to(self.device, dtype=torch.float32)
                    destination_id = batch['destination_id'].to(self.device, dtype=torch.long)
                    target_traj = batch['target_trajectory'].to(self.device, dtype=torch.float32)

                    # 調試：檢查數據類型
                    if batch_idx == 0:
                        print(f"🔍 Data types - motion_history: {motion_history.dtype}, target_traj: {target_traj.dtype}")

                    optimizer.zero_grad()

                    # 使用記憶體高效的前向傳播
                    try:
                        predictions = self.memory_optimizer.memory_efficient_forward(
                            model,
                            motion_history,
                            destination_id,
                            target_trajectory=target_traj,
                            max_len=target_traj.size(1)
                        )
                    except RuntimeError as e:
                        if "out of memory" in str(e).lower():
                            # OOM 處理：緊急清理並重試
                            self.memory_optimizer.emergency_cleanup()
                            predictions = model(
                                motion_history,
                                destination_id,
                                target_trajectory=target_traj,
                                max_len=target_traj.size(1)
                            )
                        else:
                            raise e

                    min_len = min(predictions.size(1), target_traj.size(1))
                    loss, _ = criterion(
                        predictions[:, :min_len, :],
                        target_traj[:, :min_len, :]
                    )

                    loss.backward()
                    optimizer.step()

                    epoch_train_loss += loss.item()
                    num_batches += 1

                    # 智能記憶體清理
                    if batch_idx % 5 == 0:  # 每5個批次清理一次
                        self.memory_optimizer.smart_cleanup(threshold_gb=6.0)

                    # 更新進度條
                    pbar.set_postfix({
                        'Loss': f'{loss.item():.4f}',
                        'GPU': f'{self.memory_optimizer.get_memory_usage():.1f}GB'
                    })

            avg_train_loss = epoch_train_loss / num_batches
            train_losses.append(avg_train_loss)

            # 驗證階段
            val_loss, metrics = self.evaluate_model(model, val_loader, criterion)
            val_losses.append(val_loss)
            val_metrics.append(metrics)

            # 更新學習率
            current_lr = optimizer.param_groups[0]['lr']
            learning_rates.append(current_lr)  # 記錄當前epoch的學習率
            scheduler.step()
            new_lr = optimizer.param_groups[0]['lr']

            print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.6f}, Val Loss: {val_loss:.6f}, ADE: {metrics['ade']:.4f}, LR: {current_lr:.2e}")

            # 學習率變化提示
            if new_lr != current_lr:
                print(f"   📉 Learning rate decreased: {current_lr:.2e} → {new_lr:.2e}")

            # 每個 epoch 結束時清理記憶體
            if self.device.type == "cuda":
                self.memory_optimizer.aggressive_cleanup()
                if epoch % 5 == 0:  # 每5個epoch打印記憶體統計
                    self.memory_optimizer.print_memory_stats(f"After Epoch {epoch+1}")

        # 訓練完成後的記憶體統計
        if self.device.type == "cuda":
            self.memory_optimizer.print_memory_stats("Training completed")
            print(f"🏔️ Peak GPU memory usage: {self.memory_optimizer.peak_memory:.2f} GB")

        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_metrics': val_metrics,
            'learning_rates': learning_rates,
            'final_model': model.state_dict()
        }

    def evaluate_model(self, model, val_loader, criterion):
        """評估模型表現 - 修復可變長度序列問題"""
        model.eval()
        total_loss = 0
        num_batches = 0

        # 累積指標而不是累積張量 (避免長度不匹配問題)
        total_ade = 0.0
        total_fde = 0.0
        total_eos_correct = 0
        total_eos_count = 0
        total_samples = 0

        with torch.no_grad():
            for batch in val_loader:
                motion_history = batch['motion_history'].to(self.device, dtype=torch.float32)
                destination_id = batch['destination_id'].to(self.device, dtype=torch.long)
                target_traj = batch['target_trajectory'].to(self.device, dtype=torch.float32)

                try:
                    predictions = self.memory_optimizer.memory_efficient_forward(
                        model,
                        motion_history,
                        destination_id,
                        target_trajectory=target_traj,
                        max_len=target_traj.size(1)
                    )
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        self.memory_optimizer.emergency_cleanup()
                        predictions = model(
                            motion_history,
                            destination_id,
                            target_trajectory=target_traj,
                            max_len=target_traj.size(1)
                        )
                    else:
                        raise e

                min_len = min(predictions.size(1), target_traj.size(1))
                pred_slice = predictions[:, :min_len, :]
                target_slice = target_traj[:, :min_len, :]

                loss, loss_details = criterion(pred_slice, target_slice)
                total_loss += loss.item()
                num_batches += 1

                # 逐批次計算指標避免長度不匹配
                pred_coords = pred_slice[:, :, :2]  # [x, y] 座標
                true_coords = target_slice[:, :, :2]  # [x, y] 座標
                pred_eos_logits = pred_slice[:, :, 2]  # EOS現在在第3維（索引2）

                # 處理targets的EOS維度（可能是第3維或第4維）
                if target_slice.size(-1) == 4:
                    true_eos = target_slice[:, :, 3]  # 如果還是4維數據，EOS在第4維
                else:
                    true_eos = target_slice[:, :, 2]  # 如果是3維數據，EOS在第3維

                # 計算當前批次的指標
                batch_ade = ExperimentMetrics.calculate_ade(pred_coords, true_coords)
                batch_fde = ExperimentMetrics.calculate_fde(pred_coords, true_coords)
                batch_size = pred_coords.size(0)

                # 累積 ADE 和 FDE
                total_ade += batch_ade * batch_size
                total_fde += batch_fde * batch_size
                total_samples += batch_size

                # 累積 EOS 準確率
                pred_eos = torch.sigmoid(pred_eos_logits) > 0.5
                batch_eos_correct = (pred_eos == (true_eos > 0.5)).sum().item()
                batch_eos_count = pred_eos.numel()

                total_eos_correct += batch_eos_correct
                total_eos_count += batch_eos_count

                # 清理中間變量
                del motion_history, destination_id, target_traj, predictions
                del pred_coords, true_coords, pred_eos_logits, true_eos, pred_eos

                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        # 計算平均指標
        avg_ade = total_ade / total_samples if total_samples > 0 else 0.0
        avg_fde = total_fde / total_samples if total_samples > 0 else 0.0
        eos_accuracy = total_eos_correct / total_eos_count if total_eos_count > 0 else 0.0

        metrics = {
            'ade': avg_ade,
            'fde': avg_fde,
            'eos_accuracy': eos_accuracy
        }

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return avg_loss, metrics

    def run_experiment(self):
        """運行完整實驗"""
        print("🚀 Starting comparison experiment...")

        # 載入數據
        coord_scaler = self.load_data()

        # 創建不同比例的數據子集
        data_subsets = self.create_data_subsets(self.config['data_ratios'])

        # 計算目標地點數量 - 檢查所有樣本獲取準確的最大ID
        print("🔍 Calculating destination ID range...")
        all_dest_ids = []
        temp_loader = DataLoader(self.train_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
        for batch in temp_loader:
            all_dest_ids.extend(batch['destination_id'].cpu().numpy().tolist())

        max_dest_id = max(all_dest_ids)
        unique_dest_count = len(set(all_dest_ids))
        num_destinations = max_dest_id + 1

        print(f"   Found {unique_dest_count} unique destinations, ID range: 0~{max_dest_id}")
        print(f"   Embedding layer size: {num_destinations}")

        # 清理臨時數據
        del temp_loader, all_dest_ids

        # 創建驗證數據載入器
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            collate_fn=collate_fn
        )

        # 對每種數據比例和模型類型進行實驗
        for ratio in self.config['data_ratios']:
            print(f"\n{'='*50}")
            print(f"Experiment Data Ratio: {ratio*100:.0f}%")
            print(f"{'='*50}")

            # 創建數據載入器
            train_loader = DataLoader(
                data_subsets[ratio],
                batch_size=self.config['batch_size'],
                shuffle=True,
                collate_fn=collate_fn
            )

            for model_type in ['pretrained', 'from_scratch']:
                # 創建模型
                model = self.create_model(model_type, num_destinations)

                # 訓練模型
                results = self.train_model(model, train_loader, val_loader, model_type, ratio)

                # 保存結果
                if ratio not in self.results[model_type]:
                    self.results[model_type][ratio] = {}
                self.results[model_type][ratio] = results

                # 使用記憶體優化器清理
                del model
                self.memory_optimizer.aggressive_cleanup()

        # 實驗完成後的最終記憶體統計
        if self.device.type == "cuda":
            self.memory_optimizer.print_memory_stats("All experiments completed")
            print(f"🎯 Final peak memory usage: {self.memory_optimizer.peak_memory:.2f} GB")

        # 保存和可視化結果
        self.save_results()
        self.visualize_results()

    def save_results(self):
        """保存實驗結果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = RESULTS_DIR / f"experiment_results_{timestamp}"
        os.makedirs(results_dir, exist_ok=True)

        # 保存原始結果
        with open(os.path.join(results_dir, 'raw_results.pkl'), 'wb') as f:
            pickle.dump(self.results, f)

        # 保存配置
        with open(os.path.join(results_dir, 'config.pkl'), 'wb') as f:
            pickle.dump(self.config, f)

        # 保存訓練好的模型參數
        models_dir = os.path.join(results_dir, 'trained_models')
        os.makedirs(models_dir, exist_ok=True)

        for model_type in ['pretrained', 'from_scratch']:
            for ratio in self.config['data_ratios']:
                if ratio in self.results[model_type]:
                    model_filename = f"{model_type}_data{ratio*100:.0f}percent.pt"
                    model_path = os.path.join(models_dir, model_filename)

                    # 保存模型狀態字典
                    torch.save(
                        self.results[model_type][ratio]['final_model'],
                        model_path
                    )
                    print(f"💾 Model saved: {model_filename}")

        self.results_dir = str(results_dir)
        print(f"📁 Results saved to: {results_dir}")
        print(f"🤖 Trained models saved to: {models_dir}")

    def visualize_results(self):
        """可視化實驗結果"""
        print("\n📊 Generating visualization charts...")

        # 設置繪圖風格
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # 1. 訓練損失收斂圖
        self.plot_training_convergence()

        # 2. 驗證表現比較圖
        self.plot_validation_comparison()

        # 3. 評估指標比較圖
        self.plot_metrics_comparison()

        # 4. 學習率變化圖
        self.plot_learning_rate_schedule()

        print(f"📊 All charts saved to: {self.results_dir}")

    def plot_training_convergence(self):
        """繪製訓練損失收斂圖"""
        print("📊 Plotting training convergence...")

        # 檢查數據完整性
        for model_type in ['pretrained', 'from_scratch']:
            for ratio in self.config['data_ratios']:
                if ratio in self.results[model_type]:
                    train_losses = self.results[model_type][ratio]['train_losses']
                    print(f"   {model_type} {ratio*100:.0f}%: {len(train_losses)} loss values")
                else:
                    print(f"   ⚠️ Missing results for {model_type} {ratio*100:.0f}%")

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        for i, ratio in enumerate(self.config['data_ratios']):
            ax = axes[i]
            has_data = False

            # 繪製兩種模型的訓練損失
            for model_type, color in [('pretrained', 'blue'), ('from_scratch', 'red')]:
                if ratio in self.results[model_type]:
                    train_losses = self.results[model_type][ratio]['train_losses']
                    if len(train_losses) > 0:  # 確保有數據
                        epochs = range(1, len(train_losses) + 1)
                        # 主軸：訓練損失
                        ax.plot(epochs, train_losses, color=color,
                               label=f'{model_type.replace("_", " ").title()}',
                               linewidth=2, marker='o', markersize=4)

                        # 添加學習率信息 (右軸)
                        if 'learning_rates' in self.results[model_type][ratio]:
                            learning_rates = self.results[model_type][ratio]['learning_rates']
                            if len(learning_rates) == len(train_losses):
                                ax2 = ax.twinx()
                                ax2.plot(epochs, learning_rates, color=color, linestyle='--', alpha=0.6, linewidth=1)
                                ax2.set_ylabel('Learning Rate', fontsize=8)
                                ax2.tick_params(axis='y', labelsize=8)
                                ax2.set_yscale('log')  # 學習率用對數尺度顯示

                        has_data = True
                    else:
                        print(f"   ⚠️ Empty train_losses for {model_type} {ratio*100:.0f}%")

            if has_data:
                ax.set_title(f'Training Data Ratio: {ratio*100:.0f}%', fontsize=12, fontweight='bold')
                ax.set_xlabel('Epoch')
                ax.set_ylabel('Training Loss')
                ax.legend()
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'Training Data Ratio: {ratio*100:.0f}% (No Data)', fontsize=12)

        # 隱藏多餘的子圖
        if len(self.config['data_ratios']) < len(axes):
            for j in range(len(self.config['data_ratios']), len(axes)):
                axes[j].set_visible(False)

        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'training_convergence.png'), dpi=300, bbox_inches='tight')
        print(f"✅ Training convergence plot saved")
        plt.close()

    def plot_validation_comparison(self):
        """繪製驗證損失比較圖"""
        ratios = self.config['data_ratios']
        pretrained_losses = []
        scratch_losses = []

        for ratio in ratios:
            pretrained_losses.append(self.results['pretrained'][ratio]['val_losses'][-1])
            scratch_losses.append(self.results['from_scratch'][ratio]['val_losses'][-1])

        x = np.arange(len(ratios))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 8))

        bars1 = ax.bar(x - width/2, pretrained_losses, width, label='Pretrained', color='skyblue', alpha=0.8)
        bars2 = ax.bar(x + width/2, scratch_losses, width, label='From Scratch', color='lightcoral', alpha=0.8)

        ax.set_xlabel('Training Data Ratio', fontsize=12)
        ax.set_ylabel('Final Validation Loss', fontsize=12)
        ax.set_title('Validation Loss Comparison Across Data Ratios', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{r*100:.0f}%' for r in ratios])
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 添加數值標籤
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom')

        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'validation_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def plot_metrics_comparison(self):
        """繪製評估指標比較圖"""
        metrics_names = ['ade', 'fde', 'eos_accuracy']
        metric_labels = ['ADE (Average Displacement Error)', 'FDE (Final Displacement Error)', 'EOS Accuracy']

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        for i, (metric, label) in enumerate(zip(metrics_names, metric_labels)):
            ratios = self.config['data_ratios']
            pretrained_values = []
            scratch_values = []

            for ratio in ratios:
                pretrained_values.append(self.results['pretrained'][ratio]['val_metrics'][-1][metric])
                scratch_values.append(self.results['from_scratch'][ratio]['val_metrics'][-1][metric])

            x = np.arange(len(ratios))
            width = 0.35

            ax = axes[i]
            bars1 = ax.bar(x - width/2, pretrained_values, width, label='Pretrained', alpha=0.8)
            bars2 = ax.bar(x + width/2, scratch_values, width, label='From Scratch', alpha=0.8)

            ax.set_xlabel('Training Data Ratio')
            ax.set_ylabel(label)
            ax.set_title(f'{label} Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels([f'{r*100:.0f}%' for r in ratios])
            ax.legend()
            ax.grid(True, alpha=0.3)

            # 添加數值標籤
            for bar in bars1:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=8)

            for bar in bars2:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'metrics_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def plot_learning_rate_schedule(self):
        """繪製學習率變化圖"""
        print("📊 Plotting learning rate schedule...")

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        for i, ratio in enumerate(self.config['data_ratios']):
            ax = axes[i]
            has_data = False

            # 繪製兩種模型的學習率變化
            for model_type, color in [('pretrained', 'blue'), ('from_scratch', 'red')]:
                if ratio in self.results[model_type] and 'learning_rates' in self.results[model_type][ratio]:
                    learning_rates = self.results[model_type][ratio]['learning_rates']
                    if len(learning_rates) > 0:
                        epochs = range(1, len(learning_rates) + 1)
                        ax.plot(epochs, learning_rates, color=color,
                               label=f'{model_type.replace("_", " ").title()}',
                               linewidth=2, marker='s', markersize=4)
                        has_data = True

            if has_data:
                ax.set_title(f'Learning Rate Schedule - Data Ratio: {ratio*100:.0f}%', fontsize=12, fontweight='bold')
                ax.set_xlabel('Epoch')
                ax.set_ylabel('Learning Rate')
                ax.set_yscale('log')  # 使用對數尺度
                ax.legend()
                ax.grid(True, alpha=0.3)

                # 添加學習率變化的節點標記
                step_epochs = list(range(5, self.config['epochs'], 5))  # 每5個epoch的節點
                for step_epoch in step_epochs:
                    if step_epoch <= len(learning_rates):
                        ax.axvline(x=step_epoch, color='gray', linestyle=':', alpha=0.5)
            else:
                ax.text(0.5, 0.5, 'No LR Data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'LR Schedule - Data Ratio: {ratio*100:.0f}% (No Data)', fontsize=12)

        # 隱藏多餘的子圖
        if len(self.config['data_ratios']) < len(axes):
            for j in range(len(self.config['data_ratios']), len(axes)):
                axes[j].set_visible(False)

        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'learning_rate_schedule.png'), dpi=300, bbox_inches='tight')
        print("✅ Learning rate schedule plot saved")
        plt.close()

def main():
    """主函數"""
    # 實驗配置
    config = {
        # 數據設定
        'data_path': str(PROCESSED_DATA_DIR / 'finetune_samples_out_with_eos.pt'),
        'data_ratios': [0.1, 0.25, 0.5, 0.75, 1.0],  # 不同的訓練數據比例

        # 模型設定
        'pretrained_model_path': str(CHECKPOINT_DIR / 'foundation_model_mmm_federated.pt'),
        'model_dim': 256,
        'n_head': 8,
        'num_encoder_layers': 6,
        'num_decoder_layers': 2,

        # 訓練設定
        'epochs': 20,  # 增加epochs以便觀察收斂趨勢
        'batch_size': 2,  # 極小批次大小避免記憶體問題
        'learning_rate': 1e-4,
    }

    print("🚀 Starting Fine-tuning Comparison Experiment")
    print("=" * 60)
    print("Objective: Compare pretrained model vs from-scratch model performance across different data ratios")
    print(f"Data ratios: {[f'{r*100:.0f}%' for r in config['data_ratios']]}")
    print(f"Training epochs: {config['epochs']}")
    print(f"Evaluation metrics: Coordinate MSE, EOS Accuracy, ADE, FDE (移除Time MSE)")
    print("=" * 60)

    # 檢查必要文件
    if not os.path.exists(config['data_path']):
        print(f"❌ Data file not found: {config['data_path']}")
        print("   Please run preprocess_unseen_route.py first to generate data")
        return

    if not os.path.exists(config['pretrained_model_path']):
        print(f"⚠️ Pretrained model not found: {config['pretrained_model_path']}")
        print("   Will only run from-scratch training experiments")

    # 運行實驗
    experiment = ComparisonExperiment(config)
    experiment.run_experiment()

    print("\n🎉 Experiment completed!")
    print("📊 Please check the generated charts for experiment results")

if __name__ == '__main__':
    main()
