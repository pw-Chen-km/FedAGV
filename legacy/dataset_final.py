"""
最終版本AGV軌跡數據集加載器
支持修復後的數據格式：
- X,Y坐標保持原始物理值
- 分類特徵保持整數
- Stratified split
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import pickle

class AGVTrajectoryDatasetFinal(Dataset):
    """最終版AGV軌跡數據集"""

    def __init__(self, data_dict):
        """
        初始化數據集
        data_dict包含:
        - inputs: [N, 12] 初始狀態
        - target_sequences: list of [T, 2] 軌跡序列
        - eos_sequences: list of [T, 1] EOS信號
        """
        self.inputs = data_dict['inputs']  # [N, 12]
        self.target_sequences = data_dict['target_sequences']  # list of arrays
        self.eos_sequences = data_dict['eos_sequences']  # list of arrays

        print(f"✅ 最終數據集載入:")
        print(f"   樣本數量: {len(self.inputs)}")
        print(f"   輸入維度: {self.inputs.shape[1]} (2位置+8連續+2分類)")
        print(f"   輸出維度: {self.target_sequences[0].shape[1]} (X,Y坐標)")

        # 檢查序列長度分佈
        seq_lengths = [len(seq) for seq in self.target_sequences]
        print(f"   序列長度: 平均{np.mean(seq_lengths):.1f}, 範圍[{min(seq_lengths)}, {max(seq_lengths)}]")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        """獲取單個樣本"""
        input_state = self.inputs[idx]  # [12]
        target_sequence = torch.FloatTensor(self.target_sequences[idx])  # [T, 2]
        eos_sequence = torch.FloatTensor(self.eos_sequences[idx])  # [T, 1]

        # 合併目標序列和EOS信號
        ground_truth = torch.cat([target_sequence, eos_sequence], dim=-1)  # [T, 3]

        return {
            'input': input_state,  # [12] 初始狀態
            'ground_truth': ground_truth,  # [T, 3] 軌跡+EOS
            'length': len(target_sequence)  # 序列長度
        }

def load_final_data(train_path='train_data_final.pt', val_path='val_data_final.pt'):
    """
    載入最終版本的AGV軌跡數據
    """
    print("🔄 載入最終版AGV軌跡數據...")

    try:
        # 載入訓練數據
        train_data = torch.load(train_path, map_location='cpu')
        val_data = torch.load(val_path, map_location='cpu')

        print(f"📂 成功載入:")
        print(f"   訓練數據: {train_path}")
        print(f"   驗證數據: {val_path}")

        # 創建數據集
        train_dataset = AGVTrajectoryDatasetFinal(train_data)
        val_dataset = AGVTrajectoryDatasetFinal(val_data)

        # 載入特徵信息
        try:
            with open('feature_info_final.pkl', 'rb') as f:
                feature_info = pickle.load(f)

            print(f"\n📊 特徵信息:")
            print(f"   位置特徵 (保持原始): {feature_info['position_features']}")
            print(f"   其他連續特徵 (標準化): {feature_info['other_continuous_features']}")
            print(f"   分類特徵 (保持整數): {feature_info['categorical_features']}")
            print(f"   標準化策略: {feature_info['normalization_strategy']}")

        except FileNotFoundError:
            print("⚠️ 找不到feature_info_final.pkl，使用默認特徵信息")

        return train_dataset, val_dataset

    except FileNotFoundError as e:
        print(f"❌ 錯誤: 找不到數據文件 {e}")
        print("請確保已運行: python data_preprocess_final.py")
        raise
    except Exception as e:
        print(f"❌ 載入數據時發生錯誤: {e}")
        raise

def collate_final_trajectories(batch):
    """
    最終版本的batch整理函數
    處理變長序列，進行零填充
    """
    inputs = torch.stack([item['input'] for item in batch])  # [B, 12]
    ground_truths = [item['ground_truth'] for item in batch]  # list of [T, 3]
    lengths = torch.LongTensor([item['length'] for item in batch])  # [B]

    # 獲取最大序列長度
    max_length = max(len(gt) for gt in ground_truths)
    batch_size = len(batch)

    # 零填充
    padded_ground_truths = torch.zeros(batch_size, max_length, 3)  # [B, T_max, 3]

    for i, gt in enumerate(ground_truths):
        seq_len = len(gt)
        padded_ground_truths[i, :seq_len] = gt

    return {
        'input': inputs,  # [B, 12] 初始狀態
        'ground_truth': padded_ground_truths,  # [B, T_max, 3] 填充後的軌跡+EOS
        'lengths': lengths  # [B] 實際序列長度
    }

def test_final_data_loading():
    """測試最終數據載入"""
    print("🧪 測試最終數據載入...")

    try:
        train_dataset, val_dataset = load_final_data()

        # 測試單個樣本
        sample = train_dataset[0]
        print(f"\n🔍 樣本檢查:")
        print(f"   輸入維度: {sample['input'].shape}")
        print(f"   輸出維度: {sample['ground_truth'].shape}")
        print(f"   序列長度: {sample['length']}")

        # 檢查數據範圍
        input_range = [sample['input'].min().item(), sample['input'].max().item()]
        output_xy = sample['ground_truth'][:, :2]  # X,Y坐標
        output_range = [output_xy.min().item(), output_xy.max().item()]

        print(f"   輸入數值範圍: [{input_range[0]:.3f}, {input_range[1]:.3f}]")
        print(f"   輸出X,Y範圍: [{output_range[0]:.3f}, {output_range[1]:.3f}]")

        # 檢查分類特徵是否為整數
        segment_id = sample['input'][-2].item()  # segment_id
        dest_id = sample['input'][-1].item()     # destination_id
        print(f"   分類特徵: segment_id={segment_id}, destination_id={dest_id}")

        if segment_id == int(segment_id) and dest_id == int(dest_id):
            print("   ✅ 分類特徵保持整數")
        else:
            print("   ❌ 分類特徵被錯誤標準化")

        # 測試DataLoader
        from torch.utils.data import DataLoader
        dataloader = DataLoader(train_dataset, batch_size=4, shuffle=False,
                              collate_fn=collate_final_trajectories)

        batch = next(iter(dataloader))
        print(f"\n📦 Batch測試:")
        print(f"   輸入batch: {batch['input'].shape}")
        print(f"   輸出batch: {batch['ground_truth'].shape}")
        print(f"   長度batch: {batch['lengths'].shape}")

        print("✅ 最終數據載入測試通過！")
        return True

    except Exception as e:
        print(f"❌ 測試失敗: {e}")
        return False

if __name__ == "__main__":
    test_final_data_loading()
