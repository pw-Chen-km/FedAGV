"""
AGV軌跡預測 - Fine-tuning 階段資料預處理 (最終版)
- 根據 Current segment 分組，為自迴歸模型生成大量的「歷史-未來」訓練樣本。
- 每個樣本的未來軌跡都包含了 EOS (End-of-Sequence) 標記，讓模型學會何時停止。
- **重要更新**: 現在包含 pretraining stage 的 motion 特徵 (速度、方向、功率、電流)，
  讓 fine-tuning 能充分利用預訓練模型學到的 AGV 物理動態知識。
"""

import pandas as pd
import numpy as np
import torch
import pickle
import os
import sys
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

class FineTuningPreprocessor:
    """
    為 Fine-tuning 階段的自迴歸模型準備數據。
    生成的數據包含 EOS 信號，以訓練模型的停止機制。

    **關鍵特點 (符合 Encoder-Decoder 技術規格):**
    - 歷史序列格式: [Δt, speed, power, current, heading, speed_r, speed_l] (7維運動特徵)
    - 未來序列格式: [x, y, Δt, is_eos] (4維時空+EOS特徵)
    - 包含時間間隔 Δt 計算，符合自迴歸建模需求
    """

    def __init__(self, history_length: int = 10, min_future_length: int = 3, max_future_length: int = None):
        """
        初始化預處理器。

        Args:
            history_length (int): 輸入模型所需的歷史軌跡點數量。
            min_future_length (int): 一個有效的預測目標至少需要多長。
            max_future_length (int | None): 最大未來步數上限；None 表示使用「自然長度」直到該段結束。
        """
        self.history_length = history_length
        self.min_future_length = min_future_length
        self.max_future_length = max_future_length

        # 與 pretraining stage 一致的 7 維運動特徵 (不包含座標)
        self.motion_feature_columns = [
            'Speed',
            'Power',
            'Current',
            'Heading',
            'Speed_R',
            'Speed_L'
        ]

        # 定義與 out.csv 格式對齊的13個欄位

        self.all_column_names = [
            'System Time',
            'X-coordinate',
            'Y-coordinate',
            'Speed',
            'Power',
            'Current',
            'Time stamp',
            'Heading',
            'Speed_R',
            'Speed_L',
            'Target reached',
            'Current segment',
            'Going to ID'
        ]
        # 關鍵欄位的簡稱
        self.X_COORD = 'X-coordinate'
        self.Y_COORD = 'Y-coordinate'
        self.TIMESTAMP = 'Time stamp'
        self.DEST_ID = 'Going to ID'
        self.SEGMENT_ID = 'Current segment'

    def load_and_clean_data(self, file_path: str):
        """載入並進行基礎清理和排序"""
        print(f"🔄 載入 Fine-tuning 資料從: {file_path}...")
        try:
            df = pd.read_csv(file_path, header=None)
            if df.shape[1] != len(self.all_column_names):
                print(f"❌ 錯誤: 預期 {len(self.all_column_names)} 個欄位, 但檔案中有 {df.shape[1]} 個。")
                return None
            df.columns = self.all_column_names

            # 轉換時間戳並排序 (處理 out.csv 的特殊格式)
            try:
                df[self.TIMESTAMP] = pd.to_datetime(df[self.TIMESTAMP], format='%m/%d/%Y %I:%M:%S %p', errors='coerce')
            except:
                df[self.TIMESTAMP] = pd.to_datetime(df[self.TIMESTAMP], errors='coerce')

            df.dropna(subset=[self.TIMESTAMP, self.SEGMENT_ID, self.DEST_ID], inplace=True)
            df = df.sort_values(by=self.TIMESTAMP).reset_index(drop=True)

            print(f"✅ 成功載入並清理資料: {len(df)} 筆有效記錄。")
            return df
        except Exception as e:
            print(f"❌ 資料載入失敗: {e}")
            return None

    def _generate_samples_from_trip(self, trip_df: pd.DataFrame):
        """
        從單一的行駛路段 (trip) DataFrame 中生成符合技術規格的自迴歸樣本。

        **新的數據格式 (符合 Encoder-Decoder 規格):**
        - history_features: [Δt, speed, power, current, heading, speed_r, speed_l] (7維)
        - future_points: [x, y, Δt, is_eos] (4維)
        """
        samples = []

        destination_id = trip_df[self.DEST_ID].iloc[0]
        segment_id = trip_df[self.SEGMENT_ID].iloc[0]

        coords = trip_df[[self.X_COORD, self.Y_COORD]].values
        timestamps_ns = trip_df[self.TIMESTAMP].astype(np.int64).values

        # 提取 6 維 motion 特徵
        motion_features = trip_df[self.motion_feature_columns].values

        # 計算時間間隔 Δt (秒)
        time_deltas = np.zeros(len(timestamps_ns), dtype=np.float32)
        time_deltas[1:] = (timestamps_ns[1:] - timestamps_ns[:-1]) / 1_000_000_000.0

        for t in range(self.history_length, len(trip_df) - self.min_future_length + 1):

            hist_start, hist_end = t - self.history_length, t
            future_start, future_end = t, len(trip_df)
            # 若設定了最大未來長度，則裁剪至上限；否則使用自然長度（直到路段結束）
            if self.max_future_length is not None:
                future_end = min(future_start + self.max_future_length, len(trip_df))

            # === 歷史序列：7維運動特徵 [Δt, speed, power, current, heading, speed_r, speed_l] ===
            history_deltas = time_deltas[hist_start:hist_end].reshape(-1, 1)
            history_motion = motion_features[hist_start:hist_end]
            history_features = np.concatenate([history_deltas, history_motion], axis=1)

            # === 未來序列：4維 [x, y, Δt, is_eos] ===
            future_coords = coords[future_start:future_end]
            future_deltas = time_deltas[future_start:future_end]

            # 創建未來軌跡序列 (包含EOS點)
            num_future_points = len(future_coords)
            future_points_with_eos = np.zeros((num_future_points + 1, 4), dtype=np.float32)

            # 填入真實的未來軌跡點 [x, y, Δt, 0]
            future_points_with_eos[:-1, :2] = future_coords
            future_points_with_eos[:-1, 2] = future_deltas
            future_points_with_eos[:-1, 3] = 0.0  # is_eos = 0

            # 添加 EOS 點 [last_x, last_y, 0, 1]
            future_points_with_eos[-1, :2] = future_coords[-1]
            future_points_with_eos[-1, 2] = 0.0  # EOS點的Δt設為0
            future_points_with_eos[-1, 3] = 1.0  # is_eos = 1

            # 計算總的ETA時間
            time_now_ns = timestamps_ns[hist_end - 1]
            time_end_ns = timestamps_ns[future_end - 1]
            eta_seconds = (time_end_ns - time_now_ns) / 1_000_000_000.0

            sample = {
                'segment_id': segment_id,
                'destination_id': int(destination_id),
                'history_features': history_features.astype(np.float32),  # 改名並使用7維運動特徵
                'future_points': future_points_with_eos,  # 使用4維[x,y,Δt,is_eos]格式
                'eta_seconds': float(eta_seconds)
            }
            samples.append(sample)

        return samples

    def process(self, file_path: str):
        """
        完整處理流程：載入、分組、生成樣本。
        """
        df = self.load_and_clean_data(file_path)
        if df is None:
            return []

        all_samples = []

        # 使用 groupby 將數據按 `Current segment` 分成獨立的行駛路段
        # 確保 segment ID 是整數且非空
        df = df.dropna(subset=[self.SEGMENT_ID])
        df[self.SEGMENT_ID] = df[self.SEGMENT_ID].astype(int)
        trip_groups = df.groupby(self.SEGMENT_ID)

        print(f"🗺️ 檢測到 {len(trip_groups)} 個獨立的行駛路段 (segments)。")
        print("⏳ 開始為每個路段生成自迴歸樣本...")

        for segment_id, trip_df in tqdm(trip_groups, desc="處理路段"):
            if len(trip_df) >= self.history_length + self.min_future_length:
                samples_from_trip = self._generate_samples_from_trip(trip_df)
                all_samples.extend(samples_from_trip)

        print(f"✅ 生成完成！總共創建了 {len(all_samples)} 個訓練樣本。")

        # === 擬合並保存座標標準化器 ===
        try:
            all_coords = []
            for sample in all_samples:
                # 只對非 padding/EOS 的座標擬合（最後一個為 EOS 也包含座標，仍可納入）
                coords = sample['future_points'][:, :2]
                all_coords.append(coords)
            if len(all_coords) > 0:
                all_coords_np = np.vstack(all_coords)
                scaler = StandardScaler()
                scaler.fit(all_coords_np)

                scaler_dir = PROCESSED_DATA_DIR
                os.makedirs(scaler_dir, exist_ok=True)
                scaler_path = os.path.join(scaler_dir, 'finetune_coord_scaler.pkl')
                with open(scaler_path, 'wb') as f:
                    pickle.dump(scaler, f)
                print(f"💾 座標標準化器已保存至: {scaler_path}")
            else:
                print("⚠️ 無可用座標用於擬合標準化器，略過保存。")
        except Exception as e:
            print(f"⚠️ 保存座標標準化器時發生問題: {e}")
        return all_samples

if __name__ == "__main__":
    # --- 使用範例 ---

    # 使用 out.csv 檔案
    test_file_finetune = RAW_DATA_DIR / 'out.csv'  # 使用 out.csv
    output_path = PROCESSED_DATA_DIR / 'finetune_samples_out_with_eos.pt'

    if not os.path.exists(test_file_finetune):
        print(f"❌ 測試檔案 '{test_file_finetune}' 不存在，請確認路徑。")
    else:
        # 1. 初始化預處理器（自然長度 future_points；可選擇設置 max_future_length 進行裁剪）
        finetune_processor = FineTuningPreprocessor(history_length=20, min_future_length=3, max_future_length=None)

        # 2. 執行處理流程
        generated_samples = finetune_processor.process(file_path=test_file_finetune)

        # 3. 驗證並保存結果
        if generated_samples:
            print("\n🔍 驗證生成的樣本...")

            # 隨機抽查一個樣本並打印其結構
            sample_to_check = generated_samples[len(generated_samples) // 2]
            print("\n--- 抽查一個樣本 (符合 Encoder-Decoder 規格) ---")
            print(f"  路段 ID (Segment ID): {sample_to_check['segment_id']}")
            print(f"  目標 ID (Destination ID): {sample_to_check['destination_id']}")
            print(f"  歷史特徵形狀 (History Features Shape): {sample_to_check['history_features'].shape}")
            print(f"  未來軌跡形狀 (Future Points Shape): {sample_to_check['future_points'].shape}")
            print(f"  預計到達時間 (ETA): {sample_to_check['eta_seconds']:.2f} 秒")

            # 打印歷史特徵的前3個點
            print("\n  歷史特徵的前3個點 [Δt, speed, power, current, heading, speed_r, speed_l]:")
            print(sample_to_check['history_features'][:3])

            # 打印未來軌跡的最後3個點，以驗證 EOS 標記
            print("\n  未來軌跡的最後3個點 [x, y, Δt, is_eos]:")
            print(sample_to_check['future_points'][-3:])

            # 驗證新的數據格式
            print(f"\n  歷史序列特徵數量: {sample_to_check['history_features'].shape[1]} (應為7)")
            print(f"  未來序列特徵數量: {sample_to_check['future_points'].shape[1]} (應為4)")
            print("  歷史特徵順序: [Δt, speed, power, current, heading, speed_r, speed_l]")
            print("  未來軌跡順序: [x, y, Δt, is_eos]")

            # 保存處理好的樣本列表以供後續使用
            output_dir = os.path.dirname(output_path)
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            with open(output_path, 'wb') as f:
                pickle.dump(generated_samples, f)
            print(f"\n💾 所有 {len(generated_samples)} 個樣本已保存至: {output_path}")
