"""
AGV軌跡預測 - Meta Learning階段資料預處理 (增強版)
第一階段：Agnostic Pre-training (學習AGV物理動態)
- 新增功能：自動檢測時間不連續點，並將資料分割成連續片段進行處理。
"""

import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import pickle
import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

class MetaLearningPreprocessor:
    """
    Meta Learning階段的資料預處理器。
    - 能夠處理時間不連續的資料，確保生成的訓練序列在時間上是連續的。
    """

    def __init__(self):
        self.scaler = StandardScaler()

        # 定義與 Fine-tuning 資料完全對齊的13個欄位 (與 unseen route 一致)
        self.all_column_names = [
            'System Time',
            'FH.6000.[NNS] - Natural Navigation Signals.X-coordinate',
            'FH.6000.[NNS] - Natural Navigation Signals.Y-coordinate',
            'FH.6000.[NNS] - Natural Navigation Signals.Speed',
            'FH.6000.[ENS] - Energy Signals.Momentary power consumption',
            'FH.6000.[ENS] - Energy Signals.Momentary current consuption',
            'FH.6000.[TS] TIME STAMP.Time stamp',
            'FH.6000.[NNS] - Natural Navigation Signals.Heading',
            'FH.6000.[G2RDS] GROUP 2 - RIGHT DRIVE SIGNALS.ActualSpeed_R',
            'FH.6000.[G1LDS] GROUP 1 - LEFT DRIVE SIGNALS.ActualSpeed_L',
            'FH.6000.[NNS] - Natural Navigation Signals.Target reached',
            'FH.6000.[NNS] - Natural Navigation Signals.Current segment',
            'FH.6000.[NNS] - Natural Navigation Signals.Going to ID'
        ]

        # 選定6個核心 motion 特徵 + 時間戳 (與 unseen route 的順序一致)
        self.feature_columns_from_raw = [
            'FH.6000.[NNS] - Natural Navigation Signals.Speed',
            'FH.6000.[ENS] - Energy Signals.Momentary power consumption',
            'FH.6000.[ENS] - Energy Signals.Momentary current consuption',
            'FH.6000.[NNS] - Natural Navigation Signals.Heading',
            'FH.6000.[G2RDS] GROUP 2 - RIGHT DRIVE SIGNALS.ActualSpeed_R',
            'FH.6000.[G1LDS] GROUP 1 - LEFT DRIVE SIGNALS.ActualSpeed_L',
            'FH.6000.[TS] TIME STAMP.Time stamp'
        ]

        # 最終使用的特徵名稱，以 delta_t 開頭 (與 motion 特徵順序一致)
        self.final_feature_names = [
            'delta_t', 'Speed', 'Power', 'Current',
            'Heading', 'ActualSpeed_R', 'ActualSpeed_L'
        ]

    def load_data(self, file_path):
        """載入無標頭的meta learning資料，並手動指定欄位名稱"""
        print(f"🔄 載入Meta Learning資料從: {file_path}...")

        try:
            df = pd.read_csv(file_path, header=None)
            print(f"✅ 成功載入資料: {df.shape[0]} 筆記錄, {df.shape[1]} 個欄位")

            # 檢測欄位數量並處理多餘或缺少的欄位
            if df.shape[1] == len(self.all_column_names):
                # 標準情況：13個欄位 (與 unseen route 一致)
                df.columns = self.all_column_names
                print("📋 使用標準13欄位配置")
            elif df.shape[1] == len(self.all_column_names) + 1:
                # 多了一個欄位，可能是 Speed_2
                print("🔍 檢測到多餘欄位，正在處理...")

                # 創建包含多餘欄位的臨時欄位名稱列表
                temp_column_names = self.all_column_names.copy()
                # 在 Speed_2 的位置插入一個臨時欄位名稱
                speed_2_index = 8  # Speed_2 在原始列表中的位置
                temp_column_names.insert(speed_2_index, 'EXTRA_SPEED_2')

                df.columns = temp_column_names

                # 檢查是否確實是 Speed_2 欄位（通過檢查數據模式）
                if 'EXTRA_SPEED_2' in df.columns:
                    print("🗑️ 檢測到多餘的 Speed_2 欄位，正在刪除...")
                    df = df.drop(columns=['EXTRA_SPEED_2'])
                    print("✅ 多餘的 Speed_2 欄位已刪除")

                # 重新指定正確的欄位名稱
                df.columns = self.all_column_names
            elif df.shape[1] == len(self.all_column_names) - 1:
                # 少了一個欄位，可能是缺少 Speed_2
                print("🔍 檢測到缺少欄位，正在處理...")

                # 創建缺少 Speed_2 的臨時欄位名稱列表
                temp_column_names = self.all_column_names.copy()
                speed_2_index = 8  # Speed_2 在原始列表中的位置
                missing_column = temp_column_names.pop(speed_2_index)

                df.columns = temp_column_names

                # 在缺少 Speed_2 的位置插入一個全零欄位
                print(f"➕ 缺少欄位 '{missing_column}'，正在插入零值欄位...")
                df.insert(speed_2_index, missing_column, 0.0)
                print(f"✅ 已插入零值欄位 '{missing_column}'")

                # 重新指定正確的欄位名稱
                df.columns = self.all_column_names
            else:
                print(f"❌ 錯誤: 預期的欄位數量 ({len(self.all_column_names)}) 與檔案中的欄位數量 ({df.shape[1]}) 不符。")
                print(f"   支援的欄位數量: {len(self.all_column_names) - 1} (缺少欄位), {len(self.all_column_names)} (標準), 或 {len(self.all_column_names) + 1} (多餘欄位)")
                return None

            return df

        except Exception as e:
            print(f"❌ 資料載入失敗: {e}")
            return None

    def extract_physical_features(self, df):
        """提取核心物理特徵，計算delta_t，並處理時間戳"""
        print("🔧 提取物理特徵並計算時間差 (delta_t)...")

        timestamp_col = 'FH.6000.[TS] TIME STAMP.Time stamp'

        # 僅提取需要的欄位以提升效率
        features_df = df[self.feature_columns_from_raw].copy()

        # 處理日期時間字串，無效的直接刪除
        features_df[timestamp_col] = pd.to_datetime(features_df[timestamp_col], errors='coerce')
        features_df.dropna(subset=[timestamp_col], inplace=True)

        # 按時間戳排序，這是保證時間連續性的關鍵第一步
        features_df = features_df.sort_values(by=timestamp_col).reset_index(drop=True)

        # 計算 delta_t (單位：秒)
        numeric_timestamps = features_df[timestamp_col].astype(np.int64)
        delta_t_seconds = numeric_timestamps.diff().fillna(0) / 1_000_000_000.0

        # 創建最終的特徵 DataFrame
        final_features = pd.DataFrame()
        final_features['delta_t'] = delta_t_seconds

        # 按照 final_feature_names 的順序添加其他特徵 (與 unseen route 一致)
        final_features['Speed'] = features_df['FH.6000.[NNS] - Natural Navigation Signals.Speed']
        final_features['Power'] = features_df['FH.6000.[ENS] - Energy Signals.Momentary power consumption']
        final_features['Current'] = features_df['FH.6000.[ENS] - Energy Signals.Momentary current consuption']
        final_features['Heading'] = features_df['FH.6000.[NNS] - Natural Navigation Signals.Heading']
        final_features['ActualSpeed_R'] = features_df['FH.6000.[G2RDS] GROUP 2 - RIGHT DRIVE SIGNALS.ActualSpeed_R']
        final_features['ActualSpeed_L'] = features_df['FH.6000.[G1LDS] GROUP 1 - LEFT DRIVE SIGNALS.ActualSpeed_L']

        # 處理可能因合併產生的缺失值
        final_features = final_features.fillna(0)

        print(f"📊 特徵提取完成，共 {len(final_features)} 筆有效記錄。")
        return final_features

    def create_time_sequences(self, features, sequence_length=50, continuity_threshold_seconds=2.0):
        """
        創建時間序列。
        核心功能：會根據 delta_t 自動將數據分割成連續片段，並只在片段內部生成序列。
        """
        print(f"🔄 創建長度為 {sequence_length} 的時間序列...")
        print(f"   - 時間連續性閾值設定為: {continuity_threshold_seconds} 秒")

        if len(features) < sequence_length:
            print("❌ 資料長度不足，無法創建序列。")
            return np.array([]), np.array([])

        # --- 關鍵修改：數據分割 ---
        # 1. 找出所有時間不連續的「斷點」
        break_indices = features.index[features['delta_t'] > continuity_threshold_seconds].tolist()
        print(f"   - 檢測到 {len(break_indices)} 個時間不連續的斷點。")

        # 2. 根據斷點生成連續的數據片段 (segments)
        segments = []
        start_idx = 0
        for break_idx in break_indices:
            # 斷點前的片段
            if break_idx > start_idx:
                segments.append((start_idx, break_idx))
            # 新的片段從斷點後開始
            start_idx = break_idx
        # 加入最後一個片段
        segments.append((start_idx, len(features)))

        # 3. 在每個連續片段內部生成序列
        all_sequences = []
        for start, end in segments:
            segment_len = end - start
            if segment_len >= sequence_length:
                # 提取該片段的數據
                segment_data = features.iloc[start:end]

                # --- 注意：這裡的實現是為遮罩任務(MMM)準備的 ---
                # 我們將整個連續片段作為一個序列
                # 如果您仍想做下一步預測，可以取消註解下面的舊邏輯
                for i in range(sequence_length, len(segment_data) + 1):
                    input_seq = segment_data.iloc[i-sequence_length:i].values
                    all_sequences.append(input_seq)

        if not all_sequences:
            print("❌ 未能生成任何有效的序列，請檢查 sequence_length 和資料連續性。")
            return np.array([]), np.array([])

        # 4. 將所有序列轉換為 Numpy 陣列並進行標準化
        X_sequences = np.array(all_sequences, dtype=np.float32)

        # 標準化：Scaler 在整個數據集上擬合，然後應用於所有序列
        # 為了正確標準化，我們先將3D數據重塑為2D
        num_samples, seq_len, num_features = X_sequences.shape
        X_reshaped = X_sequences.reshape(-1, num_features)

        print(f"   - 正在對 {X_reshaped.shape[0]} 個時間點進行標準化...")
        self.scaler.fit(X_reshaped)
        X_scaled_reshaped = self.scaler.transform(X_reshaped)

        # 將標準化後的數據重塑回3D
        X_scaled = X_scaled_reshaped.reshape(num_samples, seq_len, num_features)

        print(f"✅ 成功從 {len(segments)} 個連續片段中生成了 {len(X_scaled)} 個序列")
        print(f"   最終輸入形狀 (用於MMM): {X_scaled.shape}")

        # 對於MMM，y通常是原始未標準化的序列（或其遮罩版本），這裡我們返回X供後續處理
        return X_scaled

    def save_processed_data(self, data_to_save, scaler, output_dir=PROCESSED_DATA_DIR, client_id=1):
        """保存處理後的資料和Scaler"""
        output_dir = Path(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        print(f"💾 保存客戶端 {client_id} 的處理後資料...")
        torch.save(data_to_save, output_dir / f'client_{client_id}_data.pt')
        with open(output_dir / f'client_{client_id}_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        print(f"✅ 資料已保存到 {output_dir}/")

    def process_client_data(self, file_path, sequence_length=50, client_id=1):
        """處理單一客戶端的完整流程"""
        print(f"\n🚀 開始處理客戶端 {client_id} 的資料...")

        df = self.load_data(file_path)
        if df is None: return None

        features = self.extract_physical_features(df)

        # 獲取適合MMM的序列
        sequences = self.create_time_sequences(features, sequence_length)

        if sequences.shape[0] == 0:
            print(f"❌ 客戶端 {client_id} 無法生成有效資料，處理終止。")
            return None

        data_package = {
            'X_scaled': sequences, # 這是標準化後的序列
            'feature_names': self.final_feature_names
        }

        self.save_processed_data(data_package, self.scaler, client_id=client_id)

        print(f"✅ 客戶端 {client_id} 資料預處理完成！")
        return data_package

if __name__ == "__main__":
    """主函數，用於單獨測試此腳本"""
    # 使用當前目錄下的 client1.csv
    test_file = RAW_DATA_DIR / 'client1.csv'

    if os.path.exists(test_file):
        processor = MetaLearningPreprocessor()
        # 使用較長的序列長度，更適合Transformer模型
        processed_data = processor.process_client_data(file_path=test_file, sequence_length=50, client_id=1)

        if processed_data:
            print("\n🔍 驗證已保存的資料...")
            saved_data = torch.load(PROCESSED_DATA_DIR / 'client_1_data.pt', weights_only=False)
            print(f"   X_scaled shape: {saved_data['X_scaled'].shape}")
            print(f"   Feature names: {saved_data['feature_names']}")

            # 驗證Scaler
            with open(PROCESSED_DATA_DIR / 'client_1_scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
            print(f"   Scaler mean (delta_t): {scaler.mean_[0]:.4f}")

    else:
        print(f"❌ 測試檔案 '{test_file}' 不存在，請確認路徑。")
