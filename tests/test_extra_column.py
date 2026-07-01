#!/usr/bin/env python3
"""
測試多餘 Speed_2 欄位的處理機制
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
sys.path.insert(0, str(PROJECT_ROOT))

from preprocess_meta_learning import MetaLearningPreprocessor

def test_extra_column_handling():
    """測試多餘欄位的處理"""
    print("🧪 測試多餘 Speed_2 欄位的處理機制...")

    # 測試 client2.csv（有 12 個欄位，包含 Speed_2）
    print("\n📊 測試 client2.csv（12 個欄位）...")
    processor = MetaLearningPreprocessor()

    try:
        df = processor.load_data(RAW_DATA_DIR / 'client2.csv')
        if df is not None:
            print(f"✅ client2.csv 載入成功，形狀: {df.shape}")
            print(f"   欄位名稱: {list(df.columns)}")

            # 檢查是否包含 Speed_2 欄位
            speed_2_col = 'FH.6000.[NNS] - Natural Navigation Signals.Speed_2'
            if speed_2_col in df.columns:
                print(f"   包含 Speed_2 欄位: {speed_2_col}")
                print(f"   Speed_2 前5個值: {df[speed_2_col].head().tolist()}")
            else:
                print("   ❌ 未找到 Speed_2 欄位")
        else:
            print("❌ client2.csv 載入失敗")
    except Exception as e:
        print(f"❌ 處理 client2.csv 時發生錯誤: {e}")

    # 測試 client3.csv（只有 11 個欄位）
    print("\n📊 測試 client3.csv（11 個欄位）...")
    try:
        df = processor.load_data(RAW_DATA_DIR / 'client3.csv')
        if df is not None:
            print(f"✅ client3.csv 載入成功，形狀: {df.shape}")
            print(f"   欄位名稱: {list(df.columns)}")
        else:
            print("❌ client3.csv 載入失敗")
    except Exception as e:
        print(f"❌ 處理 client3.csv 時發生錯誤: {e}")

if __name__ == "__main__":
    test_extra_column_handling()
