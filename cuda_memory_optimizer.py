"""
CUDA Memory Optimizer
專門用於 AGV 訓練的 CUDA 記憶體優化工具
"""

import torch
import gc
import psutil
import time
import sys
from functools import wraps
from contextlib import contextmanager
import warnings

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

class CUDAMemoryOptimizer:
    """CUDA 記憶體優化管理器"""

    def __init__(self, device=None, verbose=True):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = verbose
        self.memory_history = []
        self.peak_memory = 0

        if self.device.type == "cuda":
            # 設置記憶體分配策略
            torch.cuda.empty_cache()
            self._set_memory_fraction()
            self._print_gpu_info()

    def _set_memory_fraction(self, fraction=0.9):
        """設置 GPU 記憶體使用上限"""
        try:
            if torch.cuda.is_available():
                total_memory = torch.cuda.get_device_properties(0).total_memory
                torch.cuda.set_per_process_memory_fraction(fraction)
                if self.verbose:
                    print(f"🔧 GPU Memory limit set to {fraction*100:.0f}% ({total_memory * fraction / 1024**3:.1f} GB)")
        except Exception as e:
            if self.verbose:
                print(f"⚠️ Failed to set memory fraction: {e}")

    def _print_gpu_info(self):
        """打印 GPU 資訊"""
        if self.device.type == "cuda" and self.verbose:
            props = torch.cuda.get_device_properties(0)
            print(f"🖥️ GPU: {props.name}")
            print(f"   Total Memory: {props.total_memory / 1024**3:.1f} GB")
            print(f"   Current Usage: {self.get_memory_usage():.1f} GB")

    def get_memory_usage(self):
        """獲取當前記憶體使用量 (GB)"""
        if self.device.type == "cuda":
            return torch.cuda.memory_allocated() / 1024**3
        return 0

    def get_memory_cached(self):
        """獲取快取記憶體 (GB)"""
        if self.device.type == "cuda":
            return torch.cuda.memory_reserved() / 1024**3
        return 0

    def print_memory_stats(self, prefix=""):
        """打印詳細記憶體統計"""
        if self.device.type == "cuda" and self.verbose:
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            max_allocated = torch.cuda.max_memory_allocated() / 1024**3
            max_reserved = torch.cuda.max_memory_reserved() / 1024**3

            print(f"📊 {prefix} GPU Memory Stats:")
            print(f"   Allocated: {allocated:.2f} GB (Max: {max_allocated:.2f} GB)")
            print(f"   Reserved:  {reserved:.2f} GB (Max: {max_reserved:.2f} GB)")

            # 更新峰值記憶體
            self.peak_memory = max(self.peak_memory, allocated)

    def aggressive_cleanup(self):
        """激進的記憶體清理"""
        if self.verbose:
            before_mem = self.get_memory_usage()

        # 1. 清理 Python 垃圾回收
        gc.collect()

        # 2. 清理 CUDA 快取
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        # 3. 重置記憶體統計
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        if self.verbose:
            after_mem = self.get_memory_usage()
            freed = before_mem - after_mem
            print(f"🧹 Aggressive cleanup: Freed {freed:.2f} GB")

    def smart_cleanup(self, threshold_gb=0.5):
        """智能記憶體清理 - 只在需要時清理"""
        current_mem = self.get_memory_usage()

        if current_mem > threshold_gb:
            if self.verbose:
                print(f"🤖 Smart cleanup triggered (current: {current_mem:.2f} GB)")
            self.aggressive_cleanup()

    @contextmanager
    def memory_context(self, description=""):
        """記憶體監控上下文管理器"""
        if self.verbose and description:
            print(f"🔍 Starting: {description}")

        start_mem = self.get_memory_usage()
        start_time = time.time()

        try:
            yield self
        finally:
            end_mem = self.get_memory_usage()
            end_time = time.time()

            memory_delta = end_mem - start_mem
            time_delta = end_time - start_time

            if self.verbose:
                status = "📈" if memory_delta > 0 else "📉" if memory_delta < 0 else "➡️"
                print(f"{status} {description}: {memory_delta:+.2f} GB in {time_delta:.1f}s")

    def memory_efficient_forward(self, model, *args, **kwargs):
        """記憶體高效的前向傳播"""
        try:
            # 檢查記憶體
            if self.get_memory_usage() > 8.0:  # 如果超過 8GB
                self.smart_cleanup()

            # 執行前向傳播 (不使用混合精度，避免精度不匹配)
            result = model(*args, **kwargs)

            return result

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                if self.verbose:
                    print("💥 OOM detected, performing emergency cleanup...")
                self.emergency_cleanup()
                # 重試一次
                result = model(*args, **kwargs)
                return result
            else:
                raise e

    def emergency_cleanup(self):
        """緊急記憶體清理"""
        if self.verbose:
            print("🚨 Emergency memory cleanup...")

        # 強制清理
        for obj in gc.get_objects():
            if torch.is_tensor(obj):
                del obj

        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        time.sleep(1)  # 給系統時間清理

        if self.verbose:
            print(f"🆘 Emergency cleanup complete: {self.get_memory_usage():.2f} GB")

    def optimize_model_for_memory(self, model):
        """為模型應用記憶體優化 (保持 Float32 精度)"""
        if self.device.type != "cuda":
            return model

        # 1. 啟用梯度檢查點 (如果支援)
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            if self.verbose:
                print("✅ Gradient checkpointing enabled")

        # 2. 確保模型使用 Float32 精度 (避免精度不匹配)
        model = model.float()
        if self.verbose:
            print("🔧 Model set to Float32 precision")

        # 3. 不在此處凍結參數 (應該在訓練代碼中處理)
        # 移除自動凍結，避免影響實驗設計

        return model

    def get_optimal_batch_size(self, model, sample_input, max_batch_size=32):
        """自動尋找最佳批次大小"""
        if self.device.type != "cuda":
            return min(8, max_batch_size)

        model.eval()
        optimal_batch_size = 1

        for batch_size in [1, 2, 4, 8, 16, 24, 32]:
            if batch_size > max_batch_size:
                break

            try:
                # 創建測試批次
                if isinstance(sample_input, dict):
                    test_batch = {}
                    for key, value in sample_input.items():
                        if torch.is_tensor(value):
                            test_batch[key] = value.repeat(batch_size, *[1]*len(value.shape[1:]))
                        else:
                            test_batch[key] = [value] * batch_size
                else:
                    test_batch = sample_input.repeat(batch_size, *[1]*len(sample_input.shape[1:]))

                # 測試前向傳播
                with torch.no_grad():
                    if isinstance(test_batch, dict):
                        _ = model(**test_batch)
                    else:
                        _ = model(test_batch)

                optimal_batch_size = batch_size

                # 清理測試數據
                del test_batch
                torch.cuda.empty_cache()

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    break
                else:
                    raise e

        if self.verbose:
            print(f"🎯 Optimal batch size: {optimal_batch_size}")

        return optimal_batch_size

def memory_monitor(func):
    """記憶體監控裝飾器"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        optimizer = CUDAMemoryOptimizer()
        with optimizer.memory_context(func.__name__):
            result = func(*args, **kwargs)
        return result
    return wrapper

def cuda_memory_efficient(cleanup_freq=10):
    """CUDA 記憶體高效裝飾器"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 每隔一定次數進行記憶體清理
            if not hasattr(wrapper, 'call_count'):
                wrapper.call_count = 0

            wrapper.call_count += 1

            try:
                result = func(*args, **kwargs)

                # 定期清理
                if wrapper.call_count % cleanup_freq == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                return result

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    # OOM 時緊急清理並重試
                    optimizer = CUDAMemoryOptimizer(verbose=False)
                    optimizer.emergency_cleanup()
                    return func(*args, **kwargs)
                else:
                    raise e
        return wrapper
    return decorator

# 使用範例
if __name__ == "__main__":
    # 初始化優化器
    optimizer = CUDAMemoryOptimizer()

    # 打印記憶體狀態
    optimizer.print_memory_stats("Initial")

    # 執行清理
    optimizer.aggressive_cleanup()

    # 使用上下文管理器
    with optimizer.memory_context("Test operation"):
        # 你的代碼
        pass
