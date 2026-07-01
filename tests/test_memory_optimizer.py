"""
測試 CUDA 記憶體優化器
"""

import torch
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from cuda_memory_optimizer import CUDAMemoryOptimizer, memory_monitor, cuda_memory_efficient

def test_memory_optimizer():
    """測試記憶體優化器的功能"""
    print("🧪 Testing CUDA Memory Optimizer")
    print("=" * 50)

    # 初始化優化器
    optimizer = CUDAMemoryOptimizer(verbose=True)

    # 測試 1: 基本記憶體監控
    print("\n📊 Test 1: Basic Memory Monitoring")
    optimizer.print_memory_stats("Initial state")

    # 測試 2: 記憶體上下文管理器
    print("\n🔍 Test 2: Memory Context Manager")
    with optimizer.memory_context("Creating test tensors"):
        # 創建一些測試張量
        test_tensors = []
        for i in range(5):
            tensor = torch.randn(1000, 1000, device=optimizer.device)
            test_tensors.append(tensor)

    # 測試 3: 智能清理
    print("\n🤖 Test 3: Smart Cleanup")
    optimizer.smart_cleanup(threshold_gb=0.1)  # 低閾值測試

    # 測試 4: 激進清理
    print("\n🧹 Test 4: Aggressive Cleanup")
    optimizer.aggressive_cleanup()

    # 測試 5: 裝飾器
    print("\n🎭 Test 5: Memory Monitor Decorator")

    @memory_monitor
    def create_large_tensor():
        return torch.randn(2000, 2000, device=optimizer.device)

    @cuda_memory_efficient(cleanup_freq=2)
    def process_tensor(tensor):
        return tensor * 2 + 1

    # 使用裝飾器
    large_tensor = create_large_tensor()
    processed = process_tensor(large_tensor)
    processed = process_tensor(processed)  # 觸發清理

    # 最終狀態
    print("\n✅ Test completed")
    optimizer.print_memory_stats("Final state")

    if optimizer.device.type == "cuda":
        print(f"🏔️ Peak memory: {optimizer.peak_memory:.2f} GB")

if __name__ == "__main__":
    test_memory_optimizer()
