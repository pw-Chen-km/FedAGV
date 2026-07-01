"""
AGV軌跡預測 - 路徑視覺化程式
視覺化Meta Learning和Unseen Route的AGV軌跡數據
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from datetime import datetime
import warnings
import sys
from pathlib import Path
warnings.filterwarnings('ignore')

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
FIGURE_DIR = PROJECT_ROOT / "assets" / "figures"
LOCAL_RAW_DATA_DIR = RAW_DATA_DIR / "local_data"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

class AGVRouteVisualizer:
    """AGV路徑視覺化器"""

    def __init__(self):
        self.colors = plt.cm.Set3(np.linspace(0, 1, 12))

    def load_meta_learning_data(self, file_path=LOCAL_RAW_DATA_DIR / 'dump_from_simulation_new_1_20220610_14_52_30.csv'):
        """載入Meta Learning資料"""
        print("🔄 載入Meta Learning資料...")

        try:
            df = pd.read_csv(file_path)

            # 提取座標和相關資訊
            data = {
                'timestamp': df['timestamp'],
                'x_coord': df['FH.6000.[NNS] - Natural Navigation Signals.X-coordinate'],
                'y_coord': df['FH.6000.[NNS] - Natural Navigation Signals.Y-coordinate'],
                'heading': df['FH.6000.[NNS] - Natural Navigation Signals.Heading'],
                'speed': df['FH.6000.[NNS] - Natural Navigation Signals.Speed'],
                'power': df['FH.6000.[ENC] - Energy Signals.Momentary power consumption'],
                'current': df['FH.6000.[ENC] - Energy Signals.Momentary current consuption']
            }

            meta_df = pd.DataFrame(data)
            meta_df = meta_df.dropna()

            print(f"✅ 成功載入Meta Learning資料: {len(meta_df)} 筆記錄")
            return meta_df

        except Exception as e:
            print(f"❌ Meta Learning資料載入失敗: {e}")
            return None

    def load_unseen_route_data(self, file_path=RAW_DATA_DIR / 'out.csv'):
        """載入Unseen Route資料"""
        print("🔄 載入Unseen Route資料...")

        try:
            df = pd.read_csv(file_path, header=None)

            # 設定欄位名稱
            df.columns = ['timestamp', 'x_coord', 'y_coord'] + [f'feature_{i}' for i in range(3, df.shape[1])]

            # 處理數據類型
            df['x_coord'] = pd.to_numeric(df['x_coord'], errors='coerce')
            df['y_coord'] = pd.to_numeric(df['y_coord'], errors='coerce')

            # 計算運動特徵
            df['delta_t'] = 1.0  # 假設固定時間間隔
            df['velocity_x'] = df['x_coord'].diff() / df['delta_t']
            df['velocity_y'] = df['y_coord'].diff() / df['delta_t']
            df['speed'] = np.sqrt(df['velocity_x']**2 + df['velocity_y']**2)
            df['heading'] = np.arctan2(df['velocity_y'], df['velocity_x'])

            df = df.fillna(0)

            print(f"✅ 成功載入Unseen Route資料: {len(df)} 筆記錄")
            return df

        except Exception as e:
            print(f"❌ Unseen Route資料載入失敗: {e}")
            return None

    def plot_trajectory_overview(self, meta_df=None, unseen_df=None):
        """繪製軌跡概覽圖"""
        print("📊 生成軌跡概覽圖...")

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Meta Learning軌跡
        if meta_df is not None:
            ax1 = axes[0, 0]
            scatter = ax1.scatter(meta_df['x_coord'], meta_df['y_coord'],
                                c=meta_df['speed'], cmap='viridis',
                                alpha=0.6, s=10)
            ax1.plot(meta_df['x_coord'], meta_df['y_coord'], 'gray', alpha=0.3, linewidth=0.5)
            ax1.scatter(meta_df['x_coord'].iloc[0], meta_df['y_coord'].iloc[0],
                       c='green', s=100, marker='o', label='起點')
            ax1.scatter(meta_df['x_coord'].iloc[-1], meta_df['y_coord'].iloc[-1],
                       c='red', s=100, marker='s', label='終點')
            ax1.set_title('Meta Learning AGV軌跡 (按速度著色)')
            ax1.set_xlabel('X座標')
            ax1.set_ylabel('Y座標')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.axis('equal')
            plt.colorbar(scatter, ax=ax1, label='速度')

        # Unseen Route軌跡
        if unseen_df is not None:
            ax2 = axes[0, 1]
            scatter2 = ax2.scatter(unseen_df['x_coord'], unseen_df['y_coord'],
                                 c=unseen_df['speed'], cmap='plasma',
                                 alpha=0.6, s=10)
            ax2.plot(unseen_df['x_coord'], unseen_df['y_coord'], 'gray', alpha=0.3, linewidth=0.5)
            ax2.scatter(unseen_df['x_coord'].iloc[0], unseen_df['y_coord'].iloc[0],
                       c='green', s=100, marker='o', label='起點')
            ax2.scatter(unseen_df['x_coord'].iloc[-1], unseen_df['y_coord'].iloc[-1],
                       c='red', s=100, marker='s', label='終點')
            ax2.set_title('Unseen Route AGV軌跡 (按速度著色)')
            ax2.set_xlabel('X座標')
            ax2.set_ylabel('Y座標')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.axis('equal')
            plt.colorbar(scatter2, ax=ax2, label='速度')

        # 速度比較
        ax3 = axes[1, 0]
        if meta_df is not None:
            ax3.plot(meta_df['speed'][:1000], label='Meta Learning', alpha=0.7)
        if unseen_df is not None:
            ax3.plot(unseen_df['speed'][:1000], label='Unseen Route', alpha=0.7)
        ax3.set_title('AGV速度變化比較')
        ax3.set_xlabel('時間步')
        ax3.set_ylabel('速度')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 軌跡統計對比
        ax4 = axes[1, 1]
        stats_data = []
        labels = []

        if meta_df is not None:
            meta_stats = [
                meta_df['speed'].mean(),
                meta_df['speed'].std(),
                np.sqrt((meta_df['x_coord'].diff()**2 + meta_df['y_coord'].diff()**2)).sum()
            ]
            stats_data.append(meta_stats)
            labels.append('Meta Learning')

        if unseen_df is not None:
            unseen_stats = [
                unseen_df['speed'].mean(),
                unseen_df['speed'].std(),
                np.sqrt((unseen_df['x_coord'].diff()**2 + unseen_df['y_coord'].diff()**2)).sum()
            ]
            stats_data.append(unseen_stats)
            labels.append('Unseen Route')

        if stats_data:
            x = np.arange(3)
            width = 0.35
            stat_labels = ['平均速度', '速度標準差', '總行進距離']

            for i, (stats, label) in enumerate(zip(stats_data, labels)):
                ax4.bar(x + i*width, stats, width, label=label, alpha=0.7)

            ax4.set_title('軌跡統計對比')
            ax4.set_xlabel('統計指標')
            ax4.set_ylabel('數值')
            ax4.set_xticks(x + width/2)
            ax4.set_xticklabels(stat_labels)
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(FIGURE_DIR / 'agv_trajectory_overview.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_detailed_analysis(self, df, title="AGV軌跡詳細分析"):
        """繪製詳細的軌跡分析圖"""
        print(f"📊 生成{title}...")

        fig, axes = plt.subplots(3, 3, figsize=(18, 15))

        # 1. 軌跡圖（按時間著色）
        ax1 = axes[0, 0]
        time_colors = np.arange(len(df))
        scatter = ax1.scatter(df['x_coord'], df['y_coord'], c=time_colors,
                            cmap='viridis', alpha=0.6, s=8)
        ax1.plot(df['x_coord'], df['y_coord'], 'gray', alpha=0.3, linewidth=0.5)
        ax1.set_title('軌跡 (按時間著色)')
        ax1.set_xlabel('X座標')
        ax1.set_ylabel('Y座標')
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')
        plt.colorbar(scatter, ax=ax1, label='時間')

        # 2. 速度熱力圖
        ax2 = axes[0, 1]
        scatter2 = ax2.scatter(df['x_coord'], df['y_coord'], c=df['speed'],
                             cmap='hot', alpha=0.7, s=8)
        ax2.set_title('速度熱力圖')
        ax2.set_xlabel('X座標')
        ax2.set_ylabel('Y座標')
        ax2.grid(True, alpha=0.3)
        ax2.axis('equal')
        plt.colorbar(scatter2, ax=ax2, label='速度')

        # 3. 航向變化
        ax3 = axes[0, 2]
        ax3.plot(df['heading'], alpha=0.7)
        ax3.set_title('航向變化')
        ax3.set_xlabel('時間步')
        ax3.set_ylabel('航向 (弧度)')
        ax3.grid(True, alpha=0.3)

        # 4. 速度分佈
        ax4 = axes[1, 0]
        ax4.hist(df['speed'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax4.set_title('速度分佈')
        ax4.set_xlabel('速度')
        ax4.set_ylabel('頻率')
        ax4.grid(True, alpha=0.3)

        # 5. X座標時間序列
        ax5 = axes[1, 1]
        ax5.plot(df['x_coord'], alpha=0.7, color='blue')
        ax5.set_title('X座標時間序列')
        ax5.set_xlabel('時間步')
        ax5.set_ylabel('X座標')
        ax5.grid(True, alpha=0.3)

        # 6. Y座標時間序列
        ax6 = axes[1, 2]
        ax6.plot(df['y_coord'], alpha=0.7, color='red')
        ax6.set_title('Y座標時間序列')
        ax6.set_xlabel('時間步')
        ax6.set_ylabel('Y座標')
        ax6.grid(True, alpha=0.3)

        # 7. 速度vs加速度
        if 'speed' in df.columns:
            acceleration = df['speed'].diff()
            ax7 = axes[2, 0]
            ax7.scatter(df['speed'][1:], acceleration[1:], alpha=0.5)
            ax7.set_title('速度 vs 加速度')
            ax7.set_xlabel('速度')
            ax7.set_ylabel('加速度')
            ax7.grid(True, alpha=0.3)

        # 8. 軌跡曲率分析
        ax8 = axes[2, 1]
        dx = df['x_coord'].diff()
        dy = df['y_coord'].diff()
        d2x = dx.diff()
        d2y = dy.diff()
        curvature = np.abs(dx * d2y - dy * d2x) / (dx**2 + dy**2)**(3/2)
        curvature = curvature.fillna(0)
        ax8.plot(curvature[:1000], alpha=0.7)  # 只顯示前1000個點
        ax8.set_title('軌跡曲率')
        ax8.set_xlabel('時間步')
        ax8.set_ylabel('曲率')
        ax8.grid(True, alpha=0.3)

        # 9. 運動模式分析
        ax9 = axes[2, 2]
        # 簡單的運動狀態分類
        speed_threshold = df['speed'].quantile(0.3)
        motion_states = np.where(df['speed'] < speed_threshold, '停止/慢速', '正常行駛')
        unique_states, counts = np.unique(motion_states, return_counts=True)
        ax9.pie(counts, labels=unique_states, autopct='%1.1f%%', startangle=90)
        ax9.set_title('運動狀態分佈')

        plt.tight_layout()
        filename = FIGURE_DIR / f'{title.replace(" ", "_").lower()}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()

    def create_trajectory_animation(self, df, title="AGV軌跡動畫", save_gif=False):
        """創建軌跡動畫"""
        print(f"🎬 創建{title}...")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # 設定軌跡圖
        ax1.set_xlim(df['x_coord'].min() - 1, df['x_coord'].max() + 1)
        ax1.set_ylim(df['y_coord'].min() - 1, df['y_coord'].max() + 1)
        ax1.set_title(f'{title} - 軌跡')
        ax1.set_xlabel('X座標')
        ax1.set_ylabel('Y座標')
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')

        # 設定速度圖
        ax2.set_xlim(0, len(df))
        ax2.set_ylim(0, df['speed'].max() * 1.1)
        ax2.set_title(f'{title} - 速度')
        ax2.set_xlabel('時間步')
        ax2.set_ylabel('速度')
        ax2.grid(True, alpha=0.3)

        # 初始化動畫元素
        line1, = ax1.plot([], [], 'b-', alpha=0.7, linewidth=2)
        point1, = ax1.plot([], [], 'ro', markersize=8)
        line2, = ax2.plot([], [], 'g-', linewidth=2)

        def animate(frame):
            # 更新軌跡
            x_data = df['x_coord'].iloc[:frame+1]
            y_data = df['y_coord'].iloc[:frame+1]
            line1.set_data(x_data, y_data)

            # 更新當前位置
            if frame < len(df):
                point1.set_data([df['x_coord'].iloc[frame]], [df['y_coord'].iloc[frame]])

            # 更新速度圖
            speed_data = df['speed'].iloc[:frame+1]
            time_data = range(frame+1)
            line2.set_data(time_data, speed_data)

            return line1, point1, line2

        # 創建動畫
        anim = FuncAnimation(fig, animate, frames=min(len(df), 500),
                           interval=50, blit=True, repeat=True)

        if save_gif:
            try:
                animation_path = FIGURE_DIR / f'{title.replace(" ", "_").lower()}.gif'
                anim.save(animation_path, writer='pillow', fps=20)
                print(f"✅ 動畫已保存為 {animation_path}")
            except Exception as e:
                print(f"⚠️ 保存動畫失敗: {e}")

        plt.show()
        return anim

    def compare_datasets(self, meta_df, unseen_df):
        """比較兩個資料集"""
        print("📊 比較Meta Learning和Unseen Route資料集...")

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 軌跡重疊圖
        ax1 = axes[0, 0]
        ax1.plot(meta_df['x_coord'], meta_df['y_coord'], 'b-', alpha=0.6,
                linewidth=2, label='Meta Learning')
        ax1.plot(unseen_df['x_coord'], unseen_df['y_coord'], 'r-', alpha=0.6,
                linewidth=2, label='Unseen Route')
        ax1.set_title('軌跡重疊比較')
        ax1.set_xlabel('X座標')
        ax1.set_ylabel('Y座標')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')

        # 速度比較
        ax2 = axes[0, 1]
        ax2.hist(meta_df['speed'], bins=30, alpha=0.6, label='Meta Learning', color='blue')
        ax2.hist(unseen_df['speed'], bins=30, alpha=0.6, label='Unseen Route', color='red')
        ax2.set_title('速度分佈比較')
        ax2.set_xlabel('速度')
        ax2.set_ylabel('頻率')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 航向比較
        ax3 = axes[0, 2]
        ax3.hist(meta_df['heading'], bins=30, alpha=0.6, label='Meta Learning', color='blue')
        ax3.hist(unseen_df['heading'], bins=30, alpha=0.6, label='Unseen Route', color='red')
        ax3.set_title('航向分佈比較')
        ax3.set_xlabel('航向 (弧度)')
        ax3.set_ylabel('頻率')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 座標範圍比較
        ax4 = axes[1, 0]
        datasets = ['Meta Learning', 'Unseen Route']
        x_ranges = [meta_df['x_coord'].max() - meta_df['x_coord'].min(),
                   unseen_df['x_coord'].max() - unseen_df['x_coord'].min()]
        y_ranges = [meta_df['y_coord'].max() - meta_df['y_coord'].min(),
                   unseen_df['y_coord'].max() - unseen_df['y_coord'].min()]

        x = np.arange(len(datasets))
        width = 0.35
        ax4.bar(x - width/2, x_ranges, width, label='X範圍', alpha=0.7)
        ax4.bar(x + width/2, y_ranges, width, label='Y範圍', alpha=0.7)
        ax4.set_title('座標範圍比較')
        ax4.set_xlabel('資料集')
        ax4.set_ylabel('座標範圍')
        ax4.set_xticks(x)
        ax4.set_xticklabels(datasets)
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 統計總結
        ax5 = axes[1, 1]
        stats_table = [
            ['項目', 'Meta Learning', 'Unseen Route'],
            ['資料點數', f'{len(meta_df)}', f'{len(unseen_df)}'],
            ['平均速度', f'{meta_df["speed"].mean():.3f}', f'{unseen_df["speed"].mean():.3f}'],
            ['最大速度', f'{meta_df["speed"].max():.3f}', f'{unseen_df["speed"].max():.3f}'],
            ['X範圍', f'{meta_df["x_coord"].min():.1f}~{meta_df["x_coord"].max():.1f}',
             f'{unseen_df["x_coord"].min():.1f}~{unseen_df["x_coord"].max():.1f}'],
            ['Y範圍', f'{meta_df["y_coord"].min():.1f}~{meta_df["y_coord"].max():.1f}',
             f'{unseen_df["y_coord"].min():.1f}~{unseen_df["y_coord"].max():.1f}']
        ]

        ax5.axis('tight')
        ax5.axis('off')
        table = ax5.table(cellText=stats_table[1:], colLabels=stats_table[0],
                         cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        ax5.set_title('統計總結', pad=20)

        # 移動模式比較
        ax6 = axes[1, 2]
        # 計算運動複雜度（基於方向變化）
        meta_direction_change = np.abs(np.diff(meta_df['heading'])).mean()
        unseen_direction_change = np.abs(np.diff(unseen_df['heading'])).mean()

        complexity_data = [meta_direction_change, unseen_direction_change]
        ax6.bar(datasets, complexity_data, alpha=0.7, color=['blue', 'red'])
        ax6.set_title('運動複雜度比較')
        ax6.set_xlabel('資料集')
        ax6.set_ylabel('平均方向變化 (弧度)')
        ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(FIGURE_DIR / 'dataset_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_all(self):
        """執行完整的視覺化流程"""
        print("🚀 開始AGV軌跡視覺化...")

        # 載入資料
        meta_df = self.load_meta_learning_data()
        unseen_df = self.load_unseen_route_data()

        if meta_df is None and unseen_df is None:
            print("❌ 無法載入任何資料集")
            return

        # 1. 軌跡概覽
        self.plot_trajectory_overview(meta_df, unseen_df)

        # 2. 詳細分析
        if meta_df is not None:
            self.plot_detailed_analysis(meta_df, "Meta Learning AGV軌跡詳細分析")

        if unseen_df is not None:
            self.plot_detailed_analysis(unseen_df, "Unseen Route AGV軌跡詳細分析")

        # 3. 資料集比較
        if meta_df is not None and unseen_df is not None:
            self.compare_datasets(meta_df, unseen_df)

        # 4. 創建動畫（可選）
        create_animation = input("是否創建軌跡動畫？(y/N): ").lower() == 'y'
        if create_animation:
            if meta_df is not None:
                self.create_trajectory_animation(meta_df, "Meta Learning AGV軌跡動畫")
            if unseen_df is not None:
                self.create_trajectory_animation(unseen_df, "Unseen Route AGV軌跡動畫")

        print("✅ AGV軌跡視覺化完成！")
        print("📁 生成的圖片檔案:")
        print(f"   - {FIGURE_DIR / 'agv_trajectory_overview.png'}")
        print(f"   - {FIGURE_DIR / 'meta_learning_agv軌跡詳細分析.png'} (如果有Meta Learning資料)")
        print(f"   - {FIGURE_DIR / 'unseen_route_agv軌跡詳細分析.png'} (如果有Unseen Route資料)")
        print(f"   - {FIGURE_DIR / 'dataset_comparison.png'} (如果兩個資料集都存在)")

def plot_client_routes():
    """Plot the three source-client routes and save the figure."""
    client_files = [
        RAW_DATA_DIR / 'client1.csv',
        RAW_DATA_DIR / 'client2.csv',
        RAW_DATA_DIR / 'client3.csv',
    ]
    colors = ['r', 'g', 'b']
    labels = ['Client 1', 'Client 2', 'Client 3']

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for idx, (file_path, color, label) in enumerate(zip(client_files, colors, labels)):
        df = pd.read_csv(file_path, header=None)
        x = df.iloc[:, 1]
        y = df.iloc[:, 2]
        axes[idx].plot(x, y, color=color)
        axes[idx].set_title(label)
        axes[idx].set_xlabel('X座標')
        axes[idx].set_ylabel('Y座標')
        axes[idx].grid(True)

    plt.tight_layout()
    output_path = FIGURE_DIR / 'client_routes.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved client route plot to {output_path}")

def main():
    import sys
    visualizer = AGVRouteVisualizer()
    if len(sys.argv) > 1:
        file_path = Path(sys.argv[1])
        print(f"[CLI] 只視覺化指定檔案: {file_path}")
        # 嘗試用meta learning格式載入
        meta_df = visualizer.load_meta_learning_data(file_path)
        if meta_df is not None:
            visualizer.plot_detailed_analysis(meta_df, f"{file_path.name}_詳細分析")
            visualizer.create_trajectory_animation(meta_df, f"{file_path.name}_動畫", save_gif=False)
            return
        # 如果meta格式失敗，嘗試用unseen格式
        unseen_df = visualizer.load_unseen_route_data(file_path)
        if unseen_df is not None:
            visualizer.plot_detailed_analysis(unseen_df, f"{file_path.name}_詳細分析")
            visualizer.create_trajectory_animation(unseen_df, f"{file_path.name}_動畫", save_gif=False)
            return
        print("❌ 無法識別資料格式，請確認檔案內容！")
        return
    # 沒有給參數就跑預設全流程
    visualizer.visualize_all()

if __name__ == "__main__":
    main()
