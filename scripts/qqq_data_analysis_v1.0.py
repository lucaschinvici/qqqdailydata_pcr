"""
腳本名稱: qqq_data_analysis_v1.0.py
創建時間: 2025-01-19 10:00:00
作者: Lucas Chin
版本: v1.0
目的: 分析 QQQ ETF 每日價格、成交量和技術指標數據
輸入: QQQ Daily Price CSV 檔案
輸出: 統計分析報告和可視化圖表
依賴: pandas, numpy, matplotlib, seaborn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_qqq_data(filepath):
    """載入 QQQ 每日價格數據"""
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    return df

def calculate_returns(df):
    """計算報酬率指標"""
    df['Daily_Return'] = df['Last Price'].pct_change()
    df['Cumulative_Return'] = (1 + df['Daily_Return']).cumprod() - 1
    df['Volatility_20D'] = df['Daily_Return'].rolling(window=20).std() * np.sqrt(252)
    return df

def calculate_technical_indicators(df):
    """計算技術指標"""
    df['SMA_50'] = df['Last Price'].rolling(window=50).mean()
    df['SMA_200'] = df['Last Price'].rolling(window=200).mean()
    df['Volume_MA_20'] = df['Volume'].rolling(window=20).mean()
    df['Price_Volume_Ratio'] = df['Last Price'] * df['Volume'] / 1e9
    return df

def generate_statistics_report(df):
    """生成統計報告"""
    stats = {
        '起始日期': df['Date'].min().strftime('%Y-%m-%d'),
        '結束日期': df['Date'].max().strftime('%Y-%m-%d'),
        '總交易天數': len(df),
        '起始價格': f"${df.iloc[-1]['Last Price']:.2f}",
        '最新價格': f"${df.iloc[0]['Last Price']:.2f}",
        '最高價格': f"${df['Last Price'].max():.2f}",
        '最低價格': f"${df['Last Price'].min():.2f}",
        '總報酬率': f"{((df.iloc[0]['Last Price'] / df.iloc[-1]['Last Price']) - 1) * 100:.2f}%",
        '平均日報酬率': f"{df['Daily_Return'].mean() * 100:.4f}%",
        '年化報酬率': f"{df['Daily_Return'].mean() * 252 * 100:.2f}%",
        '年化波動率': f"{df['Daily_Return'].std() * np.sqrt(252) * 100:.2f}%",
        '夏普比率': f"{(df['Daily_Return'].mean() * 252) / (df['Daily_Return'].std() * np.sqrt(252)):.2f}",
        '最大單日漲幅': f"{df['Daily_Return'].max() * 100:.2f}%",
        '最大單日跌幅': f"{df['Daily_Return'].min() * 100:.2f}%",
        '平均日成交量': f"{df['Volume'].mean()/1e6:.2f}M",
        '最高日成交量': f"{df['Volume'].max()/1e6:.2f}M",
        '最低日成交量': f"{df['Volume'].min()/1e6:.2f}M"
    }
    return stats

def create_visualizations(df):
    """創建可視化圖表"""
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle('QQQ ETF 數據分析儀表板', fontsize=16, fontweight='bold')
    
    # 1. 價格走勢圖
    ax1 = axes[0, 0]
    ax1.plot(df['Date'], df['Last Price'], label='收盤價', color='blue', linewidth=1)
    if 'SMA_50' in df.columns:
        recent_data = df[df['SMA_50'].notna()]
        ax1.plot(recent_data['Date'], recent_data['SMA_50'], label='50日均線', color='orange', alpha=0.7)
    if 'SMA_200' in df.columns:
        recent_data = df[df['SMA_200'].notna()]
        ax1.plot(recent_data['Date'], recent_data['SMA_200'], label='200日均線', color='red', alpha=0.7)
    ax1.set_title('QQQ 價格走勢')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('價格 (USD)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 成交量分析
    ax2 = axes[0, 1]
    ax2.bar(df['Date'], df['Volume']/1e6, alpha=0.5, color='green')
    if 'Volume_MA_20' in df.columns:
        ax2.plot(df['Date'], df['Volume_MA_20']/1e6, color='red', label='20日均量', linewidth=2)
    ax2.set_title('成交量分析')
    ax2.set_xlabel('日期')
    ax2.set_ylabel('成交量 (百萬股)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 日報酬率分布
    ax3 = axes[1, 0]
    if 'Daily_Return' in df.columns:
        df['Daily_Return'].dropna().hist(bins=50, ax=ax3, alpha=0.7, color='purple')
        ax3.axvline(df['Daily_Return'].mean(), color='red', linestyle='--', label=f"平均值: {df['Daily_Return'].mean()*100:.3f}%")
        ax3.set_title('日報酬率分布')
        ax3.set_xlabel('日報酬率')
        ax3.set_ylabel('頻率')
        ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 累積報酬率
    ax4 = axes[1, 1]
    if 'Cumulative_Return' in df.columns:
        ax4.plot(df['Date'], df['Cumulative_Return'] * 100, color='darkgreen', linewidth=2)
        ax4.set_title('累積報酬率')
        ax4.set_xlabel('日期')
        ax4.set_ylabel('累積報酬率 (%)')
        ax4.grid(True, alpha=0.3)
    
    # 5. 滾動波動率
    ax5 = axes[2, 0]
    if 'Volatility_20D' in df.columns:
        ax5.plot(df['Date'], df['Volatility_20D'] * 100, color='red', linewidth=1.5)
        ax5.set_title('20日滾動波動率')
        ax5.set_xlabel('日期')
        ax5.set_ylabel('年化波動率 (%)')
        ax5.grid(True, alpha=0.3)
    
    # 6. 價量關係
    ax6 = axes[2, 1]
    if 'Price_Volume_Ratio' in df.columns:
        ax6.scatter(df['Volume']/1e6, df['Last Price'], alpha=0.3, s=1)
        ax6.set_title('價量關係散點圖')
        ax6.set_xlabel('成交量 (百萬股)')
        ax6.set_ylabel('價格 (USD)')
        ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def main():
    # 載入數據
    print("載入 QQQ 數據...")
    df = load_qqq_data('../QQQ Daily Price 2000-2025-06 with Volume.csv')
    
    # 計算指標
    print("計算技術指標...")
    df = calculate_returns(df)
    df = calculate_technical_indicators(df)
    
    # 生成統計報告
    print("生成統計報告...")
    stats = generate_statistics_report(df)
    
    # 輸出統計報告
    print("\n" + "="*50)
    print("QQQ ETF 統計分析報告")
    print("="*50)
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # 保存統計報告
    stats_df = pd.DataFrame([stats])
    stats_df.to_csv('../results/tables/qqq_statistics_report.csv', index=False)
    print("\n統計報告已保存至 results/tables/qqq_statistics_report.csv")
    
    # 創建可視化
    print("\n生成可視化圖表...")
    fig = create_visualizations(df)
    fig.savefig('../results/plots/qqq_analysis_dashboard.png', dpi=300, bbox_inches='tight')
    print("圖表已保存至 results/plots/qqq_analysis_dashboard.png")
    
    # 保存處理後的數據
    df.to_csv('../results/tables/qqq_processed_data.csv', index=False)
    print("處理後數據已保存至 results/tables/qqq_processed_data.csv")
    
    return df, stats

if __name__ == "__main__":
    df, stats = main()