"""
腳本名稱: putcall_ratio_analysis_v1.0.py
創建時間: 2025-01-19 10:15:00
作者: Lucas Chin
版本: v1.0
目的: 分析 Put/Call Ratio 數據並識別市場情緒指標
輸入: Put/Call Ratio CSV 檔案
輸出: Put/Call Ratio 分析報告和可視化圖表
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

def load_putcall_data():
    """載入所有 Put/Call Ratio 數據檔案"""
    data_files = {
        'index': '../Index PutCall ratio 2000-01-01-2025-05-31.csv',
        'security': '../Security PutCall ratio 2000-2025_full.csv',
        'early': '../PutCall ratio 2000-2019-05-31.csv',
        'recent': '../PutCall ratio 2019-06-01-2025-05-31.csv'
    }
    
    datasets = {}
    for name, filepath in data_files.items():
        try:
            df = pd.read_csv(filepath)
            print(f"成功載入 {name} 數據: {len(df)} 筆記錄")
            datasets[name] = df
        except Exception as e:
            print(f"無法載入 {name} 數據: {e}")
    
    return datasets

def analyze_putcall_ratio(df, name):
    """分析單個 Put/Call Ratio 數據集"""
    analysis = {}
    
    # 取得數據欄位資訊
    columns = df.columns.tolist()
    analysis['欄位名稱'] = columns
    analysis['記錄數'] = len(df)
    
    # 假設第一欄是日期，第二欄是 Put/Call Ratio
    if len(columns) >= 2:
        # 嘗試解析日期
        try:
            df['Date'] = pd.to_datetime(df.iloc[:, 0])
            df = df.sort_values('Date')
            
            # 假設第二欄是 Put/Call Ratio
            ratio_col = columns[1] if len(columns) > 1 else columns[0]
            
            if ratio_col in df.columns:
                df['Ratio'] = pd.to_numeric(df[ratio_col], errors='coerce')
                
                # 計算統計指標
                analysis['平均 P/C Ratio'] = df['Ratio'].mean()
                analysis['中位數 P/C Ratio'] = df['Ratio'].median()
                analysis['最大 P/C Ratio'] = df['Ratio'].max()
                analysis['最小 P/C Ratio'] = df['Ratio'].min()
                analysis['標準差'] = df['Ratio'].std()
                
                # 計算市場情緒指標
                analysis['極度恐慌 (>1.2)'] = (df['Ratio'] > 1.2).sum()
                analysis['恐慌 (0.9-1.2)'] = ((df['Ratio'] >= 0.9) & (df['Ratio'] <= 1.2)).sum()
                analysis['中性 (0.7-0.9)'] = ((df['Ratio'] >= 0.7) & (df['Ratio'] < 0.9)).sum()
                analysis['樂觀 (0.5-0.7)'] = ((df['Ratio'] >= 0.5) & (df['Ratio'] < 0.7)).sum()
                analysis['極度樂觀 (<0.5)'] = (df['Ratio'] < 0.5).sum()
                
                # 計算移動平均
                df['MA_5'] = df['Ratio'].rolling(window=5).mean()
                df['MA_20'] = df['Ratio'].rolling(window=20).mean()
                df['MA_50'] = df['Ratio'].rolling(window=50).mean()
                
        except Exception as e:
            print(f"日期解析錯誤 ({name}): {e}")
    
    return analysis, df

def create_putcall_visualizations(datasets):
    """創建 Put/Call Ratio 可視化圖表"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Put/Call Ratio 分析儀表板', fontsize=16, fontweight='bold')
    
    plot_idx = 0
    for name, df in datasets.items():
        if plot_idx >= 4:
            break
            
        ax = axes[plot_idx // 2, plot_idx % 2]
        
        try:
            # 嘗試繪製數據
            if 'Date' in df.columns and 'Ratio' in df.columns:
                # 繪製原始數據
                ax.plot(df['Date'], df['Ratio'], label='P/C Ratio', alpha=0.5, linewidth=1)
                
                # 繪製移動平均線
                if 'MA_20' in df.columns:
                    ax.plot(df['Date'], df['MA_20'], label='20日均線', color='red', linewidth=1.5)
                if 'MA_50' in df.columns:
                    ax.plot(df['Date'], df['MA_50'], label='50日均線', color='green', linewidth=1.5)
                
                # 添加參考線
                ax.axhline(y=1.0, color='black', linestyle='--', alpha=0.3, label='中性線 (1.0)')
                ax.axhline(y=0.7, color='blue', linestyle=':', alpha=0.3)
                ax.axhline(y=1.2, color='red', linestyle=':', alpha=0.3)
                
                ax.set_title(f'{name.upper()} Put/Call Ratio')
                ax.set_xlabel('日期')
                ax.set_ylabel('P/C Ratio')
                ax.legend(loc='best', fontsize=8)
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, f'{name}: 數據格式不符', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{name.upper()} Put/Call Ratio')
        except Exception as e:
            ax.text(0.5, 0.5, f'{name}: 繪圖錯誤\n{str(e)[:50]}', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{name.upper()} Put/Call Ratio')
        
        plot_idx += 1
    
    plt.tight_layout()
    return fig

def generate_putcall_report(analyses):
    """生成 Put/Call Ratio 綜合報告"""
    report = []
    report.append("="*60)
    report.append("Put/Call Ratio 綜合分析報告")
    report.append("="*60)
    report.append(f"報告生成時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    for name, analysis in analyses.items():
        report.append(f"\n【{name.upper()} 數據集分析】")
        report.append("-"*40)
        
        for key, value in analysis.items():
            if isinstance(value, float):
                report.append(f"{key}: {value:.4f}")
            elif isinstance(value, list):
                report.append(f"{key}: {', '.join(map(str, value[:5]))}...")
            else:
                report.append(f"{key}: {value}")
    
    report.append("\n" + "="*60)
    report.append("市場情緒解讀指南:")
    report.append("- P/C Ratio > 1.2: 極度恐慌 (可能是底部信號)")
    report.append("- P/C Ratio 0.9-1.2: 恐慌情緒")
    report.append("- P/C Ratio 0.7-0.9: 市場中性")
    report.append("- P/C Ratio 0.5-0.7: 樂觀情緒")
    report.append("- P/C Ratio < 0.5: 極度樂觀 (可能是頂部信號)")
    report.append("="*60)
    
    return "\n".join(report)

def main():
    print("開始 Put/Call Ratio 分析...")
    print("-"*50)
    
    # 載入數據
    datasets = load_putcall_data()
    
    # 分析每個數據集
    analyses = {}
    processed_datasets = {}
    
    for name, df in datasets.items():
        print(f"\n分析 {name} 數據集...")
        analysis, processed_df = analyze_putcall_ratio(df, name)
        analyses[name] = analysis
        processed_datasets[name] = processed_df
    
    # 生成報告
    report = generate_putcall_report(analyses)
    print("\n" + report)
    
    # 保存報告
    with open('../reports/putcall_ratio_analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    print("\n報告已保存至 reports/putcall_ratio_analysis_report.txt")
    
    # 創建可視化
    if processed_datasets:
        print("\n生成可視化圖表...")
        fig = create_putcall_visualizations(processed_datasets)
        fig.savefig('../results/plots/putcall_ratio_dashboard.png', dpi=300, bbox_inches='tight')
        print("圖表已保存至 results/plots/putcall_ratio_dashboard.png")
    
    # 保存分析結果到CSV
    summary_df = pd.DataFrame(analyses).T
    summary_df.to_csv('../results/tables/putcall_ratio_summary.csv')
    print("分析摘要已保存至 results/tables/putcall_ratio_summary.csv")
    
    return datasets, analyses

if __name__ == "__main__":
    datasets, analyses = main()