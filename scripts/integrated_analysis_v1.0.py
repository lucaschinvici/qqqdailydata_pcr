"""
腳本名稱: integrated_analysis_v1.0.py
創建時間: 2025-01-19 10:30:00
作者: Lucas Chin
版本: v1.0
目的: 整合 QQQ 價格數據與 Put/Call Ratio 進行綜合市場分析
輸入: QQQ 價格數據和 Put/Call Ratio 數據
輸出: 綜合分析報告、相關性分析和預測信號
依賴: pandas, numpy, matplotlib, scipy, seaborn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_and_merge_data():
    """載入並合併 QQQ 和 Put/Call Ratio 數據"""
    print("載入數據檔案...")
    
    # 載入 QQQ 價格數據
    qqq_df = pd.read_csv('../QQQ Daily Price 2000-2025-06 with Volume.csv')
    qqq_df['Date'] = pd.to_datetime(qqq_df['Date'])
    qqq_df = qqq_df.sort_values('Date')
    
    # 載入 Index Put/Call Ratio
    pc_index = pd.read_csv('../Index PutCall ratio 2000-01-01-2025-05-31.csv')
    pc_index['Date'] = pd.to_datetime(pc_index.iloc[:, 0])
    pc_index['Index_PC_Ratio'] = pd.to_numeric(pc_index.iloc[:, 1], errors='coerce')
    
    # 載入 Security Put/Call Ratio
    pc_security = pd.read_csv('../Security PutCall ratio 2000-2025_full.csv')
    pc_security['Date'] = pd.to_datetime(pc_security.iloc[:, 0])
    pc_security['Security_PC_Ratio'] = pd.to_numeric(pc_security.iloc[:, 1], errors='coerce')
    
    # 合併數據
    merged_df = qqq_df.merge(pc_index[['Date', 'Index_PC_Ratio']], on='Date', how='left')
    merged_df = merged_df.merge(pc_security[['Date', 'Security_PC_Ratio']], on='Date', how='left')
    
    print(f"數據合併完成: {len(merged_df)} 筆記錄")
    return merged_df

def calculate_technical_indicators(df):
    """計算技術指標和交易信號"""
    # 價格相關指標
    df['Returns'] = df['Last Price'].pct_change()
    df['Log_Returns'] = np.log(df['Last Price'] / df['Last Price'].shift(1))
    df['Volatility_20'] = df['Returns'].rolling(window=20).std() * np.sqrt(252)
    
    # 移動平均
    df['SMA_20'] = df['Last Price'].rolling(window=20).mean()
    df['SMA_50'] = df['Last Price'].rolling(window=50).mean()
    df['SMA_200'] = df['Last Price'].rolling(window=200).mean()
    
    # RSI
    delta = df['Last Price'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Put/Call Ratio 移動平均
    df['Index_PC_MA20'] = df['Index_PC_Ratio'].rolling(window=20).mean()
    df['Security_PC_MA20'] = df['Security_PC_Ratio'].rolling(window=20).mean()
    
    # 市場情緒指標
    df['Sentiment_Index'] = np.where(df['Index_PC_Ratio'] > 1.2, 'Extreme Fear',
                                    np.where(df['Index_PC_Ratio'] > 0.9, 'Fear',
                                           np.where(df['Index_PC_Ratio'] > 0.7, 'Neutral',
                                                  np.where(df['Index_PC_Ratio'] > 0.5, 'Greed', 'Extreme Greed'))))
    
    # 交易信號
    df['Price_Signal'] = np.where((df['SMA_20'] > df['SMA_50']) & (df['RSI'] < 70), 'Buy',
                                 np.where((df['SMA_20'] < df['SMA_50']) & (df['RSI'] > 30), 'Sell', 'Hold'))
    
    df['PC_Signal'] = np.where(df['Index_PC_Ratio'] > 1.3, 'Oversold',
                              np.where(df['Index_PC_Ratio'] < 0.5, 'Overbought', 'Neutral'))
    
    return df

def correlation_analysis(df):
    """相關性分析"""
    # 選擇數值欄位進行相關性分析
    numeric_cols = ['Last Price', 'Volume', 'Returns', 'Volatility_20', 
                   'Index_PC_Ratio', 'Security_PC_Ratio', 'RSI']
    
    # 過濾存在的欄位
    available_cols = [col for col in numeric_cols if col in df.columns]
    
    # 計算相關係數矩陣
    corr_matrix = df[available_cols].corr()
    
    # 特別關注 P/C Ratio 與價格、報酬的相關性
    correlations = {}
    if 'Index_PC_Ratio' in df.columns and 'Returns' in df.columns:
        # 當期相關性
        correlations['PC_Returns_Current'] = df['Index_PC_Ratio'].corr(df['Returns'])
        
        # 領先/落後相關性
        for lag in [1, 5, 10, 20]:
            correlations[f'PC_Returns_Lag{lag}'] = df['Index_PC_Ratio'].corr(df['Returns'].shift(-lag))
    
    return corr_matrix, correlations

def generate_trading_signals(df):
    """生成綜合交易信號"""
    signals = []
    
    # 最近的市場狀況
    latest = df.iloc[0]  # 最新數據
    
    signal_report = {
        '日期': latest['Date'].strftime('%Y-%m-%d'),
        '收盤價': f"${latest['Last Price']:.2f}",
        'Index P/C Ratio': f"{latest['Index_PC_Ratio']:.3f}" if pd.notna(latest['Index_PC_Ratio']) else 'N/A',
        'RSI': f"{latest['RSI']:.1f}" if pd.notna(latest['RSI']) else 'N/A',
        '市場情緒': latest['Sentiment_Index'] if pd.notna(latest['Sentiment_Index']) else 'N/A',
        '價格信號': latest['Price_Signal'] if pd.notna(latest['Price_Signal']) else 'N/A',
        'P/C 信號': latest['PC_Signal'] if pd.notna(latest['PC_Signal']) else 'N/A'
    }
    
    # 生成綜合建議
    if latest['PC_Signal'] == 'Oversold' and latest['RSI'] < 30:
        signal_report['綜合建議'] = '強烈買入信號 (極度超賣)'
    elif latest['PC_Signal'] == 'Overbought' and latest['RSI'] > 70:
        signal_report['綜合建議'] = '強烈賣出信號 (極度超買)'
    elif latest['Price_Signal'] == 'Buy':
        signal_report['綜合建議'] = '買入信號'
    elif latest['Price_Signal'] == 'Sell':
        signal_report['綜合建議'] = '賣出信號'
    else:
        signal_report['綜合建議'] = '觀望'
    
    return signal_report

def create_integrated_dashboard(df):
    """創建綜合分析儀表板"""
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
    
    # 1. QQQ 價格與 Put/Call Ratio (雙軸圖)
    ax1 = fig.add_subplot(gs[0, :])
    ax1_twin = ax1.twinx()
    
    ax1.plot(df['Date'], df['Last Price'], label='QQQ Price', color='blue', linewidth=1.5)
    ax1_twin.plot(df['Date'], df['Index_PC_Ratio'], label='Index P/C Ratio', 
                 color='red', alpha=0.7, linewidth=1)
    
    ax1.set_xlabel('Date')
    ax1.set_ylabel('QQQ Price ($)', color='blue')
    ax1_twin.set_ylabel('Put/Call Ratio', color='red')
    ax1.set_title('QQQ 價格 vs Put/Call Ratio')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left')
    ax1_twin.legend(loc='upper right')
    
    # 2. 報酬率分布
    ax2 = fig.add_subplot(gs[1, 0])
    if 'Returns' in df.columns:
        df['Returns'].dropna().hist(bins=50, ax=ax2, alpha=0.7, color='green')
        ax2.axvline(df['Returns'].mean(), color='red', linestyle='--', 
                   label=f"Mean: {df['Returns'].mean()*100:.2f}%")
        ax2.set_title('日報酬率分布')
        ax2.set_xlabel('Daily Return')
        ax2.set_ylabel('Frequency')
        ax2.legend()
    
    # 3. RSI 指標
    ax3 = fig.add_subplot(gs[1, 1])
    if 'RSI' in df.columns:
        ax3.plot(df['Date'], df['RSI'], color='purple', linewidth=1)
        ax3.axhline(y=70, color='red', linestyle='--', alpha=0.5, label='超買線')
        ax3.axhline(y=30, color='green', linestyle='--', alpha=0.5, label='超賣線')
        ax3.set_title('RSI 指標')
        ax3.set_ylabel('RSI')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # 4. 成交量分析
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.bar(df['Date'], df['Volume']/1e6, alpha=0.5, color='gray')
    ax4.set_title('成交量')
    ax4.set_ylabel('Volume (M)')
    ax4.grid(True, alpha=0.3)
    
    # 5. P/C Ratio 分布
    ax5 = fig.add_subplot(gs[2, 0])
    if 'Index_PC_Ratio' in df.columns:
        df['Index_PC_Ratio'].dropna().hist(bins=50, ax=ax5, alpha=0.7, color='orange')
        ax5.axvline(1.0, color='black', linestyle='--', label='Neutral (1.0)')
        ax5.set_title('Index P/C Ratio 分布')
        ax5.set_xlabel('P/C Ratio')
        ax5.legend()
    
    # 6. 滾動相關性
    ax6 = fig.add_subplot(gs[2, 1])
    if 'Returns' in df.columns and 'Index_PC_Ratio' in df.columns:
        rolling_corr = df['Returns'].rolling(window=60).corr(df['Index_PC_Ratio'])
        ax6.plot(df['Date'], rolling_corr, color='brown', linewidth=1)
        ax6.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax6.set_title('60日滾動相關性 (Returns vs P/C)')
        ax6.set_ylabel('Correlation')
        ax6.grid(True, alpha=0.3)
    
    # 7. 波動率
    ax7 = fig.add_subplot(gs[2, 2])
    if 'Volatility_20' in df.columns:
        ax7.plot(df['Date'], df['Volatility_20']*100, color='red', linewidth=1)
        ax7.set_title('20日年化波動率')
        ax7.set_ylabel('Volatility (%)')
        ax7.grid(True, alpha=0.3)
    
    # 8. 市場情緒熱力圖
    ax8 = fig.add_subplot(gs[3, :])
    if 'Sentiment_Index' in df.columns:
        # 創建情緒時間序列熱力圖
        sentiment_map = {'Extreme Fear': 5, 'Fear': 4, 'Neutral': 3, 'Greed': 2, 'Extreme Greed': 1}
        df['Sentiment_Value'] = df['Sentiment_Index'].map(sentiment_map)
        
        # 每月情緒摘要
        df['YearMonth'] = df['Date'].dt.to_period('M')
        monthly_sentiment = df.groupby('YearMonth')['Sentiment_Value'].mean()
        
        # 繪製最近24個月
        recent_months = monthly_sentiment.tail(24)
        im = ax8.imshow([recent_months.values], cmap='RdYlGn', aspect='auto', vmin=1, vmax=5)
        ax8.set_xticks(range(len(recent_months)))
        ax8.set_xticklabels([str(m) for m in recent_months.index], rotation=45, ha='right')
        ax8.set_yticks([])
        ax8.set_title('月度市場情緒熱力圖 (最近24個月)')
        
        # 添加顏色條
        cbar = plt.colorbar(im, ax=ax8, orientation='horizontal', pad=0.1, fraction=0.05)
        cbar.set_ticks([1, 2, 3, 4, 5])
        cbar.set_ticklabels(['極度樂觀', '樂觀', '中性', '恐慌', '極度恐慌'])
    
    plt.suptitle('QQQ & Put/Call Ratio 綜合分析儀表板', fontsize=16, fontweight='bold')
    return fig

def main():
    print("="*60)
    print("QQQ 與 Put/Call Ratio 綜合分析")
    print("="*60)
    
    # 載入並合併數據
    df = load_and_merge_data()
    
    # 計算技術指標
    print("\n計算技術指標...")
    df = calculate_technical_indicators(df)
    
    # 相關性分析
    print("\n進行相關性分析...")
    corr_matrix, correlations = correlation_analysis(df)
    
    print("\n相關性分析結果:")
    print("-"*40)
    for key, value in correlations.items():
        print(f"{key}: {value:.4f}")
    
    # 生成交易信號
    print("\n生成交易信號...")
    signal_report = generate_trading_signals(df)
    
    print("\n最新市場信號:")
    print("-"*40)
    for key, value in signal_report.items():
        print(f"{key}: {value}")
    
    # 創建綜合儀表板
    print("\n創建綜合分析儀表板...")
    fig = create_integrated_dashboard(df)
    fig.savefig('../results/plots/integrated_analysis_dashboard.png', dpi=300, bbox_inches='tight')
    print("儀表板已保存至 results/plots/integrated_analysis_dashboard.png")
    
    # 保存處理後的數據
    df.to_csv('../results/tables/integrated_analysis_data.csv', index=False)
    print("整合數據已保存至 results/tables/integrated_analysis_data.csv")
    
    # 生成綜合報告
    report = []
    report.append("="*60)
    report.append("QQQ & Put/Call Ratio 綜合分析報告")
    report.append("="*60)
    report.append(f"報告生成時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    report.append("【數據概況】")
    report.append(f"數據範圍: {df['Date'].min().strftime('%Y-%m-%d')} 至 {df['Date'].max().strftime('%Y-%m-%d')}")
    report.append(f"總記錄數: {len(df)}")
    report.append(f"QQQ 最新價格: ${df.iloc[0]['Last Price']:.2f}")
    
    if 'Index_PC_Ratio' in df.columns:
        report.append(f"最新 Index P/C Ratio: {df.iloc[0]['Index_PC_Ratio']:.3f}")
    
    report.append("\n【統計摘要】")
    report.append(f"平均日報酬率: {df['Returns'].mean()*100:.4f}%")
    report.append(f"年化報酬率: {df['Returns'].mean()*252*100:.2f}%")
    report.append(f"年化波動率: {df['Returns'].std()*np.sqrt(252)*100:.2f}%")
    report.append(f"夏普比率: {(df['Returns'].mean()*252)/(df['Returns'].std()*np.sqrt(252)):.2f}")
    
    report.append("\n【相關性分析】")
    for key, value in correlations.items():
        report.append(f"{key}: {value:.4f}")
    
    report.append("\n【最新交易信號】")
    for key, value in signal_report.items():
        report.append(f"{key}: {value}")
    
    report.append("\n【風險提示】")
    report.append("1. 歷史數據不代表未來表現")
    report.append("2. Put/Call Ratio 為反向指標，需謹慎解讀")
    report.append("3. 建議結合其他指標進行綜合判斷")
    report.append("4. 投資有風險，決策需謹慎")
    
    report_text = "\n".join(report)
    
    with open('../reports/integrated_analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write(report_text)
    print("\n綜合報告已保存至 reports/integrated_analysis_report.txt")
    
    print("\n" + "="*60)
    print("分析完成！")
    print("="*60)
    
    return df

if __name__ == "__main__":
    df = main()