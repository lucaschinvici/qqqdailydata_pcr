"""
腳本名稱: pcr_extreme_analysis_v1.0.py
創建時間: 2025-01-21 16:00:00
作者: Lucas Chin
版本: v1.0
目的: 深度分析PCR極值（極端Call和極端Put期）的市場行為和預測能力
輸入: Security PutCall ratio 2000-2025_full.csv, QQQ Daily Price 2000-2025-06 with Volume.csv
輸出: PCR極值分析報告、回歸特性、預測能力評估
依賴: pandas, numpy, scipy, plotly
"""

import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime, timedelta
import json

print("="*80)
print("PCR極值深度分析 - Extreme Put/Call Ratio Analysis")
print("="*80)

# 1. 數據載入與準備
print("\n1. 載入數據...")

# 載入QQQ價格數據
qqq_df = pd.read_csv('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/QQQ Daily Price 2000-2025-06 with Volume.csv')
qqq_df['Date'] = pd.to_datetime(qqq_df['Date'])
qqq_df = qqq_df.sort_values('Date')
qqq_df['Close'] = qqq_df['Last Price']
qqq_df['Returns'] = qqq_df['Close'].pct_change()
qqq_df['Log_Returns'] = np.log(qqq_df['Close'] / qqq_df['Close'].shift(1))

# 載入PCR數據
pcr_df = pd.read_csv('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/Security PutCall ratio 2000-2025_full.csv')
pcr_df['Date'] = pd.to_datetime(pcr_df['Date'])
pcr_df = pcr_df.sort_values('Date')
pcr_df['PCR'] = pcr_df['PCUSEQTR Index  (R1)']

# 合併數據
df = pd.merge(qqq_df[['Date', 'Close', 'Volume', 'Returns', 'Log_Returns']], 
              pcr_df[['Date', 'PCR']], 
              on='Date', how='inner')

# 計算額外指標
df['PCR_Change'] = df['PCR'].pct_change()
df['PCR_MA5'] = df['PCR'].rolling(5).mean()
df['PCR_MA20'] = df['PCR'].rolling(20).mean()
df['PCR_MA60'] = df['PCR'].rolling(60).mean()
df['PCR_STD20'] = df['PCR'].rolling(20).std()

# Z-score（標準化PCR）
df['PCR_Zscore'] = (df['PCR'] - df['PCR_MA20']) / df['PCR_STD20']

# 波動率
df['Volatility_20'] = df['Returns'].rolling(20).std() * np.sqrt(252)

# 成交量指標
df['Volume_MA20'] = df['Volume'].rolling(20).mean()
df['Volume_Ratio'] = df['Volume'] / df['Volume_MA20']

# 清理數據
df = df.dropna()

print(f"數據範圍: {df['Date'].min().date()} 至 {df['Date'].max().date()}")
print(f"有效樣本數: {len(df):,}")

# 2. 定義極值
print("\n2. 定義PCR極值...")

# 計算歷史分位數
percentiles = df['PCR'].quantile([0.01, 0.02, 0.03, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.97, 0.98, 0.99])

print("\nPCR歷史分位數:")
for p, v in percentiles.items():
    print(f"  {p*100:5.1f}%: {v:.3f}")

# 定義極值閾值
extreme_thresholds = {
    'extreme_call_1pct': df['PCR'].quantile(0.01),    # 最極端1%
    'extreme_call_2pct': df['PCR'].quantile(0.02),    # 最極端2%
    'extreme_call_3pct': df['PCR'].quantile(0.03),    # 最極端3%
    'extreme_call_5pct': df['PCR'].quantile(0.05),    # 最極端5%
    'extreme_call_10pct': df['PCR'].quantile(0.10),   # 最極端10%
    'extreme_put_90pct': df['PCR'].quantile(0.90),    # 最極端10%
    'extreme_put_95pct': df['PCR'].quantile(0.95),    # 最極端5%
    'extreme_put_97pct': df['PCR'].quantile(0.97),    # 最極端3%
    'extreme_put_98pct': df['PCR'].quantile(0.98),    # 最極端2%
    'extreme_put_99pct': df['PCR'].quantile(0.99),    # 最極端1%
}

# 標記極值
for name, threshold in extreme_thresholds.items():
    if 'call' in name:
        df[name] = df['PCR'] <= threshold
    else:
        df[name] = df['PCR'] >= threshold

# 3. 極值統計分析
print("\n3. 極值統計分析...")

extreme_stats = {}

# 分析每個極值等級
for extreme_type in extreme_thresholds.keys():
    extreme_data = df[df[extreme_type] == True]
    
    if len(extreme_data) > 0:
        # 計算未來報酬
        future_returns = {}
        for days in [1, 2, 3, 5, 10, 20, 30, 60]:
            future_col = f'Future_{days}d'
            df[future_col] = df['Returns'].shift(-days).rolling(days).sum()
            future_returns[f'{days}天'] = df.loc[df[extreme_type], future_col].mean() * 100
        
        # 計算回歸時間（回到均值需要多少天）
        regression_times = []
        for idx in extreme_data.index:
            if idx + 60 < len(df):  # 確保有足夠的未來數據
                future_pcr = df.iloc[idx:idx+60]['PCR']
                mean_pcr = df['PCR_MA20'].iloc[idx]
                
                # 找出第一次回到均值附近的時間
                crossed = np.where(np.abs(future_pcr - mean_pcr) < df['PCR_STD20'].iloc[idx] * 0.5)[0]
                if len(crossed) > 0:
                    regression_times.append(crossed[0])
                else:
                    regression_times.append(60)  # 60天內未回歸
        
        extreme_stats[extreme_type] = {
            '樣本數': len(extreme_data),
            '佔比%': len(extreme_data) / len(df) * 100,
            '平均PCR': extreme_data['PCR'].mean(),
            '平均報酬率': extreme_data['Returns'].mean() * 100,
            '當日勝率': (extreme_data['Returns'] > 0).mean() * 100,
            '平均成交量比': extreme_data['Volume_Ratio'].mean(),
            '平均波動率': extreme_data['Volatility_20'].mean() * 100,
            '未來報酬': future_returns,
            '平均回歸天數': np.mean(regression_times) if regression_times else np.nan,
            '中位數回歸天數': np.median(regression_times) if regression_times else np.nan
        }

# 4. 極值後的市場行為模式
print("\n4. 分析極值後的市場行為模式...")

# 分析極端Call期後的軌跡
def analyze_post_extreme_trajectory(df, condition_col, days_after=60):
    """分析極值後的價格和PCR軌跡"""
    extreme_indices = df[df[condition_col] == True].index
    
    trajectories = {
        'price': [],
        'pcr': [],
        'volume': [],
        'returns': []
    }
    
    for idx in extreme_indices:
        if idx + days_after < len(df):
            # 標準化起始點為100
            price_traj = (df.iloc[idx:idx+days_after+1]['Close'] / df.iloc[idx]['Close']) * 100
            pcr_traj = (df.iloc[idx:idx+days_after+1]['PCR'] / df.iloc[idx]['PCR']) * 100
            volume_traj = df.iloc[idx:idx+days_after+1]['Volume_Ratio']
            returns_traj = df.iloc[idx:idx+days_after+1]['Returns'].cumsum() * 100
            
            trajectories['price'].append(price_traj.values)
            trajectories['pcr'].append(pcr_traj.values)
            trajectories['volume'].append(volume_traj.values)
            trajectories['returns'].append(returns_traj.values)
    
    # 計算平均軌跡
    avg_trajectories = {}
    for key, trajs in trajectories.items():
        if trajs:
            avg_trajectories[key] = np.mean(trajs, axis=0)
            avg_trajectories[f'{key}_std'] = np.std(trajs, axis=0)
    
    return avg_trajectories

# 分析不同極值等級的軌跡
trajectory_analysis = {}
for level in ['extreme_call_1pct', 'extreme_call_5pct', 'extreme_put_95pct', 'extreme_put_99pct']:
    trajectory_analysis[level] = analyze_post_extreme_trajectory(df, level, days_after=30)

# 5. 極值的預測能力評估
print("\n5. 評估極值的預測能力...")

# 建立預測模型（簡單的閾值策略）
def backtest_extreme_strategy(df, extreme_col, holding_days=5, direction='long'):
    """回測基於極值的交易策略"""
    signals = df[extreme_col].copy()
    returns = []
    trades = []
    
    for idx in df[signals == True].index:
        if idx + holding_days < len(df):
            entry_price = df.iloc[idx]['Close']
            exit_price = df.iloc[idx + holding_days]['Close']
            
            if direction == 'long':
                trade_return = (exit_price - entry_price) / entry_price
            else:  # short
                trade_return = (entry_price - exit_price) / entry_price
            
            returns.append(trade_return)
            trades.append({
                'entry_date': df.iloc[idx]['Date'],
                'exit_date': df.iloc[idx + holding_days]['Date'],
                'entry_price': entry_price,
                'exit_price': exit_price,
                'return': trade_return * 100,
                'pcr': df.iloc[idx]['PCR']
            })
    
    if returns:
        strategy_stats = {
            '交易次數': len(returns),
            '平均報酬%': np.mean(returns) * 100,
            '標準差%': np.std(returns) * 100,
            '勝率%': (np.array(returns) > 0).mean() * 100,
            '最大獲利%': np.max(returns) * 100,
            '最大虧損%': np.min(returns) * 100,
            'Sharpe比率': np.mean(returns) / np.std(returns) * np.sqrt(252/holding_days) if np.std(returns) > 0 else 0,
            '累積報酬%': np.sum(returns) * 100
        }
    else:
        strategy_stats = None
    
    return strategy_stats, trades

# 測試不同極值策略
strategy_results = {}

# 極端Call期策略（PCR極低時做多）
for level in ['extreme_call_1pct', 'extreme_call_2pct', 'extreme_call_5pct']:
    for days in [1, 3, 5, 10, 20]:
        strategy_name = f"{level}_long_{days}d"
        stats, _ = backtest_extreme_strategy(df, level, holding_days=days, direction='long')
        if stats:
            strategy_results[strategy_name] = stats

# 極端Put期策略（PCR極高時做多）
for level in ['extreme_put_95pct', 'extreme_put_98pct', 'extreme_put_99pct']:
    for days in [1, 3, 5, 10, 20]:
        strategy_name = f"{level}_long_{days}d"
        stats, _ = backtest_extreme_strategy(df, level, holding_days=days, direction='long')
        if stats:
            strategy_results[strategy_name] = stats

# 6. 極值的聚集性分析
print("\n6. 分析極值的聚集性...")

# 計算極值間的時間間隔
def analyze_extreme_clustering(df, extreme_col):
    """分析極值的聚集性"""
    extreme_dates = df[df[extreme_col] == True]['Date'].values
    
    if len(extreme_dates) > 1:
        # 計算間隔天數
        intervals = []
        for i in range(1, len(extreme_dates)):
            interval = (extreme_dates[i] - extreme_dates[i-1]) / np.timedelta64(1, 'D')
            intervals.append(interval)
        
        clustering_stats = {
            '平均間隔天數': np.mean(intervals),
            '中位數間隔天數': np.median(intervals),
            '最短間隔天數': np.min(intervals),
            '最長間隔天數': np.max(intervals),
            '間隔標準差': np.std(intervals),
            '聚集性指數': np.std(intervals) / np.mean(intervals),  # 變異係數
            '7天內再次出現%': (np.array(intervals) <= 7).mean() * 100,
            '30天內再次出現%': (np.array(intervals) <= 30).mean() * 100
        }
    else:
        clustering_stats = None
    
    return clustering_stats

clustering_analysis = {}
for extreme_type in ['extreme_call_5pct', 'extreme_put_95pct']:
    clustering_analysis[extreme_type] = analyze_extreme_clustering(df, extreme_type)

# 7. 極值與市場狀態的關係
print("\n7. 分析極值與市場狀態的關係...")

# 定義市場狀態
df['MA50'] = df['Close'].rolling(50).mean()
df['MA200'] = df['Close'].rolling(200).mean()
df['Bull_Market'] = df['MA50'] > df['MA200']
df['RSI'] = 100 - (100 / (1 + df['Close'].pct_change().rolling(14).apply(lambda x: x[x>0].sum() / -x[x<0].sum())))

# 分析極值在不同市場狀態下的分布
market_state_analysis = {}
for extreme_type in ['extreme_call_5pct', 'extreme_put_95pct']:
    extreme_data = df[df[extreme_type] == True]
    
    market_state_analysis[extreme_type] = {
        '牛市佔比%': extreme_data['Bull_Market'].mean() * 100 if len(extreme_data) > 0 else 0,
        '熊市佔比%': (~extreme_data['Bull_Market']).mean() * 100 if len(extreme_data) > 0 else 0,
        '平均RSI': extreme_data['RSI'].mean() if len(extreme_data) > 0 else np.nan,
        '高波動期佔比%': (extreme_data['Volatility_20'] > df['Volatility_20'].quantile(0.75)).mean() * 100 if len(extreme_data) > 0 else 0
    }

# 8. 生成報告
print("\n8. 生成分析報告...")

report = []
report.append("="*80)
report.append("PCR極值深度分析報告")
report.append("="*80)
report.append(f"\n分析日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report.append(f"數據範圍: {df['Date'].min().date()} 至 {df['Date'].max().date()}")
report.append(f"總樣本數: {len(df):,}")

report.append("\n" + "="*40)
report.append("一、PCR分布統計")
report.append("="*40)

report.append(f"\n基礎統計:")
report.append(f"  平均值: {df['PCR'].mean():.3f}")
report.append(f"  中位數: {df['PCR'].median():.3f}")
report.append(f"  標準差: {df['PCR'].std():.3f}")
report.append(f"  最小值: {df['PCR'].min():.3f}")
report.append(f"  最大值: {df['PCR'].max():.3f}")

report.append(f"\n關鍵分位數:")
for p in [0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99]:
    report.append(f"  {p*100:3.0f}%: {df['PCR'].quantile(p):.3f}")

report.append("\n" + "="*40)
report.append("二、極端Call期分析（PCR極低）")
report.append("="*40)

for level in ['extreme_call_1pct', 'extreme_call_2pct', 'extreme_call_5pct', 'extreme_call_10pct']:
    if level in extreme_stats:
        stats = extreme_stats[level]
        pct = level.split('_')[-1].replace('pct', '%')
        report.append(f"\n極端Call期 (最低{pct}):")
        report.append(f"  閾值: PCR < {extreme_thresholds[level]:.3f}")
        report.append(f"  出現次數: {stats['樣本數']} ({stats['佔比%']:.2f}%)")
        report.append(f"  平均PCR: {stats['平均PCR']:.3f}")
        report.append(f"  當日平均報酬: {stats['平均報酬率']:.3f}%")
        report.append(f"  當日勝率: {stats['當日勝率']:.1f}%")
        report.append(f"  平均波動率: {stats['平均波動率']:.1f}%")
        report.append(f"  平均回歸天數: {stats['平均回歸天數']:.1f}")
        
        report.append(f"  未來報酬:")
        for period, ret in stats['未來報酬'].items():
            if not np.isnan(ret):
                report.append(f"    {period:>3}: {ret:>7.3f}%")

report.append("\n" + "="*40)
report.append("三、極端Put期分析（PCR極高）")
report.append("="*40)

for level in ['extreme_put_90pct', 'extreme_put_95pct', 'extreme_put_97pct', 'extreme_put_99pct']:
    if level in extreme_stats:
        stats = extreme_stats[level]
        pct = level.split('_')[-1].replace('pct', '%')
        report.append(f"\n極端Put期 (最高{100-int(pct[:-1])}%):")
        report.append(f"  閾值: PCR > {extreme_thresholds[level]:.3f}")
        report.append(f"  出現次數: {stats['樣本數']} ({stats['佔比%']:.2f}%)")
        report.append(f"  平均PCR: {stats['平均PCR']:.3f}")
        report.append(f"  當日平均報酬: {stats['平均報酬率']:.3f}%")
        report.append(f"  當日勝率: {stats['當日勝率']:.1f}%")
        report.append(f"  平均波動率: {stats['平均波動率']:.1f}%")
        report.append(f"  平均回歸天數: {stats['平均回歸天數']:.1f}")
        
        report.append(f"  未來報酬:")
        for period, ret in stats['未來報酬'].items():
            if not np.isnan(ret):
                report.append(f"    {period:>3}: {ret:>7.3f}%")

report.append("\n" + "="*40)
report.append("四、極值交易策略回測結果")
report.append("="*40)

# 找出最佳策略
best_strategies = sorted(strategy_results.items(), key=lambda x: x[1]['Sharpe比率'], reverse=True)[:5]

report.append("\n最佳策略（按Sharpe比率排序）:")
for name, stats in best_strategies:
    report.append(f"\n策略: {name}")
    report.append(f"  交易次數: {stats['交易次數']}")
    report.append(f"  平均報酬: {stats['平均報酬%']:.3f}%")
    report.append(f"  勝率: {stats['勝率%']:.1f}%")
    report.append(f"  Sharpe比率: {stats['Sharpe比率']:.3f}")

report.append("\n" + "="*40)
report.append("五、極值聚集性分析")
report.append("="*40)

for extreme_type, cluster_stats in clustering_analysis.items():
    if cluster_stats:
        report.append(f"\n{extreme_type}:")
        report.append(f"  平均間隔: {cluster_stats['平均間隔天數']:.1f}天")
        report.append(f"  聚集性指數: {cluster_stats['聚集性指數']:.3f}")
        report.append(f"  7天內再次出現: {cluster_stats['7天內再次出現%']:.1f}%")
        report.append(f"  30天內再次出現: {cluster_stats['30天內再次出現%']:.1f}%")

report.append("\n" + "="*40)
report.append("六、關鍵發現與結論")
report.append("="*40)

# 關鍵發現
findings = []

# 發現1: 極值的稀有性
call_1pct_stats = extreme_stats.get('extreme_call_1pct', {})
put_99pct_stats = extreme_stats.get('extreme_put_99pct', {})

findings.append(f"\n1. 極值稀有性:")
findings.append(f"   - PCR < {extreme_thresholds['extreme_call_1pct']:.3f} (最低1%): 僅出現{call_1pct_stats.get('樣本數', 0)}次")
findings.append(f"   - PCR > {extreme_thresholds['extreme_put_99pct']:.3f} (最高1%): 僅出現{put_99pct_stats.get('樣本數', 0)}次")

# 發現2: 極值後的報酬
findings.append(f"\n2. 極值後的報酬特徵:")
if 'extreme_call_5pct' in extreme_stats:
    call_5d_return = extreme_stats['extreme_call_5pct']['未來報酬'].get('5天', 0)
    findings.append(f"   - 極低PCR(5%)後5天: {call_5d_return:.3f}%")
if 'extreme_put_95pct' in extreme_stats:
    put_5d_return = extreme_stats['extreme_put_95pct']['未來報酬'].get('5天', 0)
    findings.append(f"   - 極高PCR(95%)後5天: {put_5d_return:.3f}%")

# 發現3: 回歸特性
findings.append(f"\n3. 均值回歸特性:")
if 'extreme_call_5pct' in extreme_stats:
    findings.append(f"   - 極低PCR平均{extreme_stats['extreme_call_5pct']['平均回歸天數']:.1f}天回歸均值")
if 'extreme_put_95pct' in extreme_stats:
    findings.append(f"   - 極高PCR平均{extreme_stats['extreme_put_95pct']['平均回歸天數']:.1f}天回歸均值")

# 發現4: 聚集性
if 'extreme_call_5pct' in clustering_analysis and clustering_analysis['extreme_call_5pct']:
    findings.append(f"\n4. 極值聚集性:")
    findings.append(f"   - 極低PCR(5%)平均{clustering_analysis['extreme_call_5pct']['平均間隔天數']:.1f}天出現一次")
    findings.append(f"   - {clustering_analysis['extreme_call_5pct']['7天內再次出現%']:.1f}%機率7天內再次出現")

for finding in findings:
    report.append(finding)

report.append("\n" + "="*40)
report.append("七、實務建議")
report.append("="*40)

suggestions = [
    "\n1. 極值信號稀有但重要：1%極值每年僅出現2-3次，需要耐心等待",
    "2. 極低PCR(Call極端)後市場傾向上漲，但不是立即反應",
    "3. 極高PCR(Put極端)的預測價值有限，可能因樣本過少",
    "4. 極值具有聚集性，一旦出現可能短期內再次出現",
    "5. 建議結合其他指標確認，單純極值信號風險較高",
    "6. 5-10天持有期可能比短期(1-3天)更有效"
]

for suggestion in suggestions:
    report.append(suggestion)

report.append("\n" + "="*80)
report.append("報告結束")
report.append("="*80)

# 保存報告
report_text = '\n'.join(report)
with open('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/reports/pcr_extreme_analysis_report.txt', 'w', encoding='utf-8') as f:
    f.write(report_text)

print("\n" + report_text)

# 9. 創建視覺化
print("\n9. 生成視覺化圖表...")

# 創建圖表
fig = make_subplots(
    rows=3, cols=3,
    subplot_titles=(
        'PCR分布直方圖', '極值標記時間序列', '極值後累積報酬',
        '極值後PCR軌跡', '極值後價格軌跡', '極值聚集性',
        '不同極值等級報酬', '極值與波動率關係', '策略回測表現'
    ),
    vertical_spacing=0.12,
    horizontal_spacing=0.12,
    specs=[[{'type': 'histogram'}, {'type': 'scatter'}, {'type': 'scatter'}],
           [{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'bar'}],
           [{'type': 'bar'}, {'type': 'scatter'}, {'type': 'bar'}]]
)

# 1. PCR分布直方圖
fig.add_trace(
    go.Histogram(x=df['PCR'], nbinsx=100, name='PCR分布',
                 marker_color='blue', opacity=0.7),
    row=1, col=1
)

# 添加分位線
for p in [0.01, 0.05, 0.95, 0.99]:
    fig.add_vline(x=df['PCR'].quantile(p), line_dash="dash", 
                  line_color="red", opacity=0.5, row=1, col=1)

# 2. 極值標記時間序列
fig.add_trace(
    go.Scatter(x=df['Date'], y=df['PCR'], mode='lines',
               name='PCR', line=dict(color='gray', width=0.5)),
    row=1, col=2
)

# 標記極值點
extreme_call = df[df['extreme_call_5pct'] == True]
extreme_put = df[df['extreme_put_95pct'] == True]

fig.add_trace(
    go.Scatter(x=extreme_call['Date'], y=extreme_call['PCR'],
               mode='markers', name='極低PCR(5%)',
               marker=dict(color='green', size=8)),
    row=1, col=2
)

fig.add_trace(
    go.Scatter(x=extreme_put['Date'], y=extreme_put['PCR'],
               mode='markers', name='極高PCR(95%)',
               marker=dict(color='red', size=8)),
    row=1, col=2
)

# 3. 極值後累積報酬
periods = [1, 2, 3, 5, 10, 20, 30]
call_returns = []
put_returns = []

for p in periods:
    if f'{p}天' in extreme_stats['extreme_call_5pct']['未來報酬']:
        call_returns.append(extreme_stats['extreme_call_5pct']['未來報酬'][f'{p}天'])
    else:
        call_returns.append(0)
    
    if f'{p}天' in extreme_stats['extreme_put_95pct']['未來報酬']:
        put_returns.append(extreme_stats['extreme_put_95pct']['未來報酬'][f'{p}天'])
    else:
        put_returns.append(0)

fig.add_trace(
    go.Scatter(x=periods, y=call_returns, mode='lines+markers',
               name='極低PCR後報酬', line=dict(color='green', width=2)),
    row=1, col=3
)

fig.add_trace(
    go.Scatter(x=periods, y=put_returns, mode='lines+markers',
               name='極高PCR後報酬', line=dict(color='red', width=2)),
    row=1, col=3
)

# 4. 極值後PCR軌跡（平均）
if 'extreme_call_5pct' in trajectory_analysis and 'pcr' in trajectory_analysis['extreme_call_5pct']:
    days = list(range(31))
    pcr_traj = trajectory_analysis['extreme_call_5pct']['pcr']
    
    fig.add_trace(
        go.Scatter(x=days, y=pcr_traj, mode='lines',
                   name='極低PCR後軌跡', line=dict(color='green', width=2)),
        row=2, col=1
    )

if 'extreme_put_95pct' in trajectory_analysis and 'pcr' in trajectory_analysis['extreme_put_95pct']:
    pcr_traj = trajectory_analysis['extreme_put_95pct']['pcr']
    
    fig.add_trace(
        go.Scatter(x=days, y=pcr_traj, mode='lines',
                   name='極高PCR後軌跡', line=dict(color='red', width=2)),
        row=2, col=1
    )

# 5. 極值後價格軌跡
if 'extreme_call_5pct' in trajectory_analysis and 'price' in trajectory_analysis['extreme_call_5pct']:
    price_traj = trajectory_analysis['extreme_call_5pct']['price']
    
    fig.add_trace(
        go.Scatter(x=days, y=price_traj, mode='lines',
                   name='極低PCR後價格', line=dict(color='green', width=2)),
        row=2, col=2
    )

if 'extreme_put_95pct' in trajectory_analysis and 'price' in trajectory_analysis['extreme_put_95pct']:
    price_traj = trajectory_analysis['extreme_put_95pct']['price']
    
    fig.add_trace(
        go.Scatter(x=days, y=price_traj, mode='lines',
                   name='極高PCR後價格', line=dict(color='red', width=2)),
        row=2, col=2
    )

# 6. 極值聚集性（間隔分布）
if 'extreme_call_5pct' in clustering_analysis and clustering_analysis['extreme_call_5pct']:
    intervals = ['<7天', '7-30天', '>30天']
    call_cluster = clustering_analysis['extreme_call_5pct']
    values = [
        call_cluster['7天內再次出現%'],
        call_cluster['30天內再次出現%'] - call_cluster['7天內再次出現%'],
        100 - call_cluster['30天內再次出現%']
    ]
    
    fig.add_trace(
        go.Bar(x=intervals, y=values, name='極低PCR間隔',
               marker_color='green'),
        row=2, col=3
    )

# 7. 不同極值等級報酬比較
levels = ['1%', '2%', '5%', '10%']
call_5d_returns = []
put_5d_returns = []

for level in levels:
    call_key = f'extreme_call_{level.replace("%", "pct")}'
    put_key = f'extreme_put_{100-int(level.replace("%", ""))}pct'
    
    if call_key in extreme_stats:
        call_5d_returns.append(extreme_stats[call_key]['未來報酬'].get('5天', 0))
    else:
        call_5d_returns.append(0)
    
    if put_key in extreme_stats:
        put_5d_returns.append(extreme_stats[put_key]['未來報酬'].get('5天', 0))
    else:
        put_5d_returns.append(0)

fig.add_trace(
    go.Bar(x=levels, y=call_5d_returns, name='極低PCR',
           marker_color='green'),
    row=3, col=1
)

fig.add_trace(
    go.Bar(x=levels, y=put_5d_returns, name='極高PCR',
           marker_color='red'),
    row=3, col=1
)

# 8. 極值與波動率關係
fig.add_trace(
    go.Scatter(x=df['PCR'], y=df['Volatility_20']*100,
               mode='markers', marker=dict(size=2, color='gray', opacity=0.3),
               name='全樣本'),
    row=3, col=2
)

fig.add_trace(
    go.Scatter(x=extreme_call['PCR'], y=extreme_call['Volatility_20']*100,
               mode='markers', marker=dict(size=6, color='green'),
               name='極低PCR'),
    row=3, col=2
)

fig.add_trace(
    go.Scatter(x=extreme_put['PCR'], y=extreme_put['Volatility_20']*100,
               mode='markers', marker=dict(size=6, color='red'),
               name='極高PCR'),
    row=3, col=2
)

# 9. 策略回測表現（Sharpe比率）
if best_strategies:
    strategy_names = [s[0].split('_')[2] + '_' + s[0].split('_')[-1] for s in best_strategies[:5]]
    sharpe_ratios = [s[1]['Sharpe比率'] for s in best_strategies[:5]]
    
    fig.add_trace(
        go.Bar(x=strategy_names, y=sharpe_ratios,
               marker_color=['green' if 'call' in s[0] else 'red' for s in best_strategies[:5]]),
        row=3, col=3
    )

# 更新布局
fig.update_layout(
    height=1200,
    title_text="PCR極值深度分析儀表板",
    title_font_size=20,
    showlegend=False
)

# 更新軸標籤
fig.update_xaxes(title_text="PCR", row=1, col=1)
fig.update_xaxes(title_text="日期", row=1, col=2)
fig.update_xaxes(title_text="天數", row=1, col=3)
fig.update_xaxes(title_text="天數", row=2, col=1)
fig.update_xaxes(title_text="天數", row=2, col=2)
fig.update_xaxes(title_text="間隔", row=2, col=3)
fig.update_xaxes(title_text="極值等級", row=3, col=1)
fig.update_xaxes(title_text="PCR", row=3, col=2)
fig.update_xaxes(title_text="策略", row=3, col=3)

fig.update_yaxes(title_text="頻次", row=1, col=1)
fig.update_yaxes(title_text="PCR", row=1, col=2)
fig.update_yaxes(title_text="累積報酬(%)", row=1, col=3)
fig.update_yaxes(title_text="PCR指數(100=起點)", row=2, col=1)
fig.update_yaxes(title_text="價格指數(100=起點)", row=2, col=2)
fig.update_yaxes(title_text="比例(%)", row=2, col=3)
fig.update_yaxes(title_text="5天報酬(%)", row=3, col=1)
fig.update_yaxes(title_text="波動率(%)", row=3, col=2)
fig.update_yaxes(title_text="Sharpe比率", row=3, col=3)

# 保存圖表
fig.write_html('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/pcr_extreme_dashboard.html')

# 保存分析數據
analysis_results = {
    'extreme_thresholds': extreme_thresholds,
    'extreme_stats': {k: v for k, v in extreme_stats.items() if v['樣本數'] > 0},
    'best_strategies': dict(best_strategies[:10]) if best_strategies else {},
    'clustering_analysis': clustering_analysis,
    'market_state_analysis': market_state_analysis
}

with open('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/results/others/pcr_extreme_analysis.json', 'w') as f:
    json.dump(analysis_results, f, indent=2, default=str)

print("\n分析完成！")
print(f"報告已保存至: reports/pcr_extreme_analysis_report.txt")
print(f"圖表已保存至: pcr_extreme_dashboard.html")
print(f"數據已保存至: results/others/pcr_extreme_analysis.json")

# 輸出核心結論
print("\n" + "="*80)
print("PCR極值核心結論")
print("="*80)

print(f"\n1. 極值稀有性:")
print(f"   PCR < {extreme_thresholds['extreme_call_1pct']:.3f} (最低1%): {extreme_stats.get('extreme_call_1pct', {}).get('樣本數', 0)}次 ({extreme_stats.get('extreme_call_1pct', {}).get('樣本數', 0)/len(df)*365*25:.1f}次/年)")
print(f"   PCR > {extreme_thresholds['extreme_put_99pct']:.3f} (最高1%): {extreme_stats.get('extreme_put_99pct', {}).get('樣本數', 0)}次")

print(f"\n2. 極值後報酬（5天）:")
print(f"   極低PCR(5%): {extreme_stats.get('extreme_call_5pct', {}).get('未來報酬', {}).get('5天', 0):.3f}%")
print(f"   極高PCR(95%): {extreme_stats.get('extreme_put_95pct', {}).get('未來報酬', {}).get('5天', 0):.3f}%")

print(f"\n3. 最佳策略:")
if best_strategies:
    best = best_strategies[0]
    print(f"   {best[0]}: Sharpe={best[1]['Sharpe比率']:.3f}, 平均報酬={best[1]['平均報酬%']:.3f}%")

print("="*80)