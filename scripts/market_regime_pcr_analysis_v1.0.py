"""
腳本名稱: market_regime_pcr_analysis_v1.0.py
創建時間: 2025-01-21 15:30:00
作者: Lucas Chin
版本: v1.0
目的: 分析不同市場階段（上漲/下跌/盤整）和Call/Put主導期的PCR行為模式
輸入: Security PutCall ratio 2000-2025_full.csv, QQQ Daily Price 2000-2025-06 with Volume.csv
輸出: 市場階段PCR行為分析報告
依賴: pandas, numpy, scipy, plotly
"""

import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime
import json

print("="*80)
print("市場階段PCR行為模式分析")
print("Market Regime & PCR Behavior Pattern Analysis")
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

# 計算PCR變化率
df['PCR_Change'] = df['PCR'].pct_change()
df['PCR_MA20'] = df['PCR'].rolling(20).mean()

print(f"數據範圍: {df['Date'].min().date()} 至 {df['Date'].max().date()}")
print(f"總數據筆數: {len(df)}")

# 2. 定義市場階段
print("\n2. 定義市場階段...")

# 方法1: 基於趨勢的市場階段
df['MA20'] = df['Close'].rolling(20).mean()
df['MA50'] = df['Close'].rolling(50).mean()
df['MA200'] = df['Close'].rolling(200).mean()

# 計算累積報酬來識別趨勢
df['Cum_Return_20'] = df['Returns'].rolling(20).sum()
df['Cum_Return_60'] = df['Returns'].rolling(60).sum()

# 定義市場階段（基於20日累積報酬）
def define_market_regime(row):
    if pd.isna(row['Cum_Return_20']):
        return 'Unknown'
    elif row['Cum_Return_20'] > 0.05:  # 20日累積報酬>5%
        return 'Strong_Uptrend'
    elif row['Cum_Return_20'] > 0.02:  # 20日累積報酬2-5%
        return 'Uptrend'
    elif row['Cum_Return_20'] < -0.05:  # 20日累積報酬<-5%
        return 'Strong_Downtrend'
    elif row['Cum_Return_20'] < -0.02:  # 20日累積報酬-2~-5%
        return 'Downtrend'
    else:  # -2%到2%之間
        return 'Sideways'

df['Market_Regime'] = df.apply(define_market_regime, axis=1)

# 方法2: 基於波動性的市場階段
df['Volatility'] = df['Returns'].rolling(20).std() * np.sqrt(252)  # 年化波動率
df['Vol_Regime'] = pd.qcut(df['Volatility'].dropna(), q=3, labels=['Low_Vol', 'Medium_Vol', 'High_Vol'])

# 3. 定義Call/Put主導期
print("\n3. 定義Call/Put主導期...")

# PCR < 1: Call主導（看多情緒）
# PCR > 1: Put主導（看空/避險情緒）
df['Option_Sentiment'] = df['PCR'].apply(lambda x: 'Call_Dominated' if x < 1 else 'Put_Dominated')

# 更細緻的分類
def classify_pcr_level(pcr):
    if pd.isna(pcr):
        return 'Unknown'
    elif pcr < 0.7:
        return 'Extreme_Call'  # 極度看多
    elif pcr < 1.0:
        return 'Call_Dominated'  # Call主導
    elif pcr < 1.3:
        return 'Balanced_Put'  # 平衡偏Put
    elif pcr < 1.7:
        return 'Put_Dominated'  # Put主導
    else:
        return 'Extreme_Put'  # 極度看空/避險

df['PCR_Level'] = df['PCR'].apply(classify_pcr_level)

# 4. 分析不同市場階段的PCR行為
print("\n4. 分析不同市場階段的PCR行為...")

# 清理數據
analysis_df = df.dropna()

# 4.1 各市場階段的統計
regime_stats = {}
for regime in analysis_df['Market_Regime'].unique():
    if regime != 'Unknown':
        regime_data = analysis_df[analysis_df['Market_Regime'] == regime]
        regime_stats[regime] = {
            '樣本數': len(regime_data),
            '平均PCR': regime_data['PCR'].mean(),
            'PCR標準差': regime_data['PCR'].std(),
            '平均報酬率': regime_data['Returns'].mean() * 100,
            '報酬率標準差': regime_data['Returns'].std() * 100,
            'PCR中位數': regime_data['PCR'].median(),
            'Call主導比例': (regime_data['Option_Sentiment'] == 'Call_Dominated').mean() * 100,
            '平均成交量': regime_data['Volume'].mean()
        }

# 4.2 PCR水平與未來報酬的關係（分市場階段）
print("\n  4.2 不同PCR水平的未來報酬分析...")

future_returns_by_regime = {}
for regime in ['Strong_Uptrend', 'Uptrend', 'Sideways', 'Downtrend', 'Strong_Downtrend']:
    regime_data = analysis_df[analysis_df['Market_Regime'] == regime].copy()
    
    if len(regime_data) > 100:  # 確保有足夠樣本
        # 計算未來報酬
        for days in [1, 5, 10, 20]:
            regime_data[f'Future_Return_{days}d'] = regime_data['Returns'].shift(-days).rolling(days).sum()
        
        # 按PCR水平分組
        pcr_level_returns = {}
        for pcr_level in ['Extreme_Call', 'Call_Dominated', 'Balanced_Put', 'Put_Dominated', 'Extreme_Put']:
            level_data = regime_data[regime_data['PCR_Level'] == pcr_level]
            if len(level_data) > 20:
                pcr_level_returns[pcr_level] = {
                    '樣本數': len(level_data),
                    '1天後報酬': level_data['Future_Return_1d'].mean() * 100,
                    '5天後報酬': level_data['Future_Return_5d'].mean() * 100,
                    '10天後報酬': level_data['Future_Return_10d'].mean() * 100,
                    '20天後報酬': level_data['Future_Return_20d'].mean() * 100
                }
        
        future_returns_by_regime[regime] = pcr_level_returns

# 5. 分析PCR變化的領先/滯後關係
print("\n5. 分析PCR變化的領先/滯後關係...")

# 5.1 上漲階段的PCR行為
uptrend_data = analysis_df[analysis_df['Market_Regime'].isin(['Strong_Uptrend', 'Uptrend'])]
downtrend_data = analysis_df[analysis_df['Market_Regime'].isin(['Strong_Downtrend', 'Downtrend'])]
sideways_data = analysis_df[analysis_df['Market_Regime'] == 'Sideways']

# 計算不同階段的相關性
correlation_by_regime = {
    '整體': {
        'PCR vs Returns': analysis_df['PCR'].corr(analysis_df['Returns']),
        'PCR_Change vs Returns': analysis_df['PCR_Change'].corr(analysis_df['Returns']),
        'PCR vs Future_5d': analysis_df['PCR'].corr(analysis_df['Returns'].shift(-5).rolling(5).sum())
    },
    '上漲趨勢': {
        'PCR vs Returns': uptrend_data['PCR'].corr(uptrend_data['Returns']),
        'PCR_Change vs Returns': uptrend_data['PCR_Change'].corr(uptrend_data['Returns']),
        'PCR vs Future_5d': uptrend_data['PCR'].corr(uptrend_data['Returns'].shift(-5).rolling(5).sum())
    },
    '下跌趨勢': {
        'PCR vs Returns': downtrend_data['PCR'].corr(downtrend_data['Returns']),
        'PCR_Change vs Returns': downtrend_data['PCR_Change'].corr(downtrend_data['Returns']),
        'PCR vs Future_5d': downtrend_data['PCR'].corr(downtrend_data['Returns'].shift(-5).rolling(5).sum())
    },
    '盤整': {
        'PCR vs Returns': sideways_data['PCR'].corr(sideways_data['Returns']),
        'PCR_Change vs Returns': sideways_data['PCR_Change'].corr(sideways_data['Returns']),
        'PCR vs Future_5d': sideways_data['PCR'].corr(sideways_data['Returns'].shift(-5).rolling(5).sum())
    }
}

# 6. 特殊模式分析
print("\n6. 特殊模式分析...")

# 6.1 分析「上漲中PCR上升」的情況（可能是機構鎖利）
df['Price_Up'] = df['Returns'] > 0
df['PCR_Up'] = df['PCR_Change'] > 0

# 四種組合
patterns = {
    '股價漲+PCR升': (df['Price_Up'] == True) & (df['PCR_Up'] == True),
    '股價漲+PCR跌': (df['Price_Up'] == True) & (df['PCR_Up'] == False),
    '股價跌+PCR升': (df['Price_Up'] == False) & (df['PCR_Up'] == True),
    '股價跌+PCR跌': (df['Price_Up'] == False) & (df['PCR_Up'] == False)
}

pattern_analysis = {}
for pattern_name, condition in patterns.items():
    pattern_data = df[condition].copy()
    
    # 計算未來報酬
    future_returns = []
    for days in [1, 5, 10, 20]:
        future_return = df.loc[condition, 'Returns'].shift(-days).rolling(days).sum().mean()
        future_returns.append(future_return * 100 if not pd.isna(future_return) else 0)
    
    pattern_analysis[pattern_name] = {
        '出現次數': condition.sum(),
        '佔比': condition.mean() * 100,
        '平均PCR': df.loc[condition, 'PCR'].mean(),
        '平均成交量': df.loc[condition, 'Volume'].mean(),
        '未來1天報酬': future_returns[0],
        '未來5天報酬': future_returns[1],
        '未來10天報酬': future_returns[2],
        '未來20天報酬': future_returns[3]
    }

# 6.2 連續模式分析（連續多日同向變化）
def find_consecutive_patterns(df, column, direction='up', min_days=3):
    """找出連續上漲或下跌的模式"""
    if direction == 'up':
        condition = df[column] > 0
    else:
        condition = df[column] < 0
    
    # 找出連續True的段落
    groups = (condition != condition.shift()).cumsum()
    consecutive = df.groupby(groups).filter(lambda x: (x[column] > 0).all() if direction == 'up' else (x[column] < 0).all())
    consecutive_groups = consecutive.groupby(groups)
    
    patterns = []
    for name, group in consecutive_groups:
        if len(group) >= min_days:
            patterns.append({
                'start_date': group['Date'].iloc[0],
                'end_date': group['Date'].iloc[-1],
                'duration': len(group),
                'total_change': group[column].sum(),
                'avg_daily_change': group[column].mean(),
                'future_5d_return': df.loc[group.index[-1]:].iloc[1:6]['Returns'].sum() if group.index[-1] < len(df)-6 else np.nan
            })
    
    return patterns

# 找出連續PCR上升和下降的模式
pcr_up_patterns = find_consecutive_patterns(df, 'PCR_Change', 'up', min_days=3)
pcr_down_patterns = find_consecutive_patterns(df, 'PCR_Change', 'down', min_days=3)

# 7. Call主導期 vs Put主導期的深入分析
print("\n7. Call主導期 vs Put主導期分析...")

call_dominated = analysis_df[analysis_df['PCR'] < 1].copy()
put_dominated = analysis_df[analysis_df['PCR'] >= 1].copy()

# 極端情況
extreme_call = analysis_df[analysis_df['PCR'] < 0.7].copy()
extreme_put = analysis_df[analysis_df['PCR'] > 1.5].copy()

sentiment_analysis = {
    'Call主導期 (PCR<1)': {
        '樣本數': len(call_dominated),
        '佔比': len(call_dominated) / len(analysis_df) * 100,
        '平均報酬': call_dominated['Returns'].mean() * 100,
        '報酬標準差': call_dominated['Returns'].std() * 100,
        '平均PCR': call_dominated['PCR'].mean(),
        '勝率': (call_dominated['Returns'] > 0).mean() * 100,
        '平均成交量': call_dominated['Volume'].mean()
    },
    'Put主導期 (PCR≥1)': {
        '樣本數': len(put_dominated),
        '佔比': len(put_dominated) / len(analysis_df) * 100,
        '平均報酬': put_dominated['Returns'].mean() * 100,
        '報酬標準差': put_dominated['Returns'].std() * 100,
        '平均PCR': put_dominated['PCR'].mean(),
        '勝率': (put_dominated['Returns'] > 0).mean() * 100,
        '平均成交量': put_dominated['Volume'].mean()
    },
    '極端Call期 (PCR<0.7)': {
        '樣本數': len(extreme_call),
        '佔比': len(extreme_call) / len(analysis_df) * 100,
        '平均報酬': extreme_call['Returns'].mean() * 100,
        '報酬標準差': extreme_call['Returns'].std() * 100,
        '平均PCR': extreme_call['PCR'].mean(),
        '勝率': (extreme_call['Returns'] > 0).mean() * 100,
        '平均成交量': extreme_call['Volume'].mean()
    },
    '極端Put期 (PCR>1.5)': {
        '樣本數': len(extreme_put),
        '佔比': len(extreme_put) / len(analysis_df) * 100,
        '平均報酬': extreme_put['Returns'].mean() * 100,
        '報酬標準差': extreme_put['Returns'].std() * 100,
        '平均PCR': extreme_put['PCR'].mean(),
        '勝率': (extreme_put['Returns'] > 0).mean() * 100,
        '平均成交量': extreme_put['Volume'].mean()
    }
}

# 8. 生成報告
print("\n8. 生成分析報告...")

report = []
report.append("="*80)
report.append("市場階段PCR行為模式分析報告")
report.append("="*80)
report.append(f"\n分析日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report.append(f"數據範圍: {df['Date'].min().date()} 至 {df['Date'].max().date()}")
report.append(f"總樣本數: {len(analysis_df):,}")

report.append("\n" + "="*40)
report.append("一、市場階段統計")
report.append("="*40)

for regime, stats in sorted(regime_stats.items()):
    report.append(f"\n{regime}:")
    report.append(f"  樣本數: {stats['樣本數']:,} ({stats['樣本數']/len(analysis_df)*100:.1f}%)")
    report.append(f"  平均PCR: {stats['平均PCR']:.3f} (中位數: {stats['PCR中位數']:.3f})")
    report.append(f"  平均日報酬: {stats['平均報酬率']:.3f}%")
    report.append(f"  Call主導比例: {stats['Call主導比例']:.1f}%")

report.append("\n" + "="*40)
report.append("二、Call/Put主導期分析")
report.append("="*40)

for sentiment, stats in sentiment_analysis.items():
    report.append(f"\n{sentiment}:")
    report.append(f"  樣本數: {stats['樣本數']:,} ({stats['佔比']:.1f}%)")
    report.append(f"  平均PCR: {stats['平均PCR']:.3f}")
    report.append(f"  平均日報酬: {stats['平均報酬']:.3f}%")
    report.append(f"  報酬標準差: {stats['報酬標準差']:.3f}%")
    report.append(f"  勝率: {stats['勝率']:.1f}%")

report.append("\n" + "="*40)
report.append("三、PCR與價格組合模式分析")
report.append("="*40)

for pattern, stats in pattern_analysis.items():
    report.append(f"\n{pattern}:")
    report.append(f"  出現次數: {stats['出現次數']:,} ({stats['佔比']:.1f}%)")
    report.append(f"  平均PCR: {stats['平均PCR']:.3f}")
    report.append(f"  未來5天報酬: {stats['未來5天報酬']:.3f}%")
    report.append(f"  未來20天報酬: {stats['未來20天報酬']:.3f}%")

report.append("\n" + "="*40)
report.append("四、不同市場階段的相關性")
report.append("="*40)

for regime, correlations in correlation_by_regime.items():
    report.append(f"\n{regime}:")
    for metric, value in correlations.items():
        report.append(f"  {metric}: {value:.4f}")

report.append("\n" + "="*40)
report.append("五、關鍵發現")
report.append("="*40)

# 分析關鍵發現
findings = []

# 發現1: PCR在不同市場階段的表現
avg_pcr_uptrend = regime_stats.get('Strong_Uptrend', {}).get('平均PCR', 0)
avg_pcr_downtrend = regime_stats.get('Strong_Downtrend', {}).get('平均PCR', 0)
if avg_pcr_uptrend and avg_pcr_downtrend:
    if avg_pcr_uptrend < avg_pcr_downtrend:
        findings.append(f"1. 確認PCR反向指標特性：上漲趨勢PCR={avg_pcr_uptrend:.3f} < 下跌趨勢PCR={avg_pcr_downtrend:.3f}")
    else:
        findings.append(f"1. PCR異常：上漲趨勢PCR={avg_pcr_uptrend:.3f} > 下跌趨勢PCR={avg_pcr_downtrend:.3f}")

# 發現2: 股價漲+PCR升的特殊模式
if '股價漲+PCR升' in pattern_analysis:
    pattern = pattern_analysis['股價漲+PCR升']
    findings.append(f"2. 股價漲+PCR升模式（可能是機構鎖利）：")
    findings.append(f"   - 出現頻率: {pattern['佔比']:.1f}%")
    findings.append(f"   - 未來5天報酬: {pattern['未來5天報酬']:.3f}%")
    findings.append(f"   - 未來20天報酬: {pattern['未來20天報酬']:.3f}%")

# 發現3: Call主導期表現
call_stats = sentiment_analysis.get('Call主導期 (PCR<1)', {})
put_stats = sentiment_analysis.get('Put主導期 (PCR≥1)', {})
if call_stats and put_stats:
    findings.append(f"3. Call vs Put主導期：")
    findings.append(f"   - Call期平均報酬: {call_stats['平均報酬']:.3f}%")
    findings.append(f"   - Put期平均報酬: {put_stats['平均報酬']:.3f}%")
    findings.append(f"   - Call期勝率: {call_stats['勝率']:.1f}%")
    findings.append(f"   - Put期勝率: {put_stats['勝率']:.1f}%")

# 發現4: 連續PCR變化模式
if pcr_up_patterns:
    avg_future_return = np.nanmean([p['future_5d_return'] for p in pcr_up_patterns])
    findings.append(f"4. 連續PCR上升模式（≥3天）：")
    findings.append(f"   - 出現次數: {len(pcr_up_patterns)}")
    findings.append(f"   - 平均持續天數: {np.mean([p['duration'] for p in pcr_up_patterns]):.1f}")
    findings.append(f"   - 後續5天平均報酬: {avg_future_return*100:.3f}%")

for finding in findings:
    report.append(f"\n{finding}")

report.append("\n" + "="*40)
report.append("六、實務建議")
report.append("="*40)

suggestions = [
    "\n1. PCR應該被視為市場情緒的「結果」而非「原因」",
    "2. 「股價漲+PCR升」模式可能反映機構避險行為（鎖定獲利）",
    "3. Call主導期（PCR<1）不一定帶來正報酬，需要結合市場趨勢",
    "4. 極端PCR值（<0.7或>1.5）的預測價值有限",
    "5. PCR變化率比絕對值更有參考價值",
    "6. 建議將PCR作為確認指標而非預測指標使用"
]

for suggestion in suggestions:
    report.append(suggestion)

report.append("\n" + "="*80)
report.append("報告結束")
report.append("="*80)

# 保存報告
report_text = '\n'.join(report)
with open('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/reports/market_regime_pcr_analysis_report.txt', 'w', encoding='utf-8') as f:
    f.write(report_text)

print("\n" + report_text)

# 9. 創建視覺化
print("\n9. 生成視覺化圖表...")

# 創建圖表
fig = make_subplots(
    rows=3, cols=2,
    subplot_titles=(
        '不同市場階段的PCR分布', 'PCR水平 vs 平均報酬',
        '四種價格-PCR組合模式', 'Call/Put主導期報酬分布',
        'PCR時間序列與市場階段', '連續PCR變化模式統計'
    ),
    vertical_spacing=0.12,
    horizontal_spacing=0.15,
    specs=[[{'type': 'box'}, {'type': 'bar'}],
           [{'type': 'bar'}, {'type': 'violin'}],
           [{'type': 'scatter'}, {'type': 'bar'}]]
)

# 1. 不同市場階段的PCR分布（箱型圖）
for regime in ['Strong_Uptrend', 'Uptrend', 'Sideways', 'Downtrend', 'Strong_Downtrend']:
    regime_data = analysis_df[analysis_df['Market_Regime'] == regime]
    if len(regime_data) > 0:
        fig.add_trace(
            go.Box(y=regime_data['PCR'], name=regime, showlegend=False),
            row=1, col=1
        )

# 2. PCR水平 vs 平均報酬
pcr_levels = ['Extreme_Call', 'Call_Dominated', 'Balanced_Put', 'Put_Dominated', 'Extreme_Put']
avg_returns = []
for level in pcr_levels:
    level_data = analysis_df[analysis_df['PCR_Level'] == level]
    avg_returns.append(level_data['Returns'].mean() * 100 if len(level_data) > 0 else 0)

fig.add_trace(
    go.Bar(x=pcr_levels, y=avg_returns, name='平均報酬',
           marker_color=['green', 'lightgreen', 'yellow', 'orange', 'red']),
    row=1, col=2
)

# 3. 四種價格-PCR組合模式
pattern_names = list(pattern_analysis.keys())
pattern_returns_5d = [pattern_analysis[p]['未來5天報酬'] for p in pattern_names]

fig.add_trace(
    go.Bar(x=pattern_names, y=pattern_returns_5d, name='5天報酬',
           marker_color=['blue', 'green', 'red', 'orange']),
    row=2, col=1
)

# 4. Call/Put主導期報酬分布（小提琴圖）
fig.add_trace(
    go.Violin(y=call_dominated['Returns']*100, name='Call主導',
             box_visible=True, meanline_visible=True),
    row=2, col=2
)
fig.add_trace(
    go.Violin(y=put_dominated['Returns']*100, name='Put主導',
             box_visible=True, meanline_visible=True),
    row=2, col=2
)

# 5. PCR時間序列與市場階段
# 使用顏色標記不同市場階段
colors = {'Strong_Uptrend': 'darkgreen', 'Uptrend': 'green', 
          'Sideways': 'gray', 'Downtrend': 'orange', 'Strong_Downtrend': 'red'}

for regime in colors.keys():
    regime_data = analysis_df[analysis_df['Market_Regime'] == regime]
    if len(regime_data) > 0:
        fig.add_trace(
            go.Scatter(x=regime_data['Date'], y=regime_data['PCR'],
                      mode='markers', name=regime,
                      marker=dict(size=2, color=colors[regime])),
            row=3, col=1
        )

# 6. 連續PCR變化模式統計
pattern_types = ['連續上升≥3天', '連續下降≥3天']
pattern_counts = [len(pcr_up_patterns), len(pcr_down_patterns)]
avg_durations = [
    np.mean([p['duration'] for p in pcr_up_patterns]) if pcr_up_patterns else 0,
    np.mean([p['duration'] for p in pcr_down_patterns]) if pcr_down_patterns else 0
]

fig.add_trace(
    go.Bar(x=pattern_types, y=pattern_counts, name='出現次數',
           marker_color=['red', 'green']),
    row=3, col=2
)

# 更新布局
fig.update_layout(
    height=1200,
    title_text="市場階段PCR行為模式分析",
    title_font_size=20,
    showlegend=True
)

# 更新軸標籤
fig.update_xaxes(title_text="市場階段", row=1, col=1)
fig.update_xaxes(title_text="PCR水平", row=1, col=2)
fig.update_xaxes(title_text="價格-PCR組合", row=2, col=1, tickangle=45)
fig.update_xaxes(title_text="情緒類型", row=2, col=2)
fig.update_xaxes(title_text="日期", row=3, col=1)
fig.update_xaxes(title_text="模式類型", row=3, col=2)

fig.update_yaxes(title_text="PCR", row=1, col=1)
fig.update_yaxes(title_text="平均報酬(%)", row=1, col=2)
fig.update_yaxes(title_text="未來5天報酬(%)", row=2, col=1)
fig.update_yaxes(title_text="日報酬(%)", row=2, col=2)
fig.update_yaxes(title_text="PCR", row=3, col=1)
fig.update_yaxes(title_text="出現次數", row=3, col=2)

# 保存圖表
fig.write_html('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/market_regime_pcr_dashboard.html')

# 保存分析數據
analysis_results = {
    'regime_stats': regime_stats,
    'sentiment_analysis': sentiment_analysis,
    'pattern_analysis': pattern_analysis,
    'correlation_by_regime': correlation_by_regime,
    'pcr_up_patterns_count': len(pcr_up_patterns),
    'pcr_down_patterns_count': len(pcr_down_patterns)
}

with open('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/results/others/market_regime_pcr_analysis.json', 'w') as f:
    json.dump(analysis_results, f, indent=2, default=str)

print("\n分析完成！")
print(f"報告已保存至: reports/market_regime_pcr_analysis_report.txt")
print(f"圖表已保存至: market_regime_pcr_dashboard.html")
print(f"數據已保存至: results/others/market_regime_pcr_analysis.json")

# 輸出核心結論
print("\n" + "="*80)
print("核心結論")
print("="*80)

# 檢驗假設：大機構在上漲時用Put鎖利
uptrend_pcr_pattern = pattern_analysis.get('股價漲+PCR升', {})
print(f"\n假設檢驗：機構在上漲時用Put鎖利")
print(f"1. 股價漲+PCR升 出現頻率: {uptrend_pcr_pattern.get('佔比', 0):.1f}%")
print(f"2. 此模式後5天報酬: {uptrend_pcr_pattern.get('未來5天報酬', 0):.3f}%")
print(f"3. 此模式後20天報酬: {uptrend_pcr_pattern.get('未來20天報酬', 0):.3f}%")

# Call主導期分析
print(f"\nCall主導期（PCR<1）分析：")
print(f"1. 出現頻率: {sentiment_analysis['Call主導期 (PCR<1)']['佔比']:.1f}%")
print(f"2. 平均日報酬: {sentiment_analysis['Call主導期 (PCR<1)']['平均報酬']:.3f}%")
print(f"3. 勝率: {sentiment_analysis['Call主導期 (PCR<1)']['勝率']:.1f}%")

print("\n結論：PCR更像是市場行為的「結果」而非「原因」")
print("="*80)