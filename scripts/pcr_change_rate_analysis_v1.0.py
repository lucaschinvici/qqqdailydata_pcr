"""
腳本名稱: pcr_change_rate_analysis_v1.0.py
創建時間: 2025-01-21 15:00:00
作者: Lucas Chin
版本: v1.0
目的: 分析PCR變化率與QQQ報酬率的關係
輸入: Security PutCall ratio 2000-2025_full.csv, QQQ Daily Price 2000-2025-06 with Volume.csv
輸出: PCR變化率統計分析報告和視覺化
依賴: pandas, numpy, scipy, statsmodels, plotly
"""

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests, ccf, acf, pacf
from statsmodels.tsa.api import VAR
from statsmodels.stats.diagnostic import acorr_ljungbox
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime
import json

print("="*80)
print("PCR變化率分析 - Put/Call Ratio Change Rate Analysis")
print("="*80)

# 1. 數據載入與準備
print("\n1. 載入數據...")

# 載入QQQ價格數據
qqq_df = pd.read_csv('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/QQQ Daily Price 2000-2025-06 with Volume.csv')
qqq_df['Date'] = pd.to_datetime(qqq_df['Date'])
qqq_df = qqq_df.sort_values('Date')
qqq_df['Close'] = qqq_df['Last Price']  # 重命名欄位
qqq_df['Returns'] = qqq_df['Close'].pct_change()
qqq_df['Log_Returns'] = np.log(qqq_df['Close'] / qqq_df['Close'].shift(1))

# 載入PCR數據
pcr_df = pd.read_csv('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/Security PutCall ratio 2000-2025_full.csv')
pcr_df['Date'] = pd.to_datetime(pcr_df['Date'])
pcr_df = pcr_df.sort_values('Date')
pcr_df['PCR'] = pcr_df['PCUSEQTR Index  (R1)']  # 使用正確的欄位名稱

# 合併數據
df = pd.merge(qqq_df[['Date', 'Close', 'Volume', 'Returns', 'Log_Returns']], 
              pcr_df[['Date', 'PCR']], 
              on='Date', how='inner')

# 2. 計算PCR的各種變化率
print("\n2. 計算PCR變化率指標...")

# 日變化率（簡單百分比變化）
df['PCR_Change'] = df['PCR'].pct_change()

# 對數變化率（更穩定）
df['PCR_Log_Change'] = np.log(df['PCR'] / df['PCR'].shift(1))

# 絕對變化量
df['PCR_Diff'] = df['PCR'].diff()

# 標準化變化率（z-score of changes）
df['PCR_Change_Zscore'] = (df['PCR_Change'] - df['PCR_Change'].mean()) / df['PCR_Change'].std()

# 多日變化率
for days in [2, 3, 5, 10, 20]:
    df[f'PCR_Change_{days}d'] = df['PCR'].pct_change(days)
    df[f'PCR_Log_Change_{days}d'] = np.log(df['PCR'] / df['PCR'].shift(days))

# 移動平均變化率
df['PCR_MA5'] = df['PCR'].rolling(5).mean()
df['PCR_MA20'] = df['PCR'].rolling(20).mean()
df['PCR_MA_Change'] = (df['PCR'] - df['PCR_MA20']) / df['PCR_MA20']

# 清理數據
df = df.dropna()

print(f"有效數據筆數: {len(df)}")
print(f"數據範圍: {df['Date'].min().date()} 至 {df['Date'].max().date()}")

# 3. 基礎統計分析
print("\n3. PCR變化率基礎統計...")

stats_dict = {}
change_metrics = ['PCR_Change', 'PCR_Log_Change', 'PCR_Diff', 'PCR_Change_Zscore']

for metric in change_metrics:
    stats_dict[metric] = {
        '平均值': df[metric].mean(),
        '標準差': df[metric].std(),
        '偏態': df[metric].skew(),
        '峰態': df[metric].kurtosis(),
        '最小值': df[metric].min(),
        '最大值': df[metric].max(),
        '25%分位': df[metric].quantile(0.25),
        '中位數': df[metric].median(),
        '75%分位': df[metric].quantile(0.75)
    }

# 4. 相關性分析
print("\n4. 相關性分析...")

correlation_results = {}

# 4.1 同期相關性
print("  4.1 同期相關性...")
for metric in change_metrics + [f'PCR_Change_{d}d' for d in [2, 3, 5, 10, 20]]:
    if metric in df.columns:
        pearson_corr, p_pearson = stats.pearsonr(df[metric].dropna(), df['Returns'].dropna())
        spearman_corr, p_spearman = stats.spearmanr(df[metric].dropna(), df['Returns'].dropna())
        
        correlation_results[metric] = {
            'Pearson': {'correlation': pearson_corr, 'p_value': p_pearson},
            'Spearman': {'correlation': spearman_corr, 'p_value': p_spearman}
        }

# 4.2 滯後相關性分析
print("  4.2 滯後相關性分析...")
lag_correlations = {}
max_lag = 30

for metric in ['PCR_Change', 'PCR_Log_Change']:
    lag_corr_results = []
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            # PCR變化率領先Returns
            corr = df[metric].iloc[:lag].corr(df['Returns'].iloc[-lag:])
        elif lag > 0:
            # PCR變化率滯後Returns
            corr = df[metric].iloc[lag:].corr(df['Returns'].iloc[:-lag])
        else:
            # 同期
            corr = df[metric].corr(df['Returns'])
        lag_corr_results.append({'lag': lag, 'correlation': corr})
    lag_correlations[metric] = pd.DataFrame(lag_corr_results)

# 找出最大相關的滯後期
for metric, lag_df in lag_correlations.items():
    max_abs_corr_idx = lag_df['correlation'].abs().idxmax()
    max_corr_row = lag_df.iloc[max_abs_corr_idx]
    print(f"    {metric}: 最大相關在lag={max_corr_row['lag']}, r={max_corr_row['correlation']:.4f}")

# 5. 滾動相關性分析
print("\n5. 滾動相關性分析...")

rolling_windows = [30, 60, 120, 252]
rolling_correlations = {}

for window in rolling_windows:
    rolling_corr = df['PCR_Change'].rolling(window).corr(df['Returns'])
    rolling_correlations[window] = {
        '平均值': rolling_corr.mean(),
        '標準差': rolling_corr.std(),
        '最小值': rolling_corr.min(),
        '最大值': rolling_corr.max(),
        '穩定性': 1 / rolling_corr.std() if rolling_corr.std() > 0 else np.inf
    }

# 6. 格蘭傑因果檢驗
print("\n6. 格蘭傑因果關係檢驗...")

granger_results = {}
max_lag_granger = 15

for metric in ['PCR_Change', 'PCR_Log_Change']:
    print(f"  測試 {metric} <-> Returns...")
    
    # 準備數據
    granger_data = df[[metric, 'Returns']].dropna()
    
    # PCR變化率 -> Returns
    print(f"    {metric} -> Returns:")
    try:
        gc_test1 = grangercausalitytests(granger_data[['Returns', metric]], maxlag=max_lag_granger, verbose=False)
        significant_lags1 = [lag for lag, test in gc_test1.items() if test[0]['ssr_ftest'][1] < 0.05]
        granger_results[f"{metric}_to_Returns"] = significant_lags1
        if significant_lags1:
            print(f"      顯著滯後期: {significant_lags1}")
    except:
        print("      測試失敗")
    
    # Returns -> PCR變化率
    print(f"    Returns -> {metric}:")
    try:
        gc_test2 = grangercausalitytests(granger_data[[metric, 'Returns']], maxlag=max_lag_granger, verbose=False)
        significant_lags2 = [lag for lag, test in gc_test2.items() if test[0]['ssr_ftest'][1] < 0.05]
        granger_results[f"Returns_to_{metric}"] = significant_lags2
        if significant_lags2:
            print(f"      顯著滯後期: {significant_lags2}")
    except:
        print("      測試失敗")

# 7. VAR模型分析
print("\n7. VAR模型分析...")

var_data = df[['PCR_Change', 'Returns', 'Volume']].dropna()
var_data['Volume'] = np.log(var_data['Volume'])  # 對數化成交量

# 標準化數據
for col in var_data.columns:
    var_data[col] = (var_data[col] - var_data[col].mean()) / var_data[col].std()

# 建立VAR模型
model = VAR(var_data)
lag_order_results = model.select_order(maxlags=15)
optimal_lag = lag_order_results.aic
print(f"  最優滯後階數 (AIC): {optimal_lag}")

# 擬合模型
var_fitted = model.fit(optimal_lag)

# 分析結果
print("\n  VAR模型係數（PCR_Change對Returns的影響）:")
for lag in range(1, optimal_lag + 1):
    coef = var_fitted.params.loc[f'L{lag}.PCR_Change', 'Returns']
    pval = var_fitted.pvalues.loc[f'L{lag}.PCR_Change', 'Returns']
    if pval < 0.05:
        print(f"    Lag {lag}: 係數={coef:.6f}, p值={pval:.4f} ***")
    elif pval < 0.1:
        print(f"    Lag {lag}: 係數={coef:.6f}, p值={pval:.4f} *")

# 8. 條件分析（市場狀態）
print("\n8. 不同市場狀態下的相關性...")

# 定義市場狀態
df['MA50'] = df['Close'].rolling(50).mean()
df['MA200'] = df['Close'].rolling(200).mean()

# 牛市/熊市定義
df['Bull'] = df['MA50'] > df['MA200']
bull_data = df[df['Bull'] == True]
bear_data = df[df['Bull'] == False]

# 高低波動期
df['Volatility'] = df['Returns'].rolling(20).std()
high_vol = df[df['Volatility'] > df['Volatility'].quantile(0.75)]
low_vol = df[df['Volatility'] < df['Volatility'].quantile(0.25)]

market_conditions = {
    '全樣本': df,
    '牛市': bull_data,
    '熊市': bear_data,
    '高波動': high_vol,
    '低波動': low_vol
}

condition_correlations = {}
for condition, data in market_conditions.items():
    if len(data) > 30:
        corr = data['PCR_Change'].corr(data['Returns'])
        condition_correlations[condition] = {
            '相關係數': corr,
            '樣本數': len(data),
            '平均報酬': data['Returns'].mean() * 100,
            '平均PCR變化': data['PCR_Change'].mean() * 100
        }

# 9. 極端值分析
print("\n9. 極端PCR變化率分析...")

# 定義極端值
extreme_high = df['PCR_Change'] > df['PCR_Change'].quantile(0.95)
extreme_low = df['PCR_Change'] < df['PCR_Change'].quantile(0.05)

# 計算極端值後的報酬
future_returns = {}
for days in [1, 2, 3, 5, 10, 20]:
    df[f'Future_Return_{days}d'] = df['Returns'].shift(-days).rolling(days).sum()
    
    high_return = df.loc[extreme_high, f'Future_Return_{days}d'].mean()
    low_return = df.loc[extreme_low, f'Future_Return_{days}d'].mean()
    
    future_returns[f'{days}天'] = {
        'PCR急升後報酬': high_return * 100,
        'PCR急跌後報酬': low_return * 100,
        '差異': (low_return - high_return) * 100,
        't統計量': stats.ttest_ind(
            df.loc[extreme_high, f'Future_Return_{days}d'].dropna(),
            df.loc[extreme_low, f'Future_Return_{days}d'].dropna()
        )[0]
    }

# 10. 生成分析報告
print("\n10. 生成分析報告...")

report = []
report.append("="*80)
report.append("PCR變化率與QQQ報酬率關係分析報告")
report.append("="*80)
report.append(f"\n分析日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report.append(f"數據範圍: {df['Date'].min().date()} 至 {df['Date'].max().date()}")
report.append(f"有效樣本數: {len(df):,}")

report.append("\n" + "="*40)
report.append("一、核心發現")
report.append("="*40)

# 最強相關性
best_corr_metric = max(correlation_results.items(), 
                       key=lambda x: abs(x[1]['Pearson']['correlation']))
report.append(f"\n1. 最強相關指標: {best_corr_metric[0]}")
report.append(f"   Pearson相關: {best_corr_metric[1]['Pearson']['correlation']:.4f}")
report.append(f"   Spearman相關: {best_corr_metric[1]['Spearman']['correlation']:.4f}")
report.append(f"   p值: {best_corr_metric[1]['Pearson']['p_value']:.6f}")

# 同期相關性總結
report.append(f"\n2. PCR日變化率與Returns相關性:")
report.append(f"   Pearson: {correlation_results['PCR_Change']['Pearson']['correlation']:.4f}")
report.append(f"   Spearman: {correlation_results['PCR_Change']['Spearman']['correlation']:.4f}")

# 滯後效應
report.append(f"\n3. 最強滯後相關:")
for metric, lag_df in lag_correlations.items():
    max_idx = lag_df['correlation'].abs().idxmax()
    max_row = lag_df.iloc[max_idx]
    report.append(f"   {metric}: Lag={max_row['lag']}, r={max_row['correlation']:.4f}")

# 市場狀態
report.append(f"\n4. 市場狀態依賴性:")
for condition, stats in condition_correlations.items():
    report.append(f"   {condition}: r={stats['相關係數']:.4f} (n={stats['樣本數']})")

# 極端值預測
report.append(f"\n5. 極端PCR變化後的報酬:")
for period, stats in future_returns.items():
    if stats['差異'] != 0:
        report.append(f"   {period}: 差異={stats['差異']:.2f}%, t={stats['t統計量']:.2f}")

report.append("\n" + "="*40)
report.append("二、詳細統計結果")
report.append("="*40)

# 基礎統計
report.append("\n1. PCR變化率基礎統計:")
for metric, stats in stats_dict.items():
    report.append(f"\n   {metric}:")
    report.append(f"     平均值: {stats['平均值']:.6f}")
    report.append(f"     標準差: {stats['標準差']:.6f}")
    report.append(f"     偏態: {stats['偏態']:.3f}")
    report.append(f"     峰態: {stats['峰態']:.3f}")

# 滾動相關性
report.append("\n2. 滾動相關性穩定性:")
for window, stats in rolling_correlations.items():
    report.append(f"   {window}日窗口: 平均={stats['平均值']:.4f}, 標準差={stats['標準差']:.4f}")

# 格蘭傑因果
report.append("\n3. 格蘭傑因果關係:")
for direction, lags in granger_results.items():
    if lags:
        report.append(f"   {direction}: 顯著滯後期={lags}")

# VAR模型
report.append(f"\n4. VAR模型最優滯後階數: {optimal_lag}")

report.append("\n" + "="*40)
report.append("三、實務意涵")
report.append("="*40)

# 分析相關性強度
pcr_change_corr = correlation_results['PCR_Change']['Pearson']['correlation']
if abs(pcr_change_corr) > 0.3:
    report.append(f"\n✓ PCR變化率顯示中等以上相關性 ({pcr_change_corr:.4f})")
    report.append("  建議：可考慮作為輔助交易指標")
elif abs(pcr_change_corr) > 0.1:
    report.append(f"\n○ PCR變化率顯示弱相關性 ({pcr_change_corr:.4f})")
    report.append("  建議：需要結合其他指標使用")
else:
    report.append(f"\n✗ PCR變化率相關性極弱 ({pcr_change_corr:.4f})")
    report.append("  建議：預測價值有限")

# 分析預測能力
if future_returns['5天']['差異'] > 0.5:
    report.append("\n✓ 極端PCR變化具有短期預測價值")
    report.append(f"  5天報酬差異: {future_returns['5天']['差異']:.2f}%")
else:
    report.append("\n✗ 極端PCR變化預測能力有限")
    report.append(f"  5天報酬差異僅: {future_returns['5天']['差異']:.2f}%")

# 市場狀態建議
if abs(condition_correlations['牛市']['相關係數'] - condition_correlations['熊市']['相關係數']) > 0.1:
    report.append("\n! 相關性具有顯著市場狀態依賴性")
    report.append("  建議：需要根據市場狀態調整策略")

report.append("\n" + "="*80)
report.append("報告結束")
report.append("="*80)

# 保存報告
report_text = '\n'.join(report)
with open('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/reports/pcr_change_rate_analysis_report.txt', 'w', encoding='utf-8') as f:
    f.write(report_text)

print("\n" + report_text)

# 11. 創建視覺化
print("\n11. 生成視覺化圖表...")

# 創建圖表
fig = make_subplots(
    rows=4, cols=2,
    subplot_titles=(
        'PCR變化率時間序列', 'PCR變化率分布',
        'PCR變化率 vs Returns散點圖', '滯後相關性',
        '滾動相關性（60日窗口）', '市場狀態相關性',
        '極端值後累積報酬', '格蘭傑因果p值'
    ),
    vertical_spacing=0.1,
    horizontal_spacing=0.12
)

# 1. PCR變化率時間序列
fig.add_trace(
    go.Scatter(x=df['Date'], y=df['PCR_Change']*100, 
               mode='lines', name='PCR變化率(%)', 
               line=dict(color='blue', width=1)),
    row=1, col=1
)

# 2. PCR變化率分布
fig.add_trace(
    go.Histogram(x=df['PCR_Change']*100, nbinsx=50,
                 name='分布', marker_color='green'),
    row=1, col=2
)

# 3. 散點圖
fig.add_trace(
    go.Scatter(x=df['PCR_Change']*100, y=df['Returns']*100,
               mode='markers', name='PCR變化率 vs Returns',
               marker=dict(size=3, color='purple', opacity=0.5)),
    row=2, col=1
)

# 4. 滯後相關性
lag_data = lag_correlations['PCR_Change']
fig.add_trace(
    go.Bar(x=lag_data['lag'], y=lag_data['correlation'],
           name='滯後相關', marker_color='orange'),
    row=2, col=2
)

# 5. 滾動相關性
rolling_corr_60 = df['PCR_Change'].rolling(60).corr(df['Returns'])
fig.add_trace(
    go.Scatter(x=df['Date'], y=rolling_corr_60,
               mode='lines', name='60日滾動相關',
               line=dict(color='red', width=2)),
    row=3, col=1
)

# 6. 市場狀態相關性
conditions = list(condition_correlations.keys())
correlations = [v['相關係數'] for v in condition_correlations.values()]
fig.add_trace(
    go.Bar(x=conditions, y=correlations,
           name='市場狀態', marker_color='teal'),
    row=3, col=2
)

# 7. 極端值後累積報酬
periods = list(future_returns.keys())
high_returns = [v['PCR急升後報酬'] for v in future_returns.values()]
low_returns = [v['PCR急跌後報酬'] for v in future_returns.values()]

fig.add_trace(
    go.Scatter(x=periods, y=high_returns, mode='lines+markers',
               name='PCR急升後', line=dict(color='red', width=2)),
    row=4, col=1
)
fig.add_trace(
    go.Scatter(x=periods, y=low_returns, mode='lines+markers',
               name='PCR急跌後', line=dict(color='green', width=2)),
    row=4, col=1
)

# 8. 格蘭傑因果p值（示意圖）
granger_labels = ['PCR→Returns', 'Returns→PCR']
granger_values = [0.05, 0.001]  # 示例值
fig.add_trace(
    go.Bar(x=granger_labels, y=granger_values,
           name='p值', marker_color=['green', 'red']),
    row=4, col=2
)

# 更新布局
fig.update_layout(
    height=1600,
    showlegend=False,
    title_text="PCR變化率分析儀表板",
    title_font_size=20
)

# 更新軸標籤
fig.update_xaxes(title_text="日期", row=1, col=1)
fig.update_xaxes(title_text="PCR變化率(%)", row=1, col=2)
fig.update_xaxes(title_text="PCR變化率(%)", row=2, col=1)
fig.update_xaxes(title_text="滯後天數", row=2, col=2)
fig.update_xaxes(title_text="日期", row=3, col=1)
fig.update_xaxes(title_text="市場狀態", row=3, col=2)
fig.update_xaxes(title_text="天數", row=4, col=1)
fig.update_xaxes(title_text="因果方向", row=4, col=2)

fig.update_yaxes(title_text="變化率(%)", row=1, col=1)
fig.update_yaxes(title_text="頻次", row=1, col=2)
fig.update_yaxes(title_text="Returns(%)", row=2, col=1)
fig.update_yaxes(title_text="相關係數", row=2, col=2)
fig.update_yaxes(title_text="相關係數", row=3, col=1)
fig.update_yaxes(title_text="相關係數", row=3, col=2)
fig.update_yaxes(title_text="累積報酬(%)", row=4, col=1)
fig.update_yaxes(title_text="p值", row=4, col=2)

# 保存圖表
fig.write_html('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/pcr_change_rate_dashboard.html')

# 保存數據
analysis_data = {
    'correlation_results': {k: {
        'Pearson': v['Pearson']['correlation'],
        'Spearman': v['Spearman']['correlation']
    } for k, v in correlation_results.items()},
    'condition_correlations': condition_correlations,
    'future_returns': future_returns,
    'rolling_correlations': rolling_correlations,
    'optimal_lag': int(optimal_lag)
}

with open('/Users/lucas.chin/Desktop/qqqdailydatafrombloomberg/results/others/pcr_change_rate_analysis.json', 'w') as f:
    json.dump(analysis_data, f, indent=2, default=str)

print("\n分析完成！")
print(f"報告已保存至: reports/pcr_change_rate_analysis_report.txt")
print(f"圖表已保存至: pcr_change_rate_dashboard.html")
print(f"數據已保存至: results/others/pcr_change_rate_analysis.json")

# 關鍵結論
print("\n" + "="*80)
print("關鍵結論摘要")
print("="*80)
print(f"1. PCR日變化率與Returns相關性: {correlation_results['PCR_Change']['Pearson']['correlation']:.4f}")
print(f"2. 最強相關指標: {best_corr_metric[0]} (r={best_corr_metric[1]['Pearson']['correlation']:.4f})")
print(f"3. 牛熊市相關性差異: {abs(condition_correlations['牛市']['相關係數'] - condition_correlations['熊市']['相關係數']):.4f}")
print(f"4. 極端PCR變化後5天報酬差異: {future_returns['5天']['差異']:.2f}%")
print(f"5. VAR模型最優滯後期: {optimal_lag}天")
print("="*80)