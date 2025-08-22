# QQQ & Put/Call Ratio Analysis (2000-2025)

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-Bloomberg-orange)](https://www.bloomberg.com/professional/solution/bloomberg-terminal/)
[![Period](https://img.shields.io/badge/Period-2000--2025-green)](https://github.com/lucasking0109/qqqdailydata_pcr)
[![Analysis](https://img.shields.io/badge/Analysis-Quantitative-red)](https://github.com/lucasking0109/qqqdailydata_pcr)

## 📊 專案概述 | Project Overview

本專案對 **QQQ ETF** 和 **Put/Call Ratio (PCR)** 進行了25年的深度統計分析，探討期權市場情緒與股票市場表現的關係。通過6,345筆日數據的分析，識別出具有統計顯著性的交易機會。

This project conducts a 25-year deep statistical analysis of **QQQ ETF** and **Put/Call Ratio (PCR)**, exploring the relationship between options market sentiment and stock market performance. Through analysis of 6,345 daily data points, we identify statistically significant trading opportunities.

## 🎯 核心發現 | Key Findings

### 1. PCR變化率 vs 絕對值 | PCR Change Rate vs Absolute Value
- **相關性提升170%**：PCR變化率與Returns相關性達-33%（絕對值僅-12%）
- **Correlation improved 170%**: PCR change rate correlation with returns reaches -33% (vs -12% for absolute value)

### 2. 極值交易機會 | Extreme Value Trading Opportunities
| 極值條件 | 頻率 | 5天後報酬 | 60天後報酬 |
|---------|------|-----------|------------|
| PCR < 0.39 | 2次/年 | -1.30% | -1.86% |
| PCR > 1.02 | 2次/年 | +0.63% | **+8.97%** |

### 3. 最佳策略 | Best Strategy
- **策略**：PCR > 1.02時買入持有
- **Sharpe Ratio**: 3.407
- **勝率 Win Rate**: 62.2%
- **年化報酬 Annualized Return**: 15-24%

## 📁 專案結構 | Project Structure

```
qqqdailydatafrombloomberg/
├── data/                     # 數據檔案 | Data files
│   ├── raw/                 # Bloomberg原始數據
│   └── processed/           # 處理後數據
├── scripts/                 # 分析腳本 | Analysis scripts
│   ├── pcr_extreme_analysis_v1.0.py       # PCR極值分析
│   ├── pcr_change_rate_analysis_v1.0.py   # PCR變化率分析
│   ├── market_regime_pcr_analysis_v1.0.py # 市場階段分析
│   └── ...
├── results/                 # 分析結果 | Analysis results
│   ├── dashboards/         # 互動式儀表板 (HTML)
│   ├── plots/              # 靜態圖表
│   └── json/               # JSON格式結果
├── reports/                 # 文字報告 | Text reports
└── docs/                    # 專案文檔 | Documentation
    ├── ANALYSIS_REPORT.md  # 詳細分析報告
    └── FINDINGS.md         # 關鍵發現摘要
```

## 🚀 快速開始 | Quick Start

### 環境設置 | Environment Setup
```bash
# Clone repository
git clone git@github.com:lucasking0109/qqqdailydata_pcr.git
cd qqqdailydata_pcr

# Install dependencies
pip install -r requirements.txt
```

### 執行分析 | Run Analysis
```bash
# 執行PCR極值分析
python scripts/pcr_extreme_analysis_v1.0.py

# 執行PCR變化率分析
python scripts/pcr_change_rate_analysis_v1.0.py

# 執行市場階段分析
python scripts/market_regime_pcr_analysis_v1.0.py
```

### 查看結果 | View Results
```bash
# 開啟互動式儀表板
open results/dashboards/pcr_extreme_dashboard.html

# 查看詳細報告
open docs/ANALYSIS_REPORT.md
```

## 📈 主要分析模組 | Analysis Modules

### 1. PCR極值分析 | Extreme Value Analysis
- 識別PCR極端值（1%, 5%, 95%, 99%分位）
- 分析極值後的市場行為軌跡
- 計算均值回歸時間
- 評估極值聚集性

### 2. PCR變化率分析 | Change Rate Analysis
- 計算PCR日變化率、對數變化率
- 滾動窗口相關性分析
- 格蘭傑因果關係檢驗
- VAR模型動態系統分析

### 3. 市場階段分析 | Market Regime Analysis
- 定義5種市場狀態（強勢上漲到強勢下跌）
- 分析不同市場階段的PCR行為
- 識別「股價漲+PCR升」機構鎖利模式
- Call主導期 vs Put主導期比較

### 4. 綜合策略回測 | Strategy Backtesting
- 測試多種極值交易策略
- 計算Sharpe比率、最大回撤
- 評估策略穩定性

## 📊 數據說明 | Data Description

- **數據來源**：Bloomberg Terminal
- **時間範圍**：2000-01-03 至 2025-05-30
- **數據頻率**：日數據
- **樣本數量**：6,345筆
- **主要指標**：
  - QQQ: 價格、成交量、報酬率
  - PCR: Put/Call Ratio (PCUSEQTR Index)

## 🔬 統計方法 | Statistical Methods

1. **相關性分析**：Pearson & Spearman
2. **因果檢驗**：Granger Causality Test
3. **時間序列**：VAR Model, CCF Analysis
4. **極值理論**：Quantile Analysis, POT
5. **機器學習**：Clustering, Regime Detection

## ⚠️ 風險提示 | Risk Disclaimer

1. **歷史不代表未來**：過去的表現不保證未來結果
2. **極值稀有**：極值信號每年僅2-3次，需要耐心
3. **市場結構變化**：PCR含義可能隨市場演化
4. **交易成本**：實際交易需考慮手續費和滑點
5. **風險管理**：建議設置3%止損

## 📝 研究論文 | Research Papers

詳細研究方法和發現請參考：
- [完整分析報告](docs/ANALYSIS_REPORT.md)
- [關鍵發現摘要](docs/FINDINGS.md)
- [互動式儀表板](results/dashboards/)

## 🤝 貢獻 | Contributing

歡迎提交 Issue 和 Pull Request！

## 📄 授權 | License

MIT License - 詳見 [LICENSE](LICENSE) 文件

## 👤 作者 | Author

**Lucas Chin**
- GitHub: [@lucasking0109](https://github.com/lucasking0109)
- 創建日期：2025-01-21

## 🙏 致謝 | Acknowledgments

- Bloomberg 提供高質量金融數據
- Python 數據科學社群
- 所有提供反饋的研究者

---

*如果這個專案對你有幫助，請給一個 ⭐️！*

*If you find this project helpful, please give it a ⭐️!*