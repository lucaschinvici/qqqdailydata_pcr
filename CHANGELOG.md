# 更新日誌

所有關於此專案的重要變更都會記錄在此檔案中。

## [v1.0] - 2025-01-19

### Added
- 建立專案基礎架構，包含 scripts/, results/, reports/ 目錄結構
- 新增 QQQ ETF 數據分析腳本 (qqq_data_analysis_v1.0.py)
  - 載入並處理 QQQ 每日價格數據
  - 計算技術指標 (SMA, RSI, 波動率)
  - 生成統計報告和可視化圖表
  - 輸出 6 張分析圖表儀表板
- 新增 Put/Call Ratio 分析腳本 (putcall_ratio_analysis_v1.0.py)
  - 整合多個 P/C Ratio 數據源
  - 市場情緒分析
  - 生成 P/C Ratio 儀表板
- 新增綜合分析腳本 (integrated_analysis_v1.0.py)
  - 整合 QQQ 價格與 P/C Ratio 數據
  - 相關性分析
  - 交易信號生成
  - 綜合市場分析儀表板

### 數據處理
- 成功處理 6,407 筆 QQQ 歷史數據 (1999-2025)
- 整合 4 個 Put/Call Ratio 數據集
- 建立數據合併和同步機制

### 分析成果
- QQQ 統計分析報告
  - 年化報酬率: 11.08%
  - 年化波動率: 27.19%
  - 夏普比率: 0.41
- Put/Call Ratio 分析
  - Index P/C 平均值: 1.3174
  - Security P/C 平均值: 0.6320
- 相關性分析
  - P/C Ratio 與當日報酬相關性: -0.1222

### 輸出檔案
- results/plots/: 3 個可視化儀表板
- results/tables/: 4 個數據分析表格
- reports/: 3 個分析報告文檔