# 444／555 共同核心配對研究

資料截止：2026-12-18。本頁為主研究；原六特徵 555 的 Notebook 輸出另保留為延伸／歷史診斷。

全部配置組使用同一份 444 預測、次一交易日收盤、手續費 0.1425%、賣出稅 0.3%及共同期末處理。
歷史新聞未有完整取得證據，且期間已被查看；結果皆為探索性，不宣稱因果已驗證或前瞻績效。

| 組別 | 淨 ROI | Sharpe | MDD | 成本 |
| --- | ---: | ---: | ---: | ---: |
| static_equal444 | -1.48% | 0.040 | -16.77% | 580.20 |
| dynamic_no_news | -7.91% | -0.585 | -12.75% | 9982.79 |
| dynamic_news_no_risk | -13.05% | -0.913 | -17.84% | 14341.46 |
| dynamic_no_news_risk | -11.82% | -1.426 | -15.16% | 9226.93 |
| dynamic_news_risk555 | -15.15% | -1.711 | -18.56% | 11787.25 |
| equal_rebalanced_reference | -0.42% | 0.107 | -16.19% | 1162.26 |
| risk_matched_equal_reference | -7.49% | -0.974 | -10.68% | 6667.97 |
| market_price_reference | -7.94% | -0.183 | -27.68% | 0.00 |

同風控下新聞組與無新聞組的 ROI 差：-3.33 個百分點。這是配對策略差異，尚無統計顯著或歷史新聞因果認證。

444 固定持股的 ROI 不代表 LSTM 擇時獲利。模型的一日預測在次日收盤進場前已完成，其配置屬延遲訊號策略；首段漲跌未計入新部位收益。
^TWII 為無股利的理論價格參考；該列不扣交易成本，不視為可交易淨報酬。另列同交易機會及同政策總曝險等權組。

[逐日 NAV](nav.csv) · [成本與成交](fills.csv) · [權重](weights.csv) · [555 主研究當日配置](555_next_day_recommendation.csv)

[研究協議](protocol.json) · [永久輸入快照與程式雜湊](reproduction_manifest.json)

[固定配對效果與區塊重抽樣區間](analysis/contrasts.csv) · [按持有部位風險狀態分析](analysis/regime_effects.csv)

重播：`python -m scripts.paired_delivery --replay 本目錄/reproduction_manifest.json --output 新目錄`。重播讀取保存預測，不重新訓練。
