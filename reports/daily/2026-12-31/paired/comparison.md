# 444／555 共同核心配對研究

資料截止：2026-12-31。本頁為主研究；原六特徵 555 的 Notebook 輸出另保留為延伸／歷史診斷。

全部配置組使用同一份 444 預測、次一交易日收盤、手續費 0.1425%、賣出稅 0.3%及共同期末處理。
歷史新聞未有完整取得證據，且期間已被查看；結果皆為探索性，不宣稱因果已驗證或前瞻績效。

| 組別 | 淨 ROI | Sharpe | MDD | 成本 |
| --- | ---: | ---: | ---: | ---: |
| static_equal444 | -0.93% | 0.076 | -16.55% | 582.62 |
| dynamic_no_news | -5.52% | -0.381 | -9.37% | 9144.88 |
| dynamic_news_no_risk | -8.96% | -0.588 | -13.97% | 13260.23 |
| dynamic_no_news_risk | -9.41% | -1.138 | -11.88% | 8738.12 |
| dynamic_news_risk555 | -11.18% | -1.281 | -14.04% | 11168.57 |
| equal_rebalanced_reference | -0.58% | 0.098 | -16.19% | 1129.20 |
| risk_matched_equal_reference | -6.89% | -0.907 | -10.13% | 6381.04 |
| market_price_reference | -10.78% | -0.321 | -27.68% | 0.00 |

同風控下新聞組與無新聞組的 ROI 差：-1.77 個百分點。這是配對策略差異，尚無統計顯著或歷史新聞因果認證。

444 固定持股的 ROI 不代表 LSTM 擇時獲利。模型的一日預測在次日收盤進場前已完成，其配置屬延遲訊號策略；首段漲跌未計入新部位收益。
^TWII 為無股利的理論價格參考；該列不扣交易成本，不視為可交易淨報酬。另列同交易機會及同政策總曝險等權組。

[逐日 NAV](nav.csv) · [成本與成交](fills.csv) · [權重](weights.csv) · [555 主研究當日配置](555_next_day_recommendation.csv)

[研究協議](protocol.json) · [永久輸入快照與程式雜湊](reproduction_manifest.json)

[固定配對效果與區塊重抽樣區間](analysis/contrasts.csv) · [按持有部位風險狀態分析](analysis/regime_effects.csv)

重播：`python -m scripts.paired_delivery --replay 本目錄/reproduction_manifest.json --output 新目錄`。重播讀取保存預測，不重新訓練。
