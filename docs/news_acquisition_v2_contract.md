# 新聞取得契約 v2：完整分頁與已發布來源保護

此修正處理新聞取得完整性，沒有更改 LSTM、凍結 NPZ、Scaler、特徵順序、均值公式、配置門檻、交易成本、五日排程或既有訊號。來源契約識別為 `cnyes_tw_stock_pagination_v2`；第一個可採用的新訊號日為 **2026-12-07**。取得程式與分頁驗證程式的實際 SHA-256 另寫入每次新掃描證據，與原凍結模型 bundle 的來源綁定分開。

## 已確認的缺口與保留方式

2026-12-04 16:29 的獨立 API metadata 讀回顯示：請求 `limit=50`，供應商卻使用 `per_page=30`，`total=44`、`last_page=2`。原取得器因首頁 30 小於請求 50 而停止，第二頁還有 14 篇；其發布時間均在當日 13:30 前。這證明當日掃描不完整，不能把當日三股的原零匹配標記當成完整來源的無新聞認證。這些文章是否會改變分數或配置，尚未用當時可得的完整來源證實。

缺口在原決策之後才觀察到，不能將後來取得的文章回填、倒填可用時間或重寫 12/04 的原預測與成交。修正說明保存在獨立 `reports/source_quality/2026-12-04/`，網站以另存的限制覆蓋展示原結果；原檔繼續保留。更早掃描未保存頁碼證據者只標為未認證，不能一概推論全部漏頁。

## 新取得與驗證

`scripts/news_acquisition_v2.py` 使用固定鉅亨台股 endpoint、台北時間日界和原 `limit=50`。每次請求的 page 由本機構造，不直接追隨供應商任意 URL。下一頁 URL 必須同 scheme、host、path，頁碼嚴格遞增且不能改動固定查詢。

依供應商實際 `current_page / last_page / per_page / total` 判斷完成，而不是用回傳筆數與請求 limit 比較。所有頁碼、每頁預期筆數、穩定的總數、唯一文章 ID、最後一頁與查詢必須一致；上限仍為 40 頁。缺頁、HTTP 失敗、重新導向、不合法來源、重複 ID、掃描中總數變動或未知 metadata 均不產生完整性證書，也不追加部分情緒或中性零分。後續既有排程可重試整個新日期。

保存的每頁摘要包含實際觀察時間、查詢、供應商頁碼／筆數、文章 ID 及其 hash、payload hash；不公開 API 文章全文或完整原始 payload。完整日掃描存入原 coverage 檔新增的 `acquisition_v2_scans`，新訊號日記錄其 scan hash。舊 `calendar_days` 與既有 `signal_sessions` 不改寫。

新來源 receipt 在第一次寫入前即記錄當日五股的 `derived_feature_rows_sha256`；五股語意列採固定欄位、順序與精確浮點表示雜湊，不取代原 CSV bytes 的保存。情緒檔追加完成後，另在 `acquisition_v2_feature_materializations` 保存真正完成時刻。可用時間取來源評分完成與特徵實際落檔兩者較晚值，不能以較早的來源時間冒稱恢復前已有特徵。

若程序剛好在 receipt 落檔後、情緒追加前中止，或在情緒追加後、完成標記前中止，只允許同一目前目標日且尚未發布時恢復。先驗原頁碼／程式／checkpoint 證據，從已保存且具有原評分 provenance 的 cache 重建同一五股 hash；情緒完全不存在時才追加，已完整存在則只驗證原值並新增真正的完成標記，不重寫情緒。原 receipt、新聞初見／可用時間、分數和 cache bytes 均保留，另留恢復稽核。部分五股列、已發布日期、跨越新交易日的舊缺口、不同 hash、失效來源證據或評分 cache 不完整均拒絕自動修補。已存在的完成標記亦不改寫。

`scripts/news_pagination_contract.py` 是只用標準函式庫的唯讀驗證器，不連網、不載入模型、不猜交易日。呼叫者提供真正前一個 XTAI 交易日；來源區間必須正好由該日到訊號日，包含週末／休市日。它重驗頁碼／ID／總數／查詢／來源程式 hash 與可用時間，拒絕以未來空日的掃描冒充已完成。來源一致性 hash 不是供應商簽署的歷史版本保證。

## 新舊日期與情緒模型

只新增目前最新完成、尚無情緒列且未發布的訊號日期。已保存或已發布日期不得重新掃描生成新的分數或均值；新掃描遇到這些舊日期的文章只計入略過稽核，不寫進舊 cache。若有早於目前目標日的未觀測歷史缺日，新流程明確等待，不自動回填該缺日新聞。第一次啟動晚於 12/07 且缺 12/07 時也不會偷偷補齊。

跨午夜時，目標日仍由原 15:00 guard 選定。若在較晚日才取得目標日文章，時間保留真正晚取得時刻，並沿用原追蹤器不補發舊訊號的限制；不能宣稱前一天已可用。13:30 後發布歸下一 XTAI 的既有規則保持不變。取得與評分完成須早於真正決策，不能只拿發布時間認證。

情緒使用原 `IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment`、原標題＋摘要截斷／token／四位小數及 `P(positive)-P(negative)`。checkpoint 固定為既有正式 provenance 已保存的 `7c257c5cde3225d0789acfa8d67eb043289b0295`；不採遠端可變 `main`。已提前觀測且歸入未來訊號的 cache 列保留原 bytes、分數、首次取得與可用時間。若這些列缺可核實 provenance、checkpoint 不一致或晚於決策可用，拒絕認證新訊號，不能重評舊列洗白。

## 正式入口與驗收範圍

正式共享 worker、同步 snapshot 與未凍結的 V2.11 daily wrapper 明示使用新取得路徑。原凍結的 `scripts/news_update.py`、`experiments/v2/v211_market.py` 等 13 個 inference source 和原 bundle manifest 保留原 bytes。直接執行舊 `scripts.news_update` CLI、`python -m experiments.v2.v211`，或直接呼叫凍結的 `v211_market.update_market` API，仍屬 legacy 路徑，沒有 v2 頁碼資格。正式新日期使用 `daily-lstm.yml`，或已守門的 `scripts.run_model`／`experiments.v2.v211_daily`；不能以原 bundle hash 宣稱新取得程式也已被舊 manifest 認證。

2026-12-07 起，正式來源／個別模型入口即使看見完整數值列，也須有新契約的完整頁碼證據才可接受新聞來源。模型 hash 驗證、未來資料 guard、成熟標籤與成交日期限制仍獨立執行。測試與完整 workflow 通過只代表已驗的修補及保存流程；12/04 已知缺口仍須揭露，12/07 的真實新來源與預測亦須等當日實際執行後讀回，不能預先宣稱完成。
