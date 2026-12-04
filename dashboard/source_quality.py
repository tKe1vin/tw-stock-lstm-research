"""Read-only, date-scoped overlays for retained source-quality corrections."""
from __future__ import annotations

from pathlib import Path

from scripts.news_source_quality import REPORTS, SourceQualityError, read_disclosure

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/tKe1vin/tw-stock-lstm-research/blob/main/"


def load_source_quality(day=None, *, root=ROOT):
    """No correction for one date may be carried over as another date's result."""
    if day is not None:
        return read_disclosure(root, str(day))
    folder = Path(root) / REPORTS
    days = sorted((path.parent.name for path in folder.glob("????-??-??/status.json")), reverse=True)
    return [read_disclosure(root, day) for day in days]


def render_source_quality(*, root=ROOT):
    import streamlit as st

    try:
        disclosures = load_source_quality(root=root)
    except (SourceQualityError, OSError) as exc:
        st.warning("新聞來源更正側錄無法驗證；不可將舊完成標記當成完整來源認證。")
        st.caption(str(exc))
        return
    for item in disclosures:
        st.warning(
            f"{item['data_date']}新聞來源不完整｜API實際每頁{item['provider_per_page']}篇，"
            f"原掃描漏掉第二頁{item['omitted_article_count']}篇。已發預測保留原值，"
            "只代表當時取得的部分新聞；無匹配新聞的三股不能認證為確實無新聞。"
        )
        st.caption(
            f"缺頁於{item['audit_observed_at']}才獨立觀察，晚於當日決策；"
            "沒有回填情緒或改寫舊訊號。此更正只針對上述資料日；其他缺頁碼證據的歷史為未驗證。 "
            f"[查看完整揭露]({GITHUB}{REPORTS}/{item['data_date']}/summary.md)"
        )
