"""Giao diện ngoại tuyến. Từ gốc repo: python -m streamlit run src/app/streamlit_app.py"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
st.set_page_config(page_title="Nhịp nghe · Daily Replay", layout="wide")

CONFIG = ROOT / "config.yaml"
with CONFIG.open(encoding="utf-8-sig") as stream:
    CFG = yaml.safe_load(stream)

OUT = ROOT / CFG["paths"]["outputs"]
START, END = CFG["replay"]["replay_start"], CFG["replay"]["replay_end"]
WINDOW = CFG["eval"]["W"]
PRIMARY = CFG["model"]["mode"]
MODES = CFG["model"]["modes"]
FILES = [OUT / name for name in ("demo_recs.json", "demo_history.parquet", "metrics_by_day.csv")]
EXTRA = {mode: OUT / f"metrics_by_day_{mode}.csv" for mode in MODES if mode != PRIMARY}


def _generate_mock_data():
    """Chỉ tạo lượt nghe giả. Gợi ý và chỉ số đều chạy qua replay thật trên mẫu nhỏ."""
    from copy import deepcopy

    from src.pipeline.make_demo_data import make_demo_data
    from src.pipeline.replay import get_backend

    cfg = deepcopy(CFG)
    cfg["model"].update(f=8, n_iter=3, retrain_iter=2)
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    # Mỗi nhóm có xác suất quay lại danh sách yêu thích khác nhau.
    for u in range(3 * cfg["demo"]["per_group"]):
        rate = (0.15, 0.56, 0.91)[u // cfg["demo"]["per_group"]]
        favorites = rng.choice(150, 12, replace=False)
        for day in range(START - 14, cfg["time"]["test_end"] + 1):
            if day not in (START, START + 1, START + 2) and rng.random() < 0.18:
                continue
            for pos in range(int(rng.integers(5, 12))):
                track = int(rng.choice(favorites) if rng.random() < rate else rng.integers(150))
                rows.append((u, track, day, day * 86400 + pos * 210, u * 1000 + day, track // 3))
    ev = pd.DataFrame(
        rows, columns=["user_idx", "track_idx", "day_index", "ts", "session_id", "art_id"]
    )
    return make_demo_data(ev, cfg, get_backend(local_only=True))


@st.cache_data(show_spinner="Đang chuẩn bị lịch sử và gợi ý theo ngày…")
def load_all(signature):
    """Đổi khóa cache khi file thật xuất hiện, bị thay thế hoặc cấu hình đổi."""
    if not all(path.is_file() for path in FILES):
        samples, history, metrics = _generate_mock_data()
        return samples, history, metrics, True
    with FILES[0].open(encoding="utf-8") as stream:
        samples = json.load(stream)
    history = pd.read_parquet(FILES[1])
    metrics = {PRIMARY: pd.read_csv(FILES[2])}
    for mode, path in EXTRA.items():
        if path.is_file():
            metrics[mode] = pd.read_csv(path)
    if not samples or history.empty:
        raise ValueError("Bộ dữ liệu demo trống")
    return samples, history, metrics, False


def _go_to(day):
    st.session_state.day = max(START, min(END, day))


def _summary(events):
    return (
        events.groupby(["track_idx", "art_id"], dropna=False, as_index=False)
        .agg(**{"Số lượt": ("track_idx", "size"), "Ngày gần nhất": ("day_index", "max")})
        .sort_values(["Ngày gần nhất", "Số lượt", "track_idx"], ascending=[False, False, True])
    )


def _render_tracks(title, items, hits, artist):
    st.subheader(f"{title} · {len(items)}")
    if not items:
        st.caption("Không có bài trong nhóm này ở ngày đã chọn.")
        return
    table = pd.DataFrame(items)
    table.insert(1, "art_id", [artist.get(i, "—") for i in table.track_idx])
    table.insert(0, "Trúng", ["✓" if i in hits else "" for i in table.track_idx])

    def color(row):
        css = "background-color: #d1fae5; color: #064e3b; font-weight: 600" if row["Trúng"] else ""
        return [css] * len(row)

    st.dataframe(
        table.style.apply(color, axis=1).format({"score": "{:.4f}"}),
        hide_index=True,
        height=min(455, 38 + 35 * len(table)),
    )


def main():
    paths = [CONFIG, *FILES, *EXTRA.values()]
    signature = tuple(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else (str(p), 0, 0)
        for p in paths
    )
    try:
        samples, history, tables, mock = load_all(signature)
    except (ValueError, KeyError, OSError) as exc:
        st.error(f"Không đọc được bộ demo. Hãy kiểm tra đầu ra của script 06. Chi tiết: {exc}")
        st.stop()

    if "art_id" not in history:
        history["art_id"] = "—"
    else:
        history["art_id"] = history.art_id.astype("string").fillna("—")
    groups = (
        history.groupby("user_idx").repeat_group.first().to_dict()
        if "repeat_group" in history
        else {}
    )
    if "day" not in st.session_state:
        st.session_state.day = START

    with st.sidebar:
        st.title("Nhịp nghe")
        st.caption("DAILY REPLAY  /  MLDM")
        user = st.selectbox(
            "Người dùng mẫu · user_idx",
            sorted(samples, key=int),
            format_func=lambda u: (
                f"{u}  ·  Lặp {groups[int(u)].lower()}" if int(u) in groups else str(u)
            ),
        )
        model = st.selectbox("Mô hình", ["popularity", "als"], index=1)
        mode = st.selectbox("Chế độ trọng số", MODES, index=MODES.index(PRIMARY))
        if model == "popularity":
            st.caption("Độ phổ biến không thay đổi theo trọng số ALS.")
        st.divider()
        st.button(
            "Chạy ngày kế tiếp",
            type="primary",
            on_click=_go_to,
            args=(st.session_state.day + 1,),
            disabled=st.session_state.day >= END,
        )
        st.button("Về ngày đầu", on_click=_go_to, args=(START,))
        day = st.slider("Ngày T", START, END, key="day")
        st.caption(f"Quan sát đến hết ngày {day}. Đối chiếu ngày {day + 1}–{day + WINDOW}.")

    st.title("Gợi ý nhạc hằng ngày")
    if mock:
        st.warning(
            "DỮ LIỆU GIẢ LẬP · Chưa đủ ba tệp đầu ra. Chỉ số bên dưới chỉ dùng để thử giao diện."
        )
    elif "uses_reference" in history and history.uses_reference.any():
        st.warning(
            "Replay có dùng hàm tham chiếu của D vì một số mô-đun chưa đầy đủ. "
            "Xem replay.log trước khi sử dụng số liệu trong báo cáo."
        )
    st.caption(
        "Dữ liệu đã ẩn danh, không có tên bài hát. Chỉ hiển thị track_idx và art_id. "
        "Dấu — cho biết thiếu mã nghệ sĩ. Đây là mô phỏng ngoại tuyến."
    )
    try:
        current = samples[user][str(day)][model][mode]
    except KeyError:
        st.error("Thiếu gợi ý cho lựa chọn này. Hãy tạo lại dữ liệu bằng script 06.")
        st.stop()
    metrics = tables.get(mode, tables[PRIMARY])
    today = metrics.loc[(metrics["T"] == day) & (metrics.model == model)]
    if today.empty:
        st.error("Thiếu thống kê cho ngày và mô hình đang chọn.")
        st.stop()
    left, center, right = st.columns(3)
    left.metric("Ngày T", day)
    center.metric("Người dùng hoạt động", f"{int(today.iloc[0].active_users):,}")
    right.metric("Cập nhật fold-in", f"{int(today.iloc[0].fold_in_count):,}")

    events = history.loc[history.user_idx == int(user)]
    past = events.loc[events.day_index <= day]
    future = events.loc[events.day_index.between(day + 1, day + WINDOW)]
    actual = set(future.track_idx)
    recommended = {r["track_idx"] for g in ("fam", "new") for r in current[g]}
    hits = recommended & actual
    known = history.loc[(history.day_index <= day) & (history.art_id != "—")]
    artist = known.drop_duplicates("track_idx").set_index("track_idx").art_id.to_dict()

    st.subheader("Lịch sử nghe gần đây")
    if past.empty:
        st.info("Chưa có lịch sử. Dùng các bài phổ biến gần đây.")
    else:
        st.caption(
            f"{len(past):,} lượt nghe · {past.track_idx.nunique():,} bài khác nhau đến hết ngày {day}."
        )
        st.dataframe(_summary(past), hide_index=True, height=214)

    st.divider()
    st.subheader(f"Đối chiếu {WINDOW} ngày sau · Ngày {day + 1}–{day + WINDOW}")
    a, b, c = st.columns(3)
    a.metric("Lượt nghe thực tế", len(future))
    b.metric("Bài khác nhau", len(actual))
    c.metric("Bài đoán trúng", f"{len(hits)} / {len(recommended)}")
    st.caption(
        "✓ Màu xanh đánh dấu bài người dùng đã nghe trong cửa sổ đối chiếu. "
        "Điểm bài quen và bài mới có thể khác thang đo."
    )
    left, right = st.columns(2)
    with left:
        _render_tracks("Bài quen", current["fam"], hits, artist)
    with right:
        _render_tracks("Bài mới", current["new"], hits, artist)
    with st.expander(f"Chi tiết các bài đã nghe trong {WINDOW} ngày sau"):
        if future.empty:
            st.info("Không có lượt nghe trong khoảng này.")
        else:
            details = _summary(future)
            details["Đoán trúng"] = details.track_idx.isin(hits)
            st.dataframe(details, hide_index=True)

    st.divider()
    st.subheader("Hiệu quả theo ngày")
    group = st.radio(
        "Nhóm mục tiêu",
        ["new", "fam"],
        horizontal=True,
        format_func=lambda g: "Bài mới" if g == "new" else "Bài quen",
    )
    if mode not in tables:
        st.info(f"Thiếu CSV cho {mode}. Biểu đồ và thống kê ngày đang dùng {PRIMARY}.")
    st.caption(
        f"Trung bình trên người dùng có mục tiêu trong nhóm · "
        f"ALS {mode if mode in tables else PRIMARY} · Ngày {START}–{END}"
    )
    for col, metric in zip(st.columns(2), ("Recall@20", "NDCG@20")):
        part = metrics.loc[(metrics.group == group) & (metrics.metric == metric)]
        chart = part.pivot(index="T", columns="model", values="value").sort_index()
        with col:
            st.markdown(f"**{metric}**")
            if chart.dropna(how="all").empty:
                st.caption("Chưa có mục tiêu để tính chỉ số.")
            else:
                st.line_chart(chart, height=275, x_label="Ngày T", y_label=metric)


if __name__ == "__main__":
    main()
