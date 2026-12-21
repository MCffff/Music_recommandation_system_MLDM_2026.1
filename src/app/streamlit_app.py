"""Giao diện ngoại tuyến. Từ gốc repo: python -m streamlit run src/app/streamlit_app.py"""

from __future__ import annotations

import json
import sys
from hashlib import file_digest
from pathlib import Path

import pandas as pd
import streamlit as st

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_config, resolve_path

st.set_page_config(page_title="Nhịp nghe · Daily Replay", layout="wide")
CFG = load_config()
OUT = resolve_path(CFG["paths"]["outputs"])
FILES = [OUT / name for name in ("demo_recs.json", "demo_history.parquet", "metrics_by_day.csv")]
MARKER = OUT / "demo_manifest.json"


@st.cache_data(show_spinner="Đang đọc kết quả replay…")
def load_all(signature):
    with FILES[0].open(encoding="utf-8") as stream:
        samples = json.load(stream)
    history = pd.read_parquet(FILES[1])
    if not samples or history.empty:
        raise ValueError("Bộ dữ liệu demo trống")
    if MARKER.is_file():
        manifest = json.loads(MARKER.read_text(encoding="utf-8"))
        for path in [*FILES, *sorted(OUT.glob("metrics_by_day_*.csv"))]:
            expected = manifest.get("sha256", {}).get(path.name)
            if expected:
                with path.open("rb") as stream:
                    if file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(
                            f"{path.name} không khớp. Tải lại sau khi script 06 chạy xong."
                        )
    else:
        # Các tệp của bản cũ không lưu nguồn đầu vào nên không tự nhận là mẫu chính.
        first = next(iter(next(iter(samples.values())).values()))
        manifest = {
            "split": "unknown",
            "start": CFG["replay"]["replay_start"],
            "end": CFG["replay"]["replay_end"],
            "W": CFG["eval"]["W"],
            "K_list": CFG["eval"]["K_list"],
            "primary": CFG["model"]["mode"],
            "models": [m for m in ("popularity", "als") if first.get(m)],
            "modes": list(first.get("als") or first["popularity"]),
            "references": [],
        }
    primary = manifest["primary"]
    modes = manifest["modes"]
    tables = {}
    for mode in modes:
        if mode not in ("freq_recency", "freq", "binary"):
            raise ValueError("Mode không hợp lệ")
        path = FILES[2] if mode == primary else OUT / f"metrics_by_day_{mode}.csv"
        frame = pd.read_csv(path)
        keys = ["T", "model", "group", "metric"]
        if frame.duplicated(keys).any():
            raise ValueError(f"{path.name} có dòng trùng")
        for name in manifest["models"]:
            days = set(frame.loc[frame.model == name, "T"])
            if days != set(range(manifest["start"], manifest["end"] + 1)):
                raise ValueError(f"{path.name} thiếu ngày hoặc sai mô hình {name}")
        tables[mode] = frame
    if manifest["split"] == "test":
        if not 20 <= len(samples) <= 50 or manifest["references"]:
            raise ValueError("Số người dùng hoặc nguồn mô hình không hợp lệ")
        required = {str(i) for i in range(manifest["start"], manifest["end"] + 1)}
        for by_day in samples.values():
            if set(by_day) != required or any(
                set(x) != set(manifest["models"]) for x in by_day.values()
            ):
                raise ValueError("Thiếu ngày hoặc mô hình trong dữ liệu trình diễn")
    if "art_id" not in history:
        history["art_id"] = "—"
    else:
        history["art_id"] = history.art_id.astype("string").fillna("—")
    return samples, history, tables, manifest


def _go_to(day):
    st.session_state.day = day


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
    if "rank" in table:
        table = table[["rank", "track_idx"]].rename(columns={"rank": "Hạng"})
    if artist:
        table["art_id"] = [artist.get(i, "—") for i in table.track_idx]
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
    missing = [path.name for path in FILES if not path.is_file()]
    if missing:
        st.title("Nhịp nghe")
        st.info("Chưa có kết quả replay. Còn thiếu " + ", ".join(missing))
        st.caption("Dùng đủ bộ demo của lần replay đã khóa, gồm JSON, Parquet, CSV và manifest.")
        st.stop()
    try:
        paths = [
            resolve_path("config.yaml"),
            *FILES,
            MARKER,
            *sorted(OUT.glob("metrics_by_day_*.csv")),
        ]
        signature = tuple(
            (str(p), p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else (str(p), 0, 0)
            for p in paths
        )
        samples, history, tables, manifest = load_all(signature)
    except (ValueError, KeyError, OSError, StopIteration) as exc:
        st.error(f"Không đọc được bộ demo. Hãy kiểm tra đầu ra của script 06. Chi tiết: {exc}")
        st.stop()
    start, end, window = manifest["start"], manifest["end"], manifest["W"]
    modes, models = list(tables), manifest["models"]
    primary = manifest["primary"]
    groups = (
        history.groupby("user_idx").repeat_group.first().to_dict()
        if "repeat_group" in history
        else {}
    )
    if "day" not in st.session_state or not start <= st.session_state.day <= end:
        st.session_state.day = start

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
        labels = {
            "als": "ALS",
            "als_rerank": "ALS + rerank",
            "random": "Ngẫu nhiên",
            "recent_popularity": "Phổ biến gần đây",
            "pure_repeat": "Nghe lặp",
            "item_knn": "Item-kNN",
        }
        default = "als_rerank" if "als_rerank" in models else "als"
        model = st.selectbox(
            "Mô hình",
            models,
            index=models.index(default) if default in models else 0,
            format_func=lambda m: labels.get(m, m),
        )
        mode = st.selectbox(
            "Chế độ trọng số", modes, index=modes.index(primary), disabled=len(modes) == 1
        )
        if model == "als" and len(modes) == 1 and manifest["split"] != "test":
            st.caption("Dùng --all-modes khi xuất để xem thêm các chế độ trọng số.")
        if model in ("popularity", "recent_popularity"):
            st.caption("Độ phổ biến không thay đổi theo trọng số ALS.")
        st.divider()
        st.button(
            "Chạy ngày kế tiếp",
            type="primary",
            on_click=_go_to,
            args=(st.session_state.day + 1,),
            disabled=st.session_state.day >= end,
        )
        st.button("Về ngày đầu", on_click=_go_to, args=(start,))
        day = st.slider("Ngày T", start, end, key="day") if start < end else start
        st.caption(f"Quan sát đến hết ngày {day}. Đối chiếu ngày {day + 1}–{day + window}.")

    st.title("Gợi ý nhạc hằng ngày")
    source = {
        "test": "TEST · giao thức đã khóa",
        "dev": "DEV · events_dev.parquet",
        "main": "MẪU CHÍNH · train + val + test",
    }
    refs = manifest["references"]
    if manifest["split"] in source:
        st.markdown(
            f":green-background[**{source[manifest['split']]}**]  "
            f"· {10 - len(refs)}/10 REAL · {len(samples)} người demo · T = {start}–{end}"
        )
    else:
        st.info("Dữ liệu đọc từ tệp. Bản xuất cũ chưa ghi tên mẫu.")
    if refs and "als" not in models:
        st.caption("Baseline dùng popularity_scores thật. Không gọi rerank trong lần chạy này.")
    elif "uses_reference" in history and history.uses_reference.any():
        st.warning(
            "ALS đang dùng hàm dự phòng của D. Chưa phải kết quả chính thức. " + ", ".join(refs)
        )
    if manifest["split"] == "test":
        st.caption(
            f"Gợi ý minh họa dùng seed {manifest['seed']}. Biểu đồ lấy trung bình qua các seed {manifest['seeds']}."
        )
        if model == "als_rerank":
            st.caption("Hai cột giữ hạng của một danh sách ghép. Bài quen được đặt trước bài mới.")
        elif model in ("als", "random"):
            st.caption("Bài quen và bài mới có hai bảng xếp hạng độc lập, mỗi nhóm tối đa 20 bài.")
        else:
            st.caption(
                "Mô hình chỉ xếp hạng bài quen."
                if model == "pure_repeat"
                else "Mô hình chỉ xếp hạng bài mới."
            )
    if model in ("als", "als_rerank"):
        origin = manifest.get("als_initialization", {}).get(mode)
        if origin == "checkpoint":
            st.caption(f"ALS bắt đầu từ checkpoint đã kiểm tra tại ngày {start}.")
        elif origin == "train":
            st.caption(f"ALS được huấn luyện từ lịch sử đến hết ngày {start} trong lần replay này.")
    st.caption(
        "Dữ liệu đã ẩn danh, không có tên bài hát. Bài hát được nhận diện bằng track_idx. "
        "Đây là mô phỏng ngoại tuyến."
    )
    try:
        current = samples[user][str(day)][model][mode]
    except KeyError:
        st.error("Thiếu gợi ý cho lựa chọn này. Hãy tạo lại dữ liệu bằng script 06.")
        st.stop()
    metrics = tables[mode]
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
    future = events.loc[events.day_index.between(day + 1, day + window)]
    actual = set(future.track_idx)
    recommended = {r["track_idx"] for g in ("fam", "new") for r in current[g]}
    hits = recommended & actual
    known = history.loc[(history.day_index <= day) & (history.art_id != "—")]
    artist = known.drop_duplicates("track_idx").set_index("track_idx").art_id.to_dict()

    if manifest.get("live_cache") and model in ("als", "als_rerank"):
        with st.expander("Tính trực tiếp một ngày"):
            st.caption("Tính lại cho người và ngày đang chọn. Bảng bên dưới vẫn dùng bản đã xuất.")
            if st.button("Chạy trực tiếp", key="run_live"):
                try:
                    from src.pipeline.live_day import live_day

                    with st.spinner("Đang tính gợi ý…"):
                        fresh, times = live_day(CFG, manifest, int(user), day, model, mode)
                except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
                    st.info(f"Chưa thể chạy trực tiếp. {exc}")
                else:
                    same = all(
                        [r["track_idx"] for r in fresh[g]] == [r["track_idx"] for r in current[g]]
                        for g in ("fam", "new")
                    )
                    if same:
                        st.success("Thứ tự bài trong từng nhóm khớp với bản đã xuất.")
                    else:
                        st.warning("Thứ tự bài khác bản đã xuất. Kiểm tra đầu vào và checkpoint.")
                    st.dataframe(
                        pd.DataFrame({"Bước": list(times), "ms": list(times.values())}).round(2),
                        hide_index=True,
                    )
                    for g, label in (("fam", "Bài quen"), ("new", "Bài mới")):
                        st.write(label, [r["track_idx"] for r in fresh[g]])

    st.subheader("Lịch sử nghe gần đây")
    if past.empty:
        st.info("Chưa có lịch sử ở ngày này.")
    else:
        st.caption(
            f"{len(past):,} lượt nghe · {past.track_idx.nunique():,} bài khác nhau đến hết ngày {day}."
        )
        st.dataframe(_summary(past), hide_index=True, height=214)

    st.divider()
    st.subheader(f"Đối chiếu {window} ngày sau · Ngày {day + 1}–{day + window}")
    a, b, c = st.columns(3)
    a.metric("Lượt nghe thực tế", len(future))
    b.metric("Bài khác nhau", len(actual))
    c.metric("Bài đoán trúng", f"{len(hits)} / {len(recommended)}")
    st.caption(
        "✓ Màu xanh đánh dấu bài người dùng đã nghe trong cửa sổ đối chiếu. "
        "Hạng được giữ nguyên như lúc chấm điểm."
    )
    left, right = st.columns(2)
    with left:
        _render_tracks("Bài quen", current["fam"], hits, artist)
    with right:
        _render_tracks("Bài mới", current["new"], hits, artist)
    with st.expander(f"Chi tiết các bài đã nghe trong {window} ngày sau"):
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
    cutoffs = manifest["K_list"]
    cutoff = st.radio("Top K", cutoffs, index=len(cutoffs) - 1, horizontal=True)
    st.caption(
        f"Trung bình trên người dùng có mục tiêu trong nhóm · "
        f"{'ALS ' + mode if 'als' in models else 'Popularity'} · Ngày {start}–{end}"
    )
    for col, metric in zip(st.columns(2), (f"Recall@{cutoff}", f"NDCG@{cutoff}")):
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
