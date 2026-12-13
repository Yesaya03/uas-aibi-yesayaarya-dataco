"""Dashboard & prediksi risiko keterlambatan pengiriman DataCo.

Jalankan dari folder proyek:  streamlit run app/app.py
"""
import json
from datetime import date, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).parent
MODE_ORDER = ["Same Day", "First Class", "Second Class", "Standard Class"]
CURRENT_SLA = {"Same Day": 0, "First Class": 1, "Second Class": 2, "Standard Class": 4}

st.set_page_config(page_title="DataCo - Risiko Keterlambatan", page_icon="🚚", layout="wide")


@st.cache_data
def load_data():
    return pd.read_parquet(APP_DIR / "app_data.parquet")


@st.cache_resource
def load_model():
    meta = json.loads((APP_DIR / "model_meta.json").read_text())
    return joblib.load(APP_DIR / "model.joblib"), meta


df = load_data()
model, meta = load_model()
THRESH = meta["threshold"]
CAT, NUM = meta["features_cat"], meta["features_num"]

# ---------------- Sidebar: filter interaktif ----------------
st.sidebar.header("Filter data")
dmin, dmax = df["order_dt"].min().date(), df["order_dt"].max().date()
d_range = st.sidebar.date_input("Periode pesanan", (dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(d_range, (tuple, list)) and len(d_range) == 2:
    d0, d1 = d_range
else:
    d0, d1 = dmin, dmax
markets = st.sidebar.multiselect("Market", sorted(df["Market"].unique()), default=sorted(df["Market"].unique()))
modes = st.sidebar.multiselect("Shipping Mode", MODE_ORDER, default=MODE_ORDER)
depts = st.sidebar.multiselect("Department", sorted(df["Department Name"].unique()),
                               default=sorted(df["Department Name"].unique()))
st.sidebar.caption("Data: DataCo Smart Supply Chain (Kaggle). Pesanan batal/fraud tidak disertakan. "
                   "Unit = baris item pesanan.")

f = df[(df["order_dt"].dt.date >= d0) & (df["order_dt"].dt.date <= d1) & df["Market"].isin(markets)
       & df["Shipping Mode"].isin(modes) & df["Department Name"].isin(depts)]

st.title("🚚 DataCo: Dashboard & Prediksi Risiko Keterlambatan Pengiriman")
if f.empty:
    st.warning("Tidak ada data untuk kombinasi filter ini.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Dashboard KPI", "🎯 Simulasi SLA", "🔮 Prediksi Pesanan", "📋 Prioritas Pesanan", "ℹ️ Tentang Model"])

# ---------------- Tab 1: KPI ----------------
with tab1:
    late_rate = f["Late_delivery_risk"].mean()
    sales_total = f["Order Item Total"].sum()
    sales_late = f.loc[f["Late_delivery_risk"] == 1, "Order Item Total"].sum()
    gap = (f["days_real"] - f["days_scheduled"]).mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("On-Time Delivery Rate", f"{1 - late_rate:.1%}")
    c2.metric("Tingkat terlambat", f"{late_rate:.1%}")
    c3.metric(f"Penjualan terlambat ({sales_late / sales_total:.1%} dari total)", f"${sales_late / 1e6:,.2f} jt")
    c4.metric("Rata-rata SLA gap", f"{gap:+.2f} hari", help="Hari aktual - hari dijanjikan")
    st.caption(f"{len(f):,} item pesanan · {f['Order Id'].nunique():,} pesanan · {d0:%d %b %Y} – {d1:%d %b %Y}")

    a, b = st.columns(2)
    by_mode = (f.groupby("Shipping Mode").agg(terlambat=("Late_delivery_risk", "mean"), n=("Late_delivery_risk", "size"),
                                              janji=("days_scheduled", "first"), aktual=("days_real", "mean"))
                 .reindex([m for m in MODE_ORDER if m in f["Shipping Mode"].unique()]).reset_index())
    fig = px.bar(by_mode, x="Shipping Mode", y="terlambat", text=by_mode["terlambat"].map("{:.0%}".format),
                 hover_data={"n": ":,", "janji": True, "aktual": ":.2f"}, color="Shipping Mode",
                 title="Tingkat keterlambatan per Shipping Mode")
    fig.update_layout(yaxis_tickformat=".0%", showlegend=False, yaxis_range=[0, 1.05])
    a.plotly_chart(fig, width="stretch")

    mon = f.set_index("order_dt").resample("MS").agg(terlambat=("Late_delivery_risk", "mean"),
                                                     volume=("Late_delivery_risk", "size")).reset_index()
    fig2 = go.Figure()
    fig2.add_bar(x=mon["order_dt"], y=mon["volume"], name="Volume", marker_color="#B0C4DE", yaxis="y")
    fig2.add_scatter(x=mon["order_dt"], y=mon["terlambat"], name="Tingkat terlambat", yaxis="y2",
                     line=dict(color="#C44E52"))
    fig2.update_layout(title="Tren bulanan", yaxis=dict(title="Volume"),
                       yaxis2=dict(title="Terlambat", overlaying="y", side="right", tickformat=".0%", range=[0, 1]),
                       legend=dict(orientation="h", y=-0.2))
    b.plotly_chart(fig2, width="stretch")

    reg = (f.groupby("Order Region").agg(terlambat=("Late_delivery_risk", "mean"), n=("Late_delivery_risk", "size"))
             .query("n >= 100").sort_values("terlambat").reset_index())
    fig3 = px.bar(reg, x="terlambat", y="Order Region", orientation="h", hover_data={"n": ":,"},
                  title="Tingkat keterlambatan per region tujuan (min. 100 item)")
    fig3.update_layout(xaxis_tickformat=".0%", height=520)
    st.plotly_chart(fig3, width="stretch")

# ---------------- Tab 2: Simulasi SLA ----------------
with tab2:
    st.subheader("Bagaimana jika janji hari kirim (SLA) disesuaikan?")
    st.write("Simulasi memakai distribusi hari kirim **aktual** historis (sesuai filter) untuk menghitung ulang "
             "tingkat keterlambatan jika janji per moda diubah.")
    cols = st.columns(4)
    new_sla = {m: cols[i].number_input(f"{m} (saat ini {CURRENT_SLA[m]} hr)", 0, 7, CURRENT_SLA[m], key=f"sla_{m}")
               for i, m in enumerate(MODE_ORDER)}
    late_now = f["days_real"] > f["Shipping Mode"].map(CURRENT_SLA)
    late_new = f["days_real"] > f["Shipping Mode"].map(new_sla)
    k1, k2, k3 = st.columns(3)
    k1.metric("OTD saat ini", f"{1 - late_now.mean():.1%}")
    k2.metric("OTD skenario", f"{1 - late_new.mean():.1%}", f"{(late_now.mean() - late_new.mean()) * 100:+.1f} poin")
    k3.metric("Penjualan terlambat skenario",
              f"${f.loc[late_new, 'Order Item Total'].sum() / 1e6:,.2f} jt",
              f"{(f.loc[late_new, 'Order Item Total'].sum() - f.loc[late_now, 'Order Item Total'].sum()) / 1e6:+,.2f} jt",
              delta_color="inverse")
    comp = pd.DataFrame({"Shipping Mode": f["Shipping Mode"], "Saat ini": late_now, "Skenario": late_new}) \
             .groupby("Shipping Mode").mean().reindex([m for m in MODE_ORDER if m in modes]).reset_index() \
             .melt(id_vars="Shipping Mode", var_name="Kondisi", value_name="Tingkat terlambat")
    fig4 = px.bar(comp, x="Shipping Mode", y="Tingkat terlambat", color="Kondisi", barmode="group",
                  text=comp["Tingkat terlambat"].map("{:.0%}".format))
    fig4.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1.05])
    st.plotly_chart(fig4, width="stretch")
    st.info("Trade-off: janji yang lebih panjang menaikkan OTD tetapi dapat mengurangi daya tarik moda premium. "
            "Keputusan akhir ada pada manajemen.")

# ---------------- Tab 3: Prediksi ----------------
with tab3:
    st.subheader("Skor risiko keterlambatan untuk pesanan baru")
    st.caption("Hanya memakai informasi yang tersedia saat pesanan dibuat (sebelum pengiriman).")
    cats = meta["categories"]
    with st.form("pred"):
        a, b, c = st.columns(3)
        mode = a.selectbox("Shipping Mode", MODE_ORDER, index=3)
        market = a.selectbox("Market", cats["Market"])
        region = a.selectbox("Order Region", sorted(df.loc[df["Market"] == market, "Order Region"].unique()))
        country = a.selectbox("Order Country", sorted(df.loc[df["Order Region"] == region, "Order Country"].unique()))
        ptype = b.selectbox("Tipe pembayaran", cats["Type"])
        seg = b.selectbox("Customer Segment", cats["Customer Segment"])
        dept = b.selectbox("Department", cats["Department Name"])
        cat = b.selectbox("Category", sorted(df.loc[df["Department Name"] == dept, "Category Name"].unique()))
        qty = c.number_input("Jumlah item", 1, 5, 1)
        price = c.number_input("Harga produk ($)", 1.0, 2000.0, 59.99)
        disc = c.slider("Diskon", 0.0, 0.25, 0.05, 0.01)
        profit = c.slider("Profit ratio", -2.75, 0.5, 0.12, 0.01)
        items_in_order = c.number_input("Jumlah baris item dalam pesanan", 1, 5, 1)
        d_ord = a.date_input("Tanggal pesanan", date(2017, 12, 1))
        t_ord = b.time_input("Jam pesanan", time(10, 0))
        go_btn = st.form_submit_button("Hitung risiko", type="primary")
    if go_btn:
        total = qty * price * (1 - disc)
        row = pd.DataFrame([{
            "Shipping Mode": mode, "Market": market, "Order Region": region, "Order Country": country, "Type": ptype,
            "Customer Segment": seg, "Department Name": dept, "Category Name": cat,
            "Order Item Quantity": qty, "Order Item Product Price": price, "Order Item Discount Rate": disc,
            "Order Item Total": total, "Order Item Profit Ratio": profit,
            "order_dow": d_ord.weekday(), "order_hour": t_ord.hour, "order_month": d_ord.month,
            "is_weekend": int(d_ord.weekday() >= 5), "is_domestic": int(country in ("Estados Unidos", "Puerto Rico")),
            "items_in_order": items_in_order, "order_value": total * items_in_order}])[CAT + NUM]
        p = float(model.predict_proba(row)[:, 1][0])
        base = df.loc[(df["Shipping Mode"] == mode) & (df["is_test_period"] == 0), "Late_delivery_risk"].mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilitas terlambat (model)", f"{p:.1%}")
        m2.metric("Rata-rata historis moda ini", f"{base:.1%}")
        m3.metric(f"Keputusan (ambang {THRESH})", "⚠️ Berisiko" if p >= THRESH else "✅ Aman")
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                                       gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#C44E52" if p >= THRESH else "#55A868"},
                                              "threshold": {"line": {"color": "black", "width": 3}, "value": THRESH * 100}}))
        gauge.update_layout(height=260, margin=dict(t=20, b=10))
        st.plotly_chart(gauge, width="stretch")
        if mode == "Same Day":
            st.info("Pola historis: pesanan Same Day sebelum pukul 12.00 selalu tepat waktu, "
                    "sedangkan pukul 12.00 ke atas selalu terlambat (cut-off tersembunyi).")
        if mode == "First Class":
            st.warning("First Class secara historis selalu tiba 2 hari (janji 1 hari), sehingga hampir pasti terlambat.")

# ---------------- Tab 4: Prioritas ----------------
with tab4:
    st.subheader("Daftar prioritas tindakan proaktif")
    st.caption("Pesanan pada periode uji (≥ 1 Jul 2017) yang tidak dipakai melatih model, diurutkan dari skor risiko tertinggi.")
    tp = f[f["is_test_period"] == 1]
    if tp.empty:
        st.info("Filter periode tidak mencakup periode uji (≥ 1 Jul 2017).")
    else:
        orders = (tp.groupby("Order Id").agg(tanggal=("order_dt", "first"), moda=("Shipping Mode", "first"),
                                             market=("Market", "first"), negara=("Order Country", "first"),
                                             nilai=("Order Item Total", "sum"), skor_risiko=("risk_score", "max"),
                                             aktual_terlambat=("Late_delivery_risk", "max"))
                    .sort_values(["skor_risiko", "nilai"], ascending=False).reset_index())
        pct = st.slider("Porsi pesanan yang ditindak (%)", 5, 100, 20, 5)
        n = max(1, int(len(orders) * pct / 100))
        top = orders.head(n)
        caught = top["aktual_terlambat"].sum() / max(1, orders["aktual_terlambat"].sum())
        q1, q2, q3 = st.columns(3)
        q1.metric("Pesanan ditindak", f"{n:,} dari {len(orders):,}")
        q2.metric("Pesanan terlambat yang tertangkap", f"{caught:.1%}")
        q3.metric("Presisi daftar", f"{top['aktual_terlambat'].mean():.1%}")
        st.dataframe(top.head(200).style.format({"nilai": "${:,.2f}", "skor_risiko": "{:.1%}"}),
                     width="stretch", height=380)
        st.download_button("Unduh daftar (CSV)", top.to_csv(index=False).encode(), "prioritas_pesanan.csv", "text/csv")

# ---------------- Tab 5: Tentang model ----------------
with tab5:
    st.subheader(f"Model: {meta['model']}")
    st.write(f"Dilatih pada pesanan sebelum **{meta['cutoff']}**, diuji pada pesanan sesudahnya (out-of-time). "
             f"Ambang keputusan **{THRESH}** dipilih agar recall kelas terlambat ≥ 0,80 pada validasi silang.")
    st.dataframe(pd.DataFrame(meta["test_metrics"]).set_index("model"), width="stretch")
    st.json(meta["best_at_threshold"])
    st.warning("Catatan jujur: setelah kolom yang membocorkan informasi pasca-pengiriman dibuang, model hanya sedikit "
               "lebih baik daripada baseline 'tebak dari Shipping Mode'. Perbaikan terbesar datang dari kalibrasi SLA.")
