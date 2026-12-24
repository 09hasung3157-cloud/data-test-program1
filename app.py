import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import pearsonr, spearmanr

st.set_page_config(page_title="자동차 사건·미세먼지 상관관계 분석", layout="wide")
st.title("자동차 사건 건수와 미세먼지(PM10) 상관관계 분석")
st.caption("2019~2025년 월별 데이터를 결합해 표와 차트로 분석합니다.")

st.sidebar.header("데이터 파일")
car_file = st.sidebar.file_uploader("자동차 사건 건수 CSV (연도 × 월 형태)", type=["csv"], key="car")
pm_file = st.sidebar.file_uploader("월별 미세먼지 CSV", type=["csv"], key="pm")

def read_csv_safely(file):
    for enc in ("utf-8-sig", "cp949", "utf-8"):
        try:
            file.seek(0)
            return pd.read_csv(file, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("CSV 인코딩을 읽을 수 없습니다.")

if car_file is None or pm_file is None:
    st.info("왼쪽 메뉴에서 자동차 사건 건수 CSV와 미세먼지 CSV 두 파일을 모두 업로드해 주세요.")
    st.stop()

car_raw = read_csv_safely(car_file)
pm_raw = read_csv_safely(pm_file)

st.subheader("1. 원본 데이터")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**자동차 사건 건수 데이터**")
    st.dataframe(car_raw, use_container_width=True)
with c2:
    st.markdown("**미세먼지 데이터**")
    st.dataframe(pm_raw, use_container_width=True)

# 자동차 데이터: 연도 열 + 1월~12월 열을 월별 세로형으로 변환
month_cols = [f"{m}월" for m in range(1, 13)]
if "연도" not in car_raw.columns:
    st.error("자동차 데이터에 '연도' 열이 없습니다.")
    st.stop()
missing_months = [m for m in month_cols if m not in car_raw.columns]
if missing_months:
    st.error(f"자동차 데이터에서 월 열을 찾을 수 없습니다: {', '.join(missing_months)}")
    st.stop()

car = car_raw.melt(
    id_vars=["연도"], value_vars=month_cols,
    var_name="월", value_name="자동차 사건 건수"
)
car["월"] = car["월"].str.replace("월", "", regex=False).astype(int)
car["연도"] = pd.to_numeric(car["연도"], errors="coerce")
car["자동차 사건 건수"] = pd.to_numeric(car["자동차 사건 건수"], errors="coerce")
car["기준월"] = pd.to_datetime(
    dict(year=car["연도"], month=car["월"], day=1), errors="coerce"
)

# 미세먼지 데이터: 연월(예: 2019.01) 또는 연도·월 열을 사용
if "미세먼지_PM10_ug_m3" not in pm_raw.columns:
    st.error("미세먼지 데이터에 '미세먼지_PM10_ug_m3' 열이 없습니다.")
    st.stop()
pm = pm_raw.copy()
pm["미세먼지 농도(μg/m³)"] = pd.to_numeric(pm["미세먼지_PM10_ug_m3"], errors="coerce")
if "연월" in pm.columns:
    pm["기준월"] = pd.to_datetime(
        pm["연월"].astype(str).str.replace(".", "-", regex=False) + "-01",
        errors="coerce"
    )
elif {"연도", "월"}.issubset(pm.columns):
    pm["기준월"] = pd.to_datetime(
        dict(year=pd.to_numeric(pm["연도"], errors="coerce"),
             month=pd.to_numeric(pm["월"], errors="coerce"), day=1),
        errors="coerce"
    )
else:
    st.error("미세먼지 데이터에는 '연월' 또는 '연도'와 '월' 열이 필요합니다.")
    st.stop()

pm = pm[["기준월", "미세먼지 농도(μg/m³)"]].dropna()
car = car[["기준월", "자동차 사건 건수"]].dropna()

# 두 자료에 공통으로 존재하는 월만 결합
data = pd.merge(car, pm, on="기준월", how="inner").sort_values("기준월")
data["연도"] = data["기준월"].dt.year
data["월"] = data["기준월"].dt.month
data["연월"] = data["기준월"].dt.strftime("%Y-%m")

if data.empty:
    st.error("두 파일에서 일치하는 월별 데이터가 없습니다. 연월 범위를 확인해 주세요.")
    st.stop()

st.subheader("2. 통합 월별 데이터")
st.dataframe(
    data[["연월", "자동차 사건 건수", "미세먼지 농도(μg/m³)"]],
    use_container_width=True, hide_index=True
)

st.subheader("3. 기초 통계")
a, b, c, d = st.columns(4)
a.metric("분석 월 수", f"{len(data):,}개월")
b.metric("평균 자동차 사건 건수", f"{data['자동차 사건 건수'].mean():,.1f}")
c.metric("평균 PM10 농도", f"{data['미세먼지 농도(μg/m³)'].mean():,.1f} μg/m³")
d.metric("분석 기간", f"{data['연월'].iloc[0]} ~ {data['연월'].iloc[-1]}")

stats = data[["자동차 사건 건수", "미세먼지 농도(μg/m³)"]].describe().T
st.dataframe(stats, use_container_width=True)

st.subheader("4. 월별 추이")
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=data["기준월"], y=data["자동차 사건 건수"],
    name="자동차 사건 건수", mode="lines+markers", yaxis="y"
))
fig.add_trace(go.Scatter(
    x=data["기준월"], y=data["미세먼지 농도(μg/m³)"],
    name="미세먼지 PM10", mode="lines+markers", yaxis="y2"
))
fig.update_layout(
    title="자동차 사건 건수와 미세먼지 월별 추이",
    xaxis_title="연월",
    yaxis=dict(title="자동차 사건 건수"),
    yaxis2=dict(title="미세먼지 농도 (μg/m³)", overlaying="y", side="right"),
    hovermode="x unified", legend=dict(orientation="h", y=1.12)
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("5. 상관관계 분석")
x = data["자동차 사건 건수"]
y = data["미세먼지 농도(μg/m³)"]
if len(data) >= 3 and x.nunique() > 1 and y.nunique() > 1:
    pearson_r, pearson_p = pearsonr(x, y)
    spearman_r, spearman_p = spearmanr(x, y)
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("피어슨 상관계수", f"{pearson_r:.3f}")
    r2.metric("피어슨 p-value", f"{pearson_p:.4f}")
    r3.metric("스피어만 상관계수", f"{spearman_r:.3f}")
    r4.metric("스피어만 p-value", f"{spearman_p:.4f}")

    if abs(pearson_r) < 0.2:
        strength = "매우 약한"
    elif abs(pearson_r) < 0.4:
        strength = "약한"
    elif abs(pearson_r) < 0.6:
        strength = "중간 정도의"
    elif abs(pearson_r) < 0.8:
        strength = "강한"
    else:
        strength = "매우 강한"
    direction = "양(+)의" if pearson_r > 0 else "음(-)의"
    st.write(f"**해석:** 피어슨 상관계수 기준으로 두 변수 사이에는 {strength} {direction} 상관관계가 관찰됩니다.")
    if pearson_p < 0.05:
        st.write("p-value가 0.05보다 작아 통계적으로 유의한 상관관계로 볼 수 있습니다.")
    else:
        st.write("p-value가 0.05 이상이므로 통계적으로 유의하다고 보기 어렵습니다.")
    st.caption("상관관계는 인과관계를 의미하지 않습니다. 계절성, 추세, 교통량, 기상 등 다른 요인의 영향도 고려해야 합니다.")

    scatter = px.scatter(
        data, x="자동차 사건 건수", y="미세먼지 농도(μg/m³)",
        trendline="ols", hover_name="연월",
        title="자동차 사건 건수와 PM10 농도의 관계",
        labels={"자동차 사건 건수": "자동차 사건 건수",
                "미세먼지 농도(μg/m³)": "미세먼지 PM10 (μg/m³)"}
    )
    st.plotly_chart(scatter, use_container_width=True)
else:
    st.warning("상관관계를 계산하려면 공통 데이터가 3개월 이상이고 두 변수에 변동이 있어야 합니다.")

st.subheader("6. 연도별 평균 비교")
yearly = data.groupby("연도", as_index=False).agg(
    평균_자동차_사건=("자동차 사건 건수", "mean"),
    평균_PM10=("미세먼지 농도(μg/m³)", "mean")
)
st.dataframe(yearly, use_container_width=True, hide_index=True)

year_fig = go.Figure()
year_fig.add_bar(x=yearly["연도"], y=yearly["평균_자동차_사건"], name="평균 자동차 사건 건수")
year_fig.add_scatter(x=yearly["연도"], y=yearly["평균_PM10"], name="평균 PM10", yaxis="y2", mode="lines+markers")
year_fig.update_layout(
    title="연도별 평균 비교", xaxis_title="연도",
    yaxis=dict(title="평균 자동차 사건 건수"),
    yaxis2=dict(title="평균 PM10 (μg/m³)", overlaying="y", side="right"),
    legend=dict(orientation="h", y=1.12)
)
st.plotly_chart(year_fig, use_container_width=True)

csv = data[["연월", "자동차 사건 건수", "미세먼지 농도(μg/m³)"]].to_csv(index=False).encode("utf-8-sig")
st.download_button("통합 분석 데이터 CSV 다운로드", csv, "자동차사건_PM10_통합데이터.csv", "text/csv")
