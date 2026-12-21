import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import pearsonr, spearmanr
from pathlib import Path

st.set_page_config(page_title="월별 데이터 상관관계 분석", page_icon="📊", layout="wide")
st.title("📊 월별 데이터 통합 및 상관관계 분석")
st.caption("연도·월 기준으로 두 CSV를 결합하고 추이와 상관관계를 분석합니다.")

DEFAULT_A = Path(__file__).with_name("20251231_aligned.csv")
DEFAULT_B = Path(__file__).with_name("korea_monthly_pm10_201901_202512.csv")

@st.cache_data
def load_csv(file, path):
    if file is not None:
        return pd.read_csv(file)
    if path.exists():
        return pd.read_csv(path)
    return None

with st.sidebar:
    st.header("데이터 파일")
    file_a = st.file_uploader("첫 번째 데이터 CSV", type="csv", key="a")
    file_b = st.file_uploader("두 번째 데이터 CSV", type="csv", key="b")
    st.caption("업로드하지 않으면 app.py와 같은 폴더의 기본 CSV 파일을 사용합니다.")

df_a = load_csv(file_a, DEFAULT_A)
df_b = load_csv(file_b, DEFAULT_B)
if df_a is None or df_b is None:
    st.error("두 CSV 파일을 모두 업로드하거나 app.py와 같은 폴더에 저장해 주세요.")
    st.stop()

# 첫 번째 파일: 연도 + 월별 열(예: 1월, 2월...)을 긴 형태로 변환
if "연도" not in df_a.columns:
    st.error("첫 번째 CSV에 '연도' 열이 없습니다.")
    st.stop()
month_cols = [c for c in df_a.columns if str(c).strip().endswith("월")]
if not month_cols:
    st.error("첫 번째 CSV에서 '1월', '2월'과 같은 월별 열을 찾지 못했습니다.")
    st.stop()

value_name = "자동차_교통사고_건수"
a_long = df_a.melt(id_vars=["연도"], value_vars=month_cols,
                   var_name="월_원본", value_name=value_name)
a_long["연도"] = pd.to_numeric(a_long["연도"], errors="coerce")
a_long["월"] = pd.to_numeric(a_long["월_원본"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
a_long[value_name] = pd.to_numeric(a_long[value_name], errors="coerce")
a_long = a_long.dropna(subset=["연도", "월", value_name])
a_long["연도"] = a_long["연도"].astype(int)
a_long["월"] = a_long["월"].astype(int)

# 두 번째 파일의 필수 열 확인
required_b = {"연도", "월", "미세먼지_PM10_ug_m3"}
if not required_b.issubset(df_b.columns):
    st.error("두 번째 CSV에 필요한 열이 없습니다: " + ", ".join(sorted(required_b)))
    st.stop()
b_clean = df_b.copy()
for c in ["연도", "월", "미세먼지_PM10_ug_m3"]:
    b_clean[c] = pd.to_numeric(b_clean[c], errors="coerce")
b_clean = b_clean.dropna(subset=["연도", "월", "미세먼지_PM10_ug_m3"])
b_clean["연도"] = b_clean["연도"].astype(int)
b_clean["월"] = b_clean["월"].astype(int)

# 중복 연월이 있으면 평균으로 정리
b_clean = b_clean.groupby(["연도", "월"], as_index=False)["미세먼지_PM10_ug_m3"].mean()
merged = a_long[["연도", "월", value_name]].merge(
    b_clean, on=["연도", "월"], how="inner"
).sort_values(["연도", "월"])
merged["연월"] = pd.to_datetime(dict(year=merged["연도"], month=merged["월"], day=1))

st.subheader("1. 원본 데이터")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**첫 번째 데이터**")
    st.dataframe(df_a, use_container_width=True, hide_index=True)
with c2:
    st.markdown("**두 번째 데이터 (미세먼지 PM10)**")
    st.dataframe(df_b, use_container_width=True, hide_index=True)

st.subheader("2. 분석 기간 선택")
if merged.empty:
    st.warning("두 데이터에서 일치하는 연도·월 조합을 찾지 못했습니다.")
    st.stop()
years = sorted(merged["연도"].unique().tolist())
selected_years = st.multiselect("분석할 연도", years, default=years)
filtered = merged[merged["연도"].isin(selected_years)].copy()
if len(filtered) < 2:
    st.warning("상관관계 분석을 위해 일치하는 월별 데이터가 최소 2개 필요합니다.")
    st.stop()

st.subheader("3. 통합 데이터")
st.dataframe(filtered[["연도", "월", value_name, "미세먼지_PM10_ug_m3"]],
             use_container_width=True, hide_index=True)
st.download_button("통합 데이터 CSV 다운로드",
                   filtered[["연도", "월", value_name, "미세먼지_PM10_ug_m3"]].to_csv(index=False).encode("utf-8-sig"),
                   file_name="merged_monthly_data.csv", mime="text/csv")

x = filtered[value_name]
y = filtered["미세먼지_PM10_ug_m3"]
pearson_result = pearsonr(x, y)
spearman_result = spearmanr(x, y)
pearson, pearson_p = pearson_result.statistic, pearson_result.pvalue
spearman, spearman_p = spearman_result.statistic, spearman_result.pvalue

st.subheader("4. 상관관계 분석")
k1, k2, k3, k4 = st.columns(4)
k1.metric("분석 데이터 수", f"{len(filtered):,}개월")
k2.metric("피어슨 상관계수", f"{pearson:.3f}")
k3.metric("스피어만 상관계수", f"{spearman:.3f}")
k4.metric("분석 기간", f"{filtered['연도'].min()}~{filtered['연도'].max()}")
k5, k6 = st.columns(2)
k5.metric("피어슨 p-value", f"{pearson_p:.4f}")
k6.metric("스피어만 p-value", f"{spearman_p:.4f}")

def interpret_corr(r):
    ar = abs(r)
    strength = "거의 없음" if ar < 0.1 else "약함" if ar < 0.3 else "보통" if ar < 0.5 else "다소 강함" if ar < 0.7 else "강함"
    direction = "양의" if r > 0 else "음의" if r < 0 else "선형"
    if ar < 0.1:
        return f"상관관계가 거의 없습니다 (r={r:.3f})."
    return f"{strength} {direction} 상관관계입니다 (r={r:.3f})."

st.info("**피어슨 분석:** " + interpret_corr(pearson) + " 피어슨 계수는 두 변수 사이의 선형 관계를 나타냅니다.")
st.info("**스피어만 분석:** " + interpret_corr(spearman) + " 스피어만 계수는 순위 기반의 단조 관계를 나타내므로 이상치의 영향이 상대적으로 덜할 수 있습니다.")
st.caption("주의: 상관관계는 두 변수의 함께 움직이는 정도를 나타낼 뿐, 인과관계를 증명하지 않습니다.")
st.markdown("**유의성 참고:** 일반적으로 p-value < 0.05이면 통계적으로 유의하다고 봅니다. 월별 자료는 계절성·시간 추세의 영향을 받을 수 있으므로 p-value만으로 결론을 내리지 마세요.")

st.subheader("5. 시각화")
# 월별 추이
fig_line = go.Figure()
fig_line.add_trace(go.Scatter(x=filtered["연월"], y=filtered[value_name], name="자동차 교통사고 발생 건수", mode="lines+markers", yaxis="y1"))
fig_line.add_trace(go.Scatter(x=filtered["연월"], y=filtered["미세먼지_PM10_ug_m3"], name="미세먼지 PM10 (μg/m³)", mode="lines+markers", yaxis="y2"))
fig_line.update_layout(title="월별 데이터 추이 (이중 Y축)", xaxis_title="연월",
    yaxis=dict(title="자동차 교통사고 발생 건수"), yaxis2=dict(title="미세먼지 PM10 (μg/m³)", overlaying="y", side="right"),
    legend=dict(orientation="h", y=1.12), hovermode="x unified")
st.plotly_chart(fig_line, use_container_width=True)

# 산점도 + 최소제곱 회귀선
slope, intercept = np.polyfit(x.astype(float), y.astype(float), 1) if len(filtered) >= 2 else (0, float(y.mean()))
xline = np.linspace(float(x.min()), float(x.max()), 100)
fig_scatter = px.scatter(filtered, x=value_name, y="미세먼지_PM10_ug_m3", color=filtered["연도"].astype(str),
                         hover_data=["연도", "월"], title="자동차 교통사고 건수와 미세먼지 PM10의 산점도")
fig_scatter.add_trace(go.Scatter(x=xline, y=slope*xline+intercept, mode="lines", name="선형 회귀 추세선"))
fig_scatter.update_layout(xaxis_title="자동차 교통사고 발생 건수", yaxis_title="미세먼지 PM10 (μg/m³)")
st.plotly_chart(fig_scatter, use_container_width=True)

# 연도별 평균 비교
annual = filtered.groupby("연도", as_index=False)[[value_name, "미세먼지_PM10_ug_m3"]].mean()
annual_long = annual.melt(id_vars="연도", var_name="변수", value_name="연평균")
fig_bar = px.bar(annual_long, x="연도", y="연평균", color="변수", barmode="group", title="연도별 평균 비교")
st.plotly_chart(fig_bar, use_container_width=True)

st.subheader("6. 기술통계")
st.dataframe(filtered[[value_name, "미세먼지_PM10_ug_m3"]].describe().T,
             use_container_width=True)

st.markdown("---")
st.caption("분석 결과는 업로드된 CSV의 값과 선택한 기간에 따라 자동으로 갱신됩니다.")
