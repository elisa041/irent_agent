"""
共享租車營運分析 Dashboard 與 AI Agent 優化系統
模擬 iRent 共享租車營運情境
資料來源：UCI Bike Sharing Dataset 格式 (instant, dteday, season, ...)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# 基本頁面設定
# ============================================================
st.set_page_config(
    page_title="iRent 共享租車營運分析系統",
    page_icon="🚲",
    layout="wide"
)

# 中文對照表
SEASON_MAP = {1: "春季", 2: "夏季", 3: "秋季", 4: "冬季"}
WEATHER_MAP = {
    1: "晴朗 / 少雲",
    2: "多雲 / 陰天",
    3: "小雨 / 小雪",
    4: "大雨 / 暴雪 / 惡劣天氣"
}
WEEKDAY_MAP = {0: "週日", 1: "週一", 2: "週二", 3: "週三", 4: "週四", 5: "週五", 6: "週六"}

# 用於模型訓練的特徵欄位
FEATURE_COLS = ["season", "yr", "mnth", "hr", "holiday", "weekday",
                 "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]


# ============================================================
# 一、資料處理
# ============================================================
@st.cache_data
def load_and_process_data(file):
    """讀取 CSV 並做基本資料處理"""
    df = pd.read_csv(file)

    # 處理日期欄位
    df["dteday"] = pd.to_datetime(df["dteday"])

    # 建立分析欄位
    df["month"] = df["mnth"]
    df["hour"] = df["hr"]
    df["weekday_num"] = df["weekday"]

    # 中文標籤欄位
    df["season_label"] = df["season"].map(SEASON_MAP)
    df["weather_label"] = df["weathersit"].map(WEATHER_MAP)
    df["weekday_label"] = df["weekday_num"].map(WEEKDAY_MAP)
    df["day_type"] = df["workingday"].map({1: "工作日", 0: "假日 / 非工作日"})

    return df


def show_data_summary(df):
    """顯示資料摘要與缺失值檢查"""
    st.subheader("📋 資料摘要")

    col1, col2, col3 = st.columns(3)
    col1.metric("資料總筆數", f"{len(df):,}")
    col2.metric("資料欄位數", f"{df.shape[1]}")
    col3.metric("資料期間", f"{df['dteday'].min().date()} ~ {df['dteday'].max().date()}")

    st.markdown("**前 5 筆資料預覽：**")
    st.dataframe(df.head(), use_container_width=True)

    # 缺失值檢查
    st.markdown("**缺失值檢查：**")
    missing = df.isnull().sum()
    missing_df = pd.DataFrame({"欄位": missing.index, "缺失值數量": missing.values})
    missing_total = missing_df["缺失值數量"].sum()

    if missing_total == 0:
        st.success("✅ 資料中沒有任何缺失值，資料品質良好！")
    else:
        st.warning("⚠️ 資料中存在缺失值，請留意：")
        st.dataframe(missing_df[missing_df["缺失值數量"] > 0], use_container_width=True)


# ============================================================
# 二、Dashboard 頁面
# ============================================================
def page_dashboard(df):
    st.title("📊 iRent 營運 Dashboard")
    st.caption("透過歷史租借資料，掌握整體營運狀況")

    # ---- KPI 指標卡 ----
    total_cnt = int(df["cnt"].sum())
    total_registered = int(df["registered"].sum())
    total_casual = int(df["casual"].sum())
    avg_hourly = round(df["cnt"].mean(), 1)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("總租借量 (cnt)", f"{total_cnt:,}")
    col2.metric("會員租借量 (registered)", f"{total_registered:,}")
    col3.metric("非會員租借量 (casual)", f"{total_casual:,}")
    col4.metric("平均每小時租借量", f"{avg_hourly}")

    st.divider()

    # ---- 每月租借趨勢圖 ----
    st.subheader("📈 每月租借趨勢")
    monthly = df.groupby(["yr", "month"], as_index=False)["cnt"].sum()
    monthly["年月"] = monthly["yr"].astype(str) + "-" + monthly["month"].astype(str).str.zfill(2)
    fig_month = px.line(
        monthly, x="年月", y="cnt", markers=True,
        title="每月租借量趨勢圖", labels={"cnt": "租借量", "年月": "年-月"}
    )
    st.plotly_chart(fig_month, use_container_width=True)

    # ---- 每小時租借量圖 ----
    st.subheader("⏰ 每小時平均租借量")
    hourly = df.groupby("hour", as_index=False)["cnt"].mean()
    fig_hour = px.bar(
        hourly, x="hour", y="cnt",
        title="每小時平均租借量", labels={"hour": "小時", "cnt": "平均租借量"}
    )
    st.plotly_chart(fig_hour, use_container_width=True)

    col_a, col_b = st.columns(2)

    # ---- 工作日 vs 假日 ----
    with col_a:
        st.subheader("📅 工作日 vs 假日租借量")
        day_type = df.groupby("day_type", as_index=False)["cnt"].mean()
        fig_day = px.bar(
            day_type, x="day_type", y="cnt", color="day_type",
            title="工作日 vs 假日 平均租借量", labels={"day_type": "日期類型", "cnt": "平均租借量"}
        )
        st.plotly_chart(fig_day, use_container_width=True)

    # ---- 天氣狀況對租借量影響 ----
    with col_b:
        st.subheader("🌦️ 天氣狀況對租借量的影響")
        weather = df.groupby("weather_label", as_index=False)["cnt"].mean()
        fig_weather = px.bar(
            weather, x="weather_label", y="cnt", color="weather_label",
            title="不同天氣狀況的平均租借量", labels={"weather_label": "天氣狀況", "cnt": "平均租借量"}
        )
        st.plotly_chart(fig_weather, use_container_width=True)

    # ---- 會員與非會員比例 ----
    st.subheader("👥 會員與非會員租借比例")
    member_data = pd.DataFrame({
        "類型": ["會員 (registered)", "非會員 (casual)"],
        "租借量": [total_registered, total_casual]
    })
    fig_pie = px.pie(
        member_data, names="類型", values="租借量",
        title="會員 vs 非會員租借比例"
    )
    st.plotly_chart(fig_pie, use_container_width=True)


# ============================================================
# 三、需求預測 Agent (機器學習模型)
# ============================================================
@st.cache_resource
def train_model(df):
    """訓練 RandomForestRegressor 模型，回傳模型與評估結果"""
    X = df[FEATURE_COLS]
    y = df["cnt"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    return model, mae, rmse, r2


def get_demand_level(predicted_cnt, q33, q67):
    """根據預測值與資料分布的分位數，判斷需求等級"""
    if predicted_cnt >= q67:
        return "高需求"
    elif predicted_cnt >= q33:
        return "中需求"
    else:
        return "低需求"


# ============================================================
# 四、車輛調度 Agent
# ============================================================
def dispatch_agent(demand_level, hr, weathersit, workingday, holiday):
    """根據需求預測結果與情境條件，產生車輛調度建議"""
    suggestions = []

    # 依需求等級調度
    if demand_level == "高需求":
        suggestions.append("📈 預測需求量處於高峰，建議提前增加該時段與區域的車輛投放量，避免供不應求。")
    elif demand_level == "中需求":
        suggestions.append("📊 預測需求量為中等水準，建議維持現有車輛配置，並持續觀察後續變化。")
    else:
        suggestions.append("📉 預測需求量偏低，建議減少該時段車輛投放，並將閒置車輛調往高需求區域，提升整體車輛使用率。")

    # 惡劣天氣
    if weathersit in [3, 4]:
        suggestions.append("🌧️ 偵測到雨天或惡劣天氣，建議降低機車類車輛的調度比例，優先調度汽車類車輛，並提醒用戶注意行車安全。")

    # 通勤尖峰時段
    if hr in [7, 8, 9, 17, 18, 19]:
        suggestions.append("🚦 此時段屬於通勤尖峰時段，建議在捷運站、辦公商圈等熱門地點增加車輛投放。")

    # 假日白天休閒需求
    if (holiday == 1 or workingday == 0) and 9 <= hr <= 18:
        suggestions.append("🏖️ 此時段為假日白天休閒時段，建議安排長租優惠車輛，滿足休閒旅遊與家庭出遊族群需求。")

    return "\n\n".join(suggestions)


# ============================================================
# 五、行銷建議 Agent
# ============================================================
def marketing_agent(demand_level, hr, weathersit, workingday, holiday, casual_ratio, registered_ratio):
    """根據條件產生中文行銷策略建議"""
    suggestions = []

    # 工作日尖峰
    if workingday == 1 and hr in [7, 8, 9, 17, 18, 19]:
        suggestions.append("💼 工作日尖峰時段：建議推出「通勤優惠方案」與「月租方案」，吸引固定通勤族群長期使用。")

    # 假日白天
    if (holiday == 1 or workingday == 0) and 9 <= hr <= 18:
        suggestions.append("🌴 假日白天：建議推出「旅遊方案」與「長時數租車優惠」，吸引休閒旅遊與家庭出遊客群。")

    # 低需求時段
    if demand_level == "低需求":
        suggestions.append("🏷️ 低需求時段：建議發送「限時折扣券」，刺激短期租借需求，提升車輛使用率。")

    # 雨天
    if weathersit in [3, 4]:
        suggestions.append("☔ 雨天 / 惡劣天氣：建議主打「汽車優惠方案」，降低機車類產品曝光，提升雨天租車轉換率。")

    # 會員結構建議
    if casual_ratio > 0.4:
        suggestions.append(
            f"🆕 目前非會員 (casual) 佔比約 {casual_ratio:.0%}，建議推出「首次註冊優惠」，將臨時用戶轉換為長期會員。"
        )
    else:
        suggestions.append(
            f"⭐ 目前會員 (registered) 佔比約 {registered_ratio:.0%}，建議推出「會員點數回饋」或「回購優惠」，提升會員黏著度。"
        )

    return "\n\n".join(suggestions)


# ============================================================
# AI Agent 頁面
# ============================================================
def page_ai_agent(df):
    st.title("🤖 AI Agent 預測與營運建議")
    st.caption("結合機器學習模型與規則式 Agent，提供需求預測、調度與行銷建議")

    # 訓練模型
    with st.spinner("模型訓練中，請稍候..."):
        model, mae, rmse, r2 = train_model(df)

    st.subheader("📐 模型評估結果 (測試集)")
    col1, col2, col3 = st.columns(3)
    col1.metric("MAE (平均絕對誤差)", f"{mae:.2f}")
    col2.metric("RMSE (均方根誤差)", f"{rmse:.2f}")
    col3.metric("R² (決定係數)", f"{r2:.3f}")

    st.divider()

    # 計算需求等級門檻 (使用全資料的分位數)
    q33 = df["cnt"].quantile(0.33)
    q67 = df["cnt"].quantile(0.67)

    # 整體會員 / 非會員比例 (供行銷 Agent 參考)
    total_casual = df["casual"].sum()
    total_registered = df["registered"].sum()
    total_all = total_casual + total_registered
    casual_ratio = total_casual / total_all
    registered_ratio = total_registered / total_all

    # ---- 使用者輸入區 ----
    st.subheader("🔧 輸入預測條件")

    col1, col2, col3 = st.columns(3)
    with col1:
        mnth = st.selectbox("月份", list(range(1, 13)), index=5)
        hr = st.slider("小時 (0~23)", 0, 23, 8)
        holiday = st.selectbox("是否為假日", ["否", "是"])
    with col2:
        weekday = st.selectbox("星期幾", list(range(0, 7)), format_func=lambda x: WEEKDAY_MAP[x])
        workingday = st.selectbox("是否為工作日", ["是", "否"])
        weathersit = st.selectbox("天氣狀況", list(WEATHER_MAP.keys()), format_func=lambda x: WEATHER_MAP[x])
    with col3:
        temp = st.slider("溫度 (標準化值 0~1)", 0.0, 1.0, 0.5, 0.01,
                          help="原始資料溫度欄位為標準化數值，約 0.5 對應一般舒適氣溫")
        hum = st.slider("濕度 (標準化值 0~1)", 0.0, 1.0, 0.5, 0.01)
        windspeed = st.slider("風速 (標準化值 0~1)", 0.0, 1.0, 0.2, 0.01)

    # 轉換成模型需要的數值
    holiday_val = 1 if holiday == "是" else 0
    workingday_val = 1 if workingday == "是" else 0
    yr_val = int(df["yr"].max())  # 使用資料中最新的年份代碼
    season_val = int(df.loc[df["mnth"] == mnth, "season"].mode()[0])  # 依月份推估季節
    atemp = temp  # 簡化處理：體感溫度與溫度視為相近

    if st.button("🚀 開始預測", type="primary"):
        input_df = pd.DataFrame([{
            "season": season_val,
            "yr": yr_val,
            "mnth": mnth,
            "hr": hr,
            "holiday": holiday_val,
            "weekday": weekday,
            "workingday": workingday_val,
            "weathersit": weathersit,
            "temp": temp,
            "atemp": atemp,
            "hum": hum,
            "windspeed": windspeed
        }])

        predicted_cnt = model.predict(input_df)[0]
        demand_level = get_demand_level(predicted_cnt, q33, q67)

        st.success(f"✅ 預測租借量：約 **{predicted_cnt:.0f}** 輛 / 小時")

        level_color = {"高需求": "🔴", "中需求": "🟡", "低需求": "🟢"}
        st.info(f"{level_color[demand_level]} 需求等級判斷：**{demand_level}**")

        st.divider()

        # ---- 車輛調度 Agent ----
        st.subheader("🚚 車輛調度 Agent 建議")
        dispatch_result = dispatch_agent(demand_level, hr, weathersit, workingday_val, holiday_val)
        st.markdown(dispatch_result)

        st.divider()

        # ---- 行銷建議 Agent ----
        st.subheader("📢 行銷建議 Agent 建議")
        marketing_result = marketing_agent(
            demand_level, hr, weathersit, workingday_val, holiday_val,
            casual_ratio, registered_ratio
        )
        st.markdown(marketing_result)


# ============================================================
# 專案介紹頁面
# ============================================================
def page_intro():
    st.title("🚲 共享租車營運分析 Dashboard 與 AI Agent 優化系統")
    st.markdown("""
    本專案模擬 **iRent 共享租車** 的營運情境，使用歷史租借資料，
    建立一套整合「資料分析 Dashboard」與「AI Agent 決策建議」的系統。

    ### 🎯 專案目標
    1. 透過 Dashboard 視覺化呈現營運數據，協助理解租借量的時間與天氣趨勢
    2. 建立機器學習模型，預測未來特定時段的租借需求
    3. 透過規則式 AI Agent，將預測結果轉化為「車輛調度」與「行銷策略」的實際營運建議

    ### 🧩 系統包含三個 AI Agent
    - **需求預測 Agent**：使用 RandomForestRegressor 預測未來租借量並判斷需求等級
    - **車輛調度 Agent**：根據需求等級、時段與天氣，提供車輛調度建議
    - **行銷建議 Agent**：根據時段、天氣與會員結構，提供行銷策略建議

    ### 📂 資料欄位說明
    | 欄位 | 說明 |
    | --- | --- |
    | instant | 資料序號 |
    | dteday | 日期 |
    | season | 季節 (1~4) |
    | yr | 年份代碼 (0:第一年, 1:第二年) |
    | mnth | 月份 (1~12) |
    | hr | 小時 (0~23) |
    | holiday | 是否為假日 (1:是, 0:否) |
    | weekday | 星期幾 (0~6) |
    | workingday | 是否為工作日 (1:是, 0:否) |
    | weathersit | 天氣狀況 (1~4) |
    | temp / atemp | 溫度 / 體感溫度 (標準化) |
    | hum | 濕度 (標準化) |
    | windspeed | 風速 (標準化) |
    | casual | 非會員租借數 |
    | registered | 會員租借數 |
    | cnt | 總租借數 (casual + registered) |

    請點選左側選單，前往「📂 資料總覽」上傳 CSV 檔案，即可開始使用本系統。
    """)


# ============================================================
# 專案結論頁面
# ============================================================
def page_conclusion():
    st.title("📌 專案結論")
    st.markdown("""
    ### ✅ 成果總結
    - 完成租借資料的清理、轉換與分析欄位建立
    - 透過 Dashboard 呈現租借量的月、時、星期、天氣等多維度趨勢
    - 建立 RandomForestRegressor 模型，可依據時間與天氣條件預測租借需求
    - 設計兩個規則式 AI Agent，將預測結果轉化為具體營運建議

    ### 🔍 觀察與發現
    - 租借量在通勤尖峰時段 (7-9 點、17-19 點) 明顯上升
    - 工作日與假日的租借型態有明顯差異
    - 天氣狀況對租借量有顯著影響，雨天租借量大幅下降
    - 會員 (registered) 為主要租借來源，非會員 (casual) 在假日比例上升

    ### 💡 未來可優化方向
    - 加入地理位置資料，做更精細的區域調度建議
    - 結合即時天氣 API，提供即時動態建議
    - 使用 LLM 將 Agent 規則升級為自然語言生成式建議
    - 加入更多模型 (XGBoost、LightGBM) 進行效能比較

    ---
    💼 **作品集介紹建議**

    > 本專案模擬共享租車平台 (iRent) 的營運分析情境，
    > 整合資料視覺化 Dashboard 與三個 AI Agent (需求預測、車輛調度、行銷建議)，
    > 展示從資料處理、機器學習建模到營運決策建議的完整資料科學應用流程，
    > 適合用於展示資料分析、機器學習與系統整合能力。
    """)


# ============================================================
# 主程式
# ============================================================
def main():
    st.sidebar.title("🚲 iRent 營運分析系統")
    page = st.sidebar.radio(
        "請選擇頁面",
        ["1️⃣ 專案介紹", "2️⃣ 資料總覽 & 營運 Dashboard", "3️⃣ AI Agent 預測與建議", "4️⃣ 專案結論"]
    )

    st.sidebar.divider()
    st.sidebar.markdown("### 📁 資料上傳")
    uploaded_file = st.sidebar.file_uploader("請上傳租借資料 CSV 檔案", type=["csv"])

    if page == "1️⃣ 專案介紹":
        page_intro()
        return

    if page == "4️⃣ 專案結論":
        page_conclusion()
        return

    # 以下頁面需要資料
    if uploaded_file is None:
        st.warning("⚠️ 尚未上傳資料檔，請先在左側「📁 資料上傳」處上傳 CSV 檔案 (欄位需包含 instant, dteday, season, ... cnt)，才能使用本頁面功能。")
        st.info("💡 提示：CSV 檔案格式請參考「1️⃣ 專案介紹」頁面中的資料欄位說明。")
        return

    df = load_and_process_data(uploaded_file)

    if page == "2️⃣ 資料總覽 & 營運 Dashboard":
        show_data_summary(df)
        st.divider()
        page_dashboard(df)
    elif page == "3️⃣ AI Agent 預測與建議":
        page_ai_agent(df)


if __name__ == "__main__":
    main()
