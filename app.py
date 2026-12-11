import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Sales Analysis & Prediction", layout="wide")
st.title("📊 Sales Analysis & Prediction Dashboard")


@st.cache_data
def load_data(file):
    df = pd.read_csv(file, encoding="latin-1")
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    return df


@st.cache_resource
def train_model(df):
    # Separate encoders so they can be reused at prediction time
    enc_cat, enc_reg = LabelEncoder(), LabelEncoder()
    data = df.copy()
    data["Category_enc"] = enc_cat.fit_transform(data["Category"])
    data["Region_enc"] = enc_reg.fit_transform(data["Region"])

    features = ["Quantity", "Category_enc", "Region_enc", "Month", "Year"]
    X, y = data[features], data["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
    }
    return model, enc_cat, enc_reg, metrics


uploaded = st.sidebar.file_uploader("Upload your sales CSV", type="csv")
if uploaded is None:
    st.info("👈 Upload a CSV file (needs Order Date, Sales, Profit, Quantity, "
            "Category, Region, Product Name columns).")
    st.stop()

df = load_data(uploaded)

# ---------- KPIs ----------
c1, c2, c3 = st.columns(3)
c1.metric("Total Sales", f"₹{df['Sales'].sum():,.0f}")
c2.metric("Total Profit", f"₹{df['Profit'].sum():,.0f}")
c3.metric("Orders", f"{len(df):,}")

tab1, tab2, tab3 = st.tabs(["Insights", "Trends", "Predict Sales"])

# ---------- Insights ----------
with tab1:
    left, right = st.columns(2)
    with left:
        st.subheader("Top 10 products by profit")
        st.bar_chart(df.groupby("Product Name")["Profit"].sum().nlargest(10))
        st.subheader("Sales by category")
        st.bar_chart(df.groupby("Category")["Sales"].sum())
    with right:
        st.subheader("Top 10 loss-making products")
        losses = (
            df[df["Profit"] < 0]
            .groupby("Product Name")["Profit"]
            .sum()
            .nsmallest(10)
        )
        if losses.empty:
            st.info("No loss-making orders found in this dataset 🎉")
        else:
            st.bar_chart(losses)
        st.subheader("Sales by region")
        st.bar_chart(df.groupby("Region")["Sales"].sum())

# ---------- Trends ----------
with tab2:
    st.subheader("Monthly sales by year")
    monthly = df.groupby(["Month", "Year"])["Sales"].sum().unstack()
    st.line_chart(monthly)
    st.subheader("Yearly profit")
    st.bar_chart(df.groupby("Year")["Profit"].sum())

# ---------- Prediction ----------
with tab3:
    model, enc_cat, enc_reg, metrics = train_model(df)
    st.caption(f"Model R²: {metrics['r2']:.3f} | RMSE: {metrics['rmse']:.2f}")

    a, b, c = st.columns(3)
    qty = a.number_input("Quantity", min_value=1, value=3)
    category = b.selectbox("Category", sorted(df["Category"].unique()))
    region = c.selectbox("Region", sorted(df["Region"].unique()))
    d, e = st.columns(2)
    month = d.selectbox("Month", list(range(1, 13)))
    year = e.number_input("Year", value=int(df["Year"].max()) + 1, step=1)

    if st.button("Predict Sales"):
        row = pd.DataFrame([{
            "Quantity": qty,
            "Category_enc": enc_cat.transform([category])[0],
            "Region_enc": enc_reg.transform([region])[0],
            "Month": month,
            "Year": year,
        }])
        st.success(f"Predicted sales: ₹{model.predict(row)[0]:,.2f}")
