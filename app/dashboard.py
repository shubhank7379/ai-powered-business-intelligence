import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os

from ai_assistant import get_gemini_response
from analytics import (
    build_analytics_context,
    detect_revenue_anomalies
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Business Intelligence Dashboard",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------


@st.cache_data

def load_data():

    sales = pd.read_csv(
        "data/deployment/clean_sales.csv.gz",
        dtype={"Invoice": str},
        parse_dates=["InvoiceDate"],
        low_memory=False
    )

    segments = pd.read_csv(
        "data/deployment/customer_segments.csv",
        index_col="Customer ID"
    )

    clusters = pd.read_csv(
        "data/deployment/customer_clusters.csv",
        index_col="Customer ID"
    )

    retention = pd.read_csv(
        "data/deployment/cohort_retention_matrix.csv",
        index_col="CohortMonth"
    )

    # Calculate advanced Python analytics
    analytics_context = build_analytics_context(
        sales,
        segments
    )

    return sales, segments, clusters, retention, analytics_context


sales, segments, clusters, retention, analytics_context = load_data()



# --------------------------------------------------
# LOAD SAVED MACHINE LEARNING MODEL
# --------------------------------------------------

kmeans = joblib.load(
    "models/kmeans_customer_model.joblib"
)

scaler = joblib.load(
    "models/customer_scaler.joblib"
)

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.title("Dashboard Filters")

countries = sorted(sales["Country"].dropna().unique())

selected_countries = st.sidebar.multiselect(
    "Select Countries",
    countries,
    default=countries
)


min_date = sales["InvoiceDate"].min().date()
max_date = sales["InvoiceDate"].max().date()

st.sidebar.subheader("Date Range")

start_date = st.sidebar.date_input(
    "Start Date",
    value=min_date,
    min_value=min_date,
    max_value=max_date,
    format="DD/MM/YYYY",
    key="start_date"
)

end_date = st.sidebar.date_input(
    "End Date",
    value=max_date,
    min_value=min_date,
    max_value=max_date,
    format="DD/MM/YYYY",
    key="end_date"
)

if start_date > end_date:
    st.sidebar.error("End Date must be after Start Date.")
    st.stop()


# --------------------------------------------------
# FILTER SALES DATA
# --------------------------------------------------

filtered_sales = sales[
    (sales["Country"].isin(selected_countries))
    & (sales["InvoiceDate"].dt.date >= start_date)
    & (sales["InvoiceDate"].dt.date <= end_date)
].copy()

# --------------------------------------------------
# DASHBOARD TITLE
# --------------------------------------------------

st.title("📊 Business Intelligence & Customer Analytics")
st.caption(
    "AI-Powered Business Intelligence Platform | "
    "Sales Performance and Customer Intelligence"
)

st.divider()


# --------------------------------------------------
# KPI CALCULATIONS
# --------------------------------------------------

total_revenue = filtered_sales["Revenue"].sum()

total_orders = filtered_sales["Invoice"].nunique()

identified_customers = filtered_sales["Customer ID"].nunique()

average_order_value = (
    total_revenue / total_orders if total_orders > 0 else 0
)

# --------------------------------------------------
# KPI CARDS
# --------------------------------------------------

st.subheader("Business Performance Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Revenue",
    f"{total_revenue:,.2f}"
)

col2.metric(
    "Total Orders",
    f"{total_orders:,}"
)

col3.metric(
    "Identified Customers",
    f"{identified_customers:,}"
)

col4.metric(
    "Average Order Value",
    f"{average_order_value:,.2f}"
)


st.divider()


# --------------------------------------------------
# DYNAMIC BUSINESS INSIGHTS
# --------------------------------------------------

st.divider()

st.subheader("Business Insights & Key Findings")

st.caption(
    "Insights are automatically generated based on the "
    "currently selected countries and date range."
)

if not filtered_sales.empty:

    # 1. Country with highest revenue
    country_insights = (
        filtered_sales.groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    top_country = country_insights.index[0]
    top_country_revenue = country_insights.iloc[0]

    total_filtered_revenue = filtered_sales["Revenue"].sum()

    country_share = (
        top_country_revenue / total_filtered_revenue * 100
        if total_filtered_revenue > 0 else 0
    )

    # 2. Top revenue-generating product
    product_sales = filtered_sales[
        ~filtered_sales["Description"].isin(
            ["Manual", "DOTCOM POSTAGE", "POSTAGE"]
        )
        & filtered_sales["Description"].notna()
    ]

    if not product_sales.empty:
        product_revenue = (
            product_sales.groupby("Description")["Revenue"]
            .sum()
            .sort_values(ascending=False)
        )

        top_product = product_revenue.index[0]
        top_product_revenue = product_revenue.iloc[0]
    else:
        top_product = "No product data available"
        top_product_revenue = 0

    # 3. Best-performing month
    monthly_insights = filtered_sales.copy()

    monthly_insights["YearMonth"] = (
        monthly_insights["InvoiceDate"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly_revenue_insights = (
        monthly_insights.groupby("YearMonth")["Revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    best_month = monthly_revenue_insights.index[0]
    best_month_revenue = monthly_revenue_insights.iloc[0]

    # Display insight cards
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Top Revenue Country",
        top_country
    )

    col2.metric(
        "Top Product Revenue",
        f"{top_product_revenue:,.2f}"
    )

    col3.metric(
        "Best Revenue Month",
        best_month
    )

    st.markdown("### Key Business Findings")

    st.write(
        f"**1. Leading Market:** {top_country} generated "
        f"{top_country_revenue:,.2f} in revenue, contributing "
        f"{country_share:.2f}% of the selected revenue."
    )

    st.write(
        f"**2. Top Product:** {top_product} generated "
        f"{top_product_revenue:,.2f} in revenue."
    )

    st.write(
        f"**3. Best Month:** {best_month} was the strongest "
        f"revenue-generating month, with revenue of "
        f"{best_month_revenue:,.2f}."
    )

else:
    st.warning(
        "No sales records found for the selected filters. "
        "Please change your country or date selection."
    )


# --------------------------------------------------
# MONTHLY REVENUE TREND
# --------------------------------------------------

st.subheader("Monthly Revenue Analysis")

filtered_sales["YearMonth"] = (
    filtered_sales["InvoiceDate"].dt.to_period("M").astype(str)
)

monthly_revenue = (
    filtered_sales.groupby("YearMonth")["Revenue"]
    .sum()
    .reset_index()
)



fig_revenue = px.area(
    monthly_revenue,
    x="YearMonth",
    y="Revenue",
    title="Monthly Revenue Performance",
    labels={
        "YearMonth": "Month",
        "Revenue": "Revenue"
    },
    template="plotly_dark"
)

fig_revenue.update_traces(
    line=dict(
        color="#00D4FF",
        width=3
    ),
    fillcolor="rgba(0, 212, 255, 0.12)",
    mode="lines+markers",
    marker=dict(
        color="#FFB547",
        size=8,
        line=dict(
            color="#FFFFFF",
            width=1
        )
    ),
    hovertemplate=(
        "<b>Month:</b> %{x}<br>"
        "<b>Revenue:</b> %{y:,.2f}"
        "<extra></extra>"
    )
)

fig_revenue.update_layout(
    xaxis_title="Month",
    yaxis_title="Revenue",
    hovermode="x unified",
    title_x=0.02,
    title_font_size=20,
    font=dict(
        family="Arial",
        size=13
    ),
    yaxis=dict(
        tickformat=",.0f",
        showgrid=True,
        gridcolor="rgba(255,255,255,0.12)"
    ),
    xaxis=dict(
        showgrid=False
    ),
    margin=dict(
        l=20,
        r=20,
        t=65,
        b=35
    )
)

st.plotly_chart(
    fig_revenue,
    use_container_width=True
)

# --------------------------------------------------
# REVENUE ANOMALY DETECTION
# --------------------------------------------------

st.subheader("Revenue Anomaly Detection")

# Detect anomalies using complete historical sales data
revenue_anomalies = detect_revenue_anomalies(sales)

# Keep complete monthly data for the chart
anomaly_chart_data = revenue_anomalies.copy()

# Convert Month into datetime for plotting
anomaly_chart_data["Month"] = pd.to_datetime(
    anomaly_chart_data["Month"]
)

# Separate anomaly months
flagged_months = anomaly_chart_data[
    anomaly_chart_data["Anomaly"].isin(
        ["Positive Anomaly", "Negative Anomaly"]
    )
]

# --------------------------------------------------
# ANOMALY KPI CARDS
# --------------------------------------------------

positive_anomalies = revenue_anomalies[
    revenue_anomalies["Anomaly"] == "Positive Anomaly"
]

negative_anomalies = revenue_anomalies[
    revenue_anomalies["Anomaly"] == "Negative Anomaly"
]

total_anomalies = (
    len(positive_anomalies) + len(negative_anomalies)
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Positive Anomalies",
        value=len(positive_anomalies),
        help="Months where revenue exceeded the historical baseline by the anomaly threshold."
    )

with col2:
    st.metric(
        label="Negative Anomalies",
        value=len(negative_anomalies),
        help="Months where revenue fell below the historical baseline by the anomaly threshold."
    )

with col3:
    st.metric(
        label="Total Anomalies",
        value=total_anomalies,
        help="Total number of months identified as unusual."
    )

st.divider()

# Create revenue trend chart
fig_anomaly = px.line(
    anomaly_chart_data,
    x="Month",
    y="Revenue",
    title="Monthly Revenue vs Historical Baseline",
    template="plotly_dark",
    labels={
        "Month": "Month",
        "Revenue": "Revenue (£)"
    }
)

# Actual revenue line
fig_anomaly.update_traces(
    name="Actual Revenue",
    showlegend=True,
    line=dict(
        color="#00D4FF",
        width=3
    ),
    mode="lines+markers",
    marker=dict(size=6),
    hovertemplate=(
        "<b>Month:</b> %{x|%b %Y}<br>"
        "<b>Revenue:</b> £%{y:,.2f}"
        "<extra></extra>"
    ),
    
)

# Add baseline line
fig_anomaly.add_scatter(
    x=anomaly_chart_data["Month"],
    y=anomaly_chart_data["Baseline"],
    mode="lines",
    name="Historical Baseline",
    line=dict(
        color="#FFB547",
        width=2,
        dash="dash"
    ),
    hovertemplate=(
        "<b>Baseline:</b> £%{y:,.2f}"
        "<extra></extra>"
    )
)

# Highlight anomalous months
fig_anomaly.add_scatter(
    x=flagged_months["Month"],
    y=flagged_months["Revenue"],
    mode="markers",
    name="Anomaly",
    marker=dict(
        color=flagged_months["Anomaly"].map({
            "Positive Anomaly": "#00E676",
            "Negative Anomaly": "#FF5252"
        }),
        size=12,
        symbol="diamond",
        line=dict(
            color="white",
            width=1
        )
    ),
    customdata=flagged_months[
        ["Anomaly", "Deviation_Percentage"]
    ],
    hovertemplate=(
        "<b>Month:</b> %{x|%b %Y}<br>"
        "<b>Type:</b> %{customdata[0]}<br>"
        "<b>Revenue:</b> £%{y:,.2f}<br>"
        "<b>Deviation:</b> %{customdata[1]:.2f}%"
        "<extra></extra>"
    )
)

# Chart layout
fig_anomaly.update_layout(
    xaxis_title="Month",
    yaxis_title="Revenue (£)",
    hovermode="x unified",
    title_x=0.02,
    title_font_size=20,
    font=dict(
        family="Arial",
        size=13
    ),
    yaxis=dict(
        tickformat="£,.0f",
        showgrid=True,
        gridcolor="rgba(255,255,255,0.12)"
    ),
    xaxis=dict(
        showgrid=False
    ),
    legend=dict(
        orientation="h",
        y=-0.2
    ),
    margin=dict(
        l=20,
        r=20,
        t=65,
        b=60
    )
)

st.plotly_chart(
    fig_anomaly,
    use_container_width=True
)

# --------------------------------------------------
# ANOMALY DETAILS TABLE
# --------------------------------------------------

st.subheader("Anomaly Details")

anomaly_table = flagged_months[
    [
        "Month",
        "Revenue",
        "Baseline",
        "Deviation_Percentage",
        "Anomaly"
    ]
].copy()

# Sort chronologically before formatting month
anomaly_table = anomaly_table.sort_values(
    "Month",
    ascending=True
)

# Format month for display
anomaly_table["Month"] = (
    anomaly_table["Month"].dt.strftime("%b %Y")
)

# Rename columns for display
anomaly_table = anomaly_table.rename(
    columns={
        "Month": "Month",
        "Revenue": "Actual Revenue (£)",
        "Baseline": "Historical Baseline (£)",
        "Deviation_Percentage": "Deviation (%)",
        "Anomaly": "Anomaly Type"
    }
)



st.dataframe(
    anomaly_table,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Month": st.column_config.TextColumn(
            "Month"
        ),
        "Actual Revenue (£)": st.column_config.NumberColumn(
            "Actual Revenue (£)",
            format="£%.2f"
        ),
        "Historical Baseline (£)": st.column_config.NumberColumn(
            "Historical Baseline (£)",
            format="£%.2f"
        ),
        "Deviation (%)": st.column_config.NumberColumn(
            "Deviation (%)",
            format="%.2f%%"
        ),
        "Anomaly Type": st.column_config.TextColumn(
            "Anomaly Type"
        )
    }
)

# --------------------------------------------------
# ANOMALY INSIGHTS
# --------------------------------------------------

st.subheader("Key Anomaly Insights")

# Largest positive deviation
largest_positive = positive_anomalies.loc[
    positive_anomalies["Deviation_Percentage"].idxmax()
]

# Largest negative deviation
largest_negative = negative_anomalies.loc[
    negative_anomalies["Deviation_Percentage"].idxmin()
]

# Highest revenue among flagged months
highest_anomaly_revenue = flagged_months.loc[
    flagged_months["Revenue"].idxmax()
]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Largest Revenue Spike",
        value=f"+{largest_positive['Deviation_Percentage']:.2f}%"
    )
    st.caption(
        pd.to_datetime(largest_positive["Month"]).strftime("%b %Y")
    )

with col2:
    st.metric(
        label="Largest Revenue Drop",
        value=f"{largest_negative['Deviation_Percentage']:.2f}%"
    )
    st.caption(
        pd.to_datetime(largest_negative["Month"]).strftime("%b %Y")
    )

with col3:
    st.metric(
        label="Highest Anomaly Revenue",
        value=f"£{highest_anomaly_revenue['Revenue']:,.2f}"
    )
    st.caption(
        pd.to_datetime(highest_anomaly_revenue["Month"]).strftime("%b %Y")
    )

# --------------------------------------------------
# COUNTRY-WISE REVENUE
# --------------------------------------------------

st.subheader("Country-wise Revenue")

country_revenue = (
    filtered_sales.groupby("Country")["Revenue"]
    .sum()
    .reset_index()
    .sort_values("Revenue", ascending=False)
    .head(10)
)


fig_country = px.bar(
    country_revenue.sort_values("Revenue", ascending=True),
    x="Revenue",
    y="Country",
    orientation="h",
    title="Top 10 Countries by Revenue",
    labels={
        "Revenue": "Total Revenue",
        "Country": "Country"
    },
    color="Revenue",
    color_continuous_scale=[
        "#123B65",
        "#087CA7",
        "#00D4FF"
    ],
    template="plotly_dark"
)

fig_country.update_traces(
    texttemplate="%{x:,.0f}",
    textposition="outside",
    cliponaxis=False,
    hovertemplate=(
        "<b>%{y}</b><br>"
        "Revenue: %{x:,.2f}"
        "<extra></extra>"
    )
)

fig_country.update_layout(
    title_font_size=20,
    title_x=0.02,
    xaxis_title="Total Revenue",
    yaxis_title="Country",
    coloraxis_showscale=False,
    xaxis=dict(
    tickformat=",.0f",
    showgrid=True,
    gridcolor="rgba(255,255,255,0.12)",
    range=[0, country_revenue["Revenue"].max() * 1.15]
     ),
    yaxis=dict(
        showgrid=False
    ),
    margin=dict(l=20, r=100, t=65, b=30)
)

st.plotly_chart(
    fig_country,
    use_container_width=True
)


st.divider()

# --------------------------------------------------
# CUSTOMER SEGMENT ANALYSIS
# --------------------------------------------------

st.subheader("Customer Segmentation Analysis")
st.info(
    "Customer segmentation is based on the complete historical "
    "customer transaction dataset. The country and date filters "
    "above apply to sales analytics and business insights only."
)

segment_summary = (
    segments.groupby("Customer_Segment")
    .agg(
        Customer_Count=("Recency", "count"),
        Total_Revenue=("Monetary", "sum")
    )
    .reset_index()
)


# Consistent colours for customer segments
segment_colors = {
    "Champions": "#00CC96",
    "Loyal Customers": "#636EFA",
    "Potential Loyalists": "#00D4FF",
    "Recent Customers": "#FFA15A",
    "Needs Attention": "#FECB52",
    "At Risk": "#EF553B",
    "Can't Lose Them": "#AB63FA",
    "Hibernating": "#B6B6B6"
}

col1, col2 = st.columns(2)

with col1:

    fig_segments = px.pie(
        segment_summary,
        names="Customer_Segment",
        values="Customer_Count",
        title="Customer Distribution by Segment",
        hole=0.48,
        color="Customer_Segment",
        color_discrete_map=segment_colors,
        template="plotly_dark"
    )

    fig_segments.update_traces(
        textposition="inside",
        textinfo="percent",
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Customers: %{value:,}<br>"
            "Share: %{percent}"
            "<extra></extra>"
        ),
        marker=dict(
            line=dict(color="#0E1117", width=2)
        )
    )

    fig_segments.update_layout(
        title_font_size=18,
        title_x=0.02,
        legend_title_text="Customer Segment",
        margin=dict(l=15, r=15, t=60, b=20)
    )

    st.plotly_chart(
        fig_segments,
        use_container_width=True
    )


with col2:

    segment_revenue_sorted = segment_summary.sort_values(
        "Total_Revenue",
        ascending=True
    )

    fig_segment_revenue = px.bar(
        segment_revenue_sorted,
        x="Total_Revenue",
        y="Customer_Segment",
        orientation="h",
        title="Revenue Contribution by Segment",
        color="Customer_Segment",
        color_discrete_map=segment_colors,
        labels={
            "Total_Revenue": "Total Revenue",
            "Customer_Segment": "Customer Segment"
        },
        template="plotly_dark"
    )

    fig_segment_revenue.update_traces(
        texttemplate="%{x:,.0f}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Revenue: %{x:,.2f}"
            "<extra></extra>"
        )
    )

    fig_segment_revenue.update_layout(
        title_font_size=18,
        title_x=0.02,
        xaxis_title="Total Revenue",
        yaxis_title="",
        showlegend=False,
        xaxis=dict(
            tickformat=",.0f",
            showgrid=True,
            gridcolor="rgba(255,255,255,0.12)",
            range=[
                0,
                segment_revenue_sorted["Total_Revenue"].max() * 1.25
            ]
        ),
        yaxis=dict(showgrid=False),
        margin=dict(l=15, r=40, t=60, b=30)
    )

    st.plotly_chart(
        fig_segment_revenue,
        use_container_width=True
    )

st.divider()

# --------------------------------------------------
# K-MEANS CLUSTER ANALYSIS
# --------------------------------------------------

st.subheader("Machine Learning Customer Clusters")
st.caption(
    "K-Means clustering represents the complete historical "
    "customer population of 5,878 identified customers. "
    "Results are not recalculated by the sales filters."
)

cluster_data = (
    clusters.groupby("Cluster")
    .agg(
        Customer_Count=("Recency", "count"),
        Total_Revenue=("Monetary", "sum"),
        Average_Recency=("Recency", "mean"),
        Average_Frequency=("Frequency", "mean"),
        Average_Monetary=("Monetary", "mean")
    )
    .reset_index()
)

# Business interpretation of K-Means clusters
cluster_names = {
    0: "Inactive Low-Value",
    1: "Recent Developing",
    2: "High-Value Loyal",
    3: "At-Risk Established"
}

cluster_colors = {
    "Inactive Low-Value": "#EF553B",
    "Recent Developing": "#00D4FF",
    "High-Value Loyal": "#00CC96",
    "At-Risk Established": "#FFA15A"
}

cluster_data["Cluster_Name"] = (
    cluster_data["Cluster"].map(cluster_names)
)


cluster_data["Cluster"] = cluster_data["Cluster"].astype(str)


fig_clusters = px.bar(
    cluster_data,
    x="Cluster_Name",
    y="Customer_Count",
    color="Cluster_Name",
    color_discrete_map=cluster_colors,
    text="Customer_Count",
    title="Customer Distribution by ML Segment",
    labels={
        "Cluster_Name": "Customer Group",
        "Customer_Count": "Number of Customers"
    },
    template="plotly_dark"
)

fig_clusters.update_traces(
    textposition="outside",
    hovertemplate=(
        "<b>%{x}</b><br>"
        "Customers: %{y:,}"
        "<extra></extra>"
    )
)

fig_clusters.update_layout(
    title_font_size=18,
    title_x=0.02,
    showlegend=False,
    xaxis_title="Customer Group",
    yaxis_title="Number of Customers",
    yaxis=dict(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.12)"
    ),
    xaxis=dict(showgrid=False),
    margin=dict(l=20, r=20, t=60, b=50)
)

st.plotly_chart(
    fig_clusters,
    use_container_width=True
)

st.subheader("Cluster Performance Summary")

display_cluster_data = cluster_data[
    [
        "Cluster",
        "Cluster_Name",
        "Customer_Count",
        "Total_Revenue",
        "Average_Recency",
        "Average_Frequency",
        "Average_Monetary"
    ]
].copy()

st.dataframe(
    display_cluster_data.round(2),
    use_container_width=True,
    hide_index=True
)


st.divider()




# --------------------------------------------------
# INTERACTIVE CUSTOMER CLUSTER PREDICTION
# --------------------------------------------------

st.divider()

st.subheader("Customer Cluster Prediction")

st.write(
    "Enter customer purchasing information to predict "
    "which customer group they belong to using our trained K-Means model."
)

col1, col2, col3 = st.columns(3)

with col1:
    recency = st.number_input(
        "Recency (Days Since Last Purchase)",
        min_value=1,
        max_value=1000,
        value=30
    )

with col2:
    frequency = st.number_input(
        "Frequency (Number of Orders)",
        min_value=1,
        max_value=1000,
        value=5
    )

with col3:
    monetary = st.number_input(
        "Monetary (Total Customer Spending)",
        min_value=0.01,
        value=1000.0,
        step=100.0
    )

# Business interpretation of each cluster
cluster_profiles = {
    0: {
        "name": "Hibernating / Low-Value Customers",
        "description": "Customers with low purchase frequency, low spending, and long periods since their last purchase.",
        "action": "Consider re-engagement campaigns and targeted offers."
    },
    1: {
        "name": "Recent Developing Customers",
        "description": "Customers who purchased recently but have relatively low order frequency and spending.",
        "action": "Encourage repeat purchases through recommendations and loyalty offers."
    },
    2: {
        "name": "High-Value Customers",
        "description": "Frequent purchasers with high customer spending.",
        "action": "Focus on retention, premium offers, and loyalty rewards."
    },
    3: {
        "name": "At-Risk Established Customers",
        "description": "Customers with established purchase histories who have become less recently active.",
        "action": "Use personalized win-back campaigns to encourage another purchase."
    }
}

if st.button("Predict Customer Cluster"):

    input_data = pd.DataFrame(
        [[recency, frequency, monetary]],
        columns=["Recency", "Frequency", "Monetary"]
    )

    # Apply the same transformation used during model training
    input_log = np.log1p(input_data)

    # Apply the saved scaler
    input_scaled = scaler.transform(input_log)

    # Predict customer cluster
    predicted_cluster = int(
        kmeans.predict(input_scaled)[0]
    )

    # Retrieve business interpretation
    profile = cluster_profiles[predicted_cluster]

    # Display prediction
    st.success(
        f"Predicted Customer Cluster: {predicted_cluster} "
        f"— {profile['name']}"
    )

    st.write("**Customer Profile:**")
    st.write(profile["description"])

    st.info(
        f"**Recommended Business Action:** {profile['action']}"
    )



# --------------------------------------------------
# COHORT RETENTION HEATMAP
# --------------------------------------------------

st.subheader("Customer Retention Analysis")
st.caption(
    "Cohort retention is calculated using customers' first "
    "observed purchase month in the available dataset. "
    "It is based on the full historical dataset."
)


# Prepare retention data
retention_display = retention.apply(
    pd.to_numeric,
    errors="coerce"
)

fig_retention = px.imshow(
    retention_display,
    text_auto=".1f",
    aspect="auto",
    color_continuous_scale=[
        "#FEE8A8",
        "#F9A65A",
        "#E85D75",
        "#8B5CF6",
        "#2563EB"
    ],
    zmin=0,
    zmax=100,
    labels={
        "x": "Months Since First Purchase",
        "y": "Customer Cohort",
        "color": "Retention (%)"
    },
    title="Customer Cohort Retention Analysis",
    template="plotly_dark"
)

fig_retention.update_traces(
    hovertemplate=(
        "<b>Cohort:</b> %{y}<br>"
        "<b>Months Since First Purchase:</b> %{x}<br>"
        "<b>Retention:</b> %{z:.2f}%"
        "<extra></extra>"
    ),
    colorbar=dict(
        title="Retention (%)",
        ticksuffix="%"
    )
)

fig_retention.update_layout(
    title_font_size=20,
    title_x=0.02,
    xaxis_title="Months Since First Purchase",
    yaxis_title="Customer Cohort",
    margin=dict(
        l=30,
        r=30,
        t=70,
        b=40
    )
)

st.plotly_chart(
    fig_retention,
    use_container_width=True
)


st.markdown("### Cohort Analysis: Key Takeaways")

st.write(
    "**1. Initial Customer Retention:** Every cohort starts "
    "at 100% in its first observed purchase month."
)

st.write(
    "**2. Repeat Purchase Behaviour:** Retention varies "
    "across subsequent months, indicating differences in "
    "customer repeat-purchase activity."
)

st.write(
    "**3. Returning Customers:** Retention can increase "
    "after declining because customers may skip a month "
    "and purchase again later."
)

st.write(
    "**4. Data Availability:** Recent cohorts have fewer "
    "observable months because the dataset ends on "
    "9 December 2011. Blank cells represent unavailable "
    "observation periods."
)


# --------------------------------------------------
# BUSINESS RECOMMENDATIONS
# --------------------------------------------------

st.divider()

st.subheader("Business Recommendations & Action Plan")

st.caption(
    "Recommended actions based on customer behaviour identified "
    "through K-Means clustering."
)

# Count customers in each machine learning cluster
cluster_counts = clusters["Cluster"].value_counts().to_dict()

recommendations = [
    {
        "cluster": 2,
        "name": "High-Value Loyal Customers",
        "priority": "Retention Priority",
        "profile": (
            "Customers with high purchase frequency and high "
            "historical spending."
        ),
        "action": (
            "Introduce VIP loyalty programmes, exclusive rewards, "
            "early access to new products and personalised offers."
        )
    },
    {
        "cluster": 3,
        "name": "At-Risk Established Customers",
        "priority": "Reactivation Priority",
        "profile": (
            "Previously established customers whose recent "
            "purchase activity has declined."
        ),
        "action": (
            "Launch targeted win-back campaigns, personalised "
            "discounts and reminders to encourage repeat purchases."
        )
    },
    {
        "cluster": 1,
        "name": "Recent Developing Customers",
        "priority": "Growth Opportunity",
        "profile": (
            "Customers who purchased recently but have relatively "
            "low order frequency and spending."
        ),
        "action": (
            "Encourage second purchases through product "
            "recommendations, follow-up emails and loyalty offers."
        )
    },
    {
        "cluster": 0,
        "name": "Inactive Low-Value Customers",
        "priority": "Cost-Control Priority",
        "profile": (
            "Customers with long periods since their last purchase "
            "and relatively low historical spending."
        ),
        "action": (
            "Use low-cost re-engagement campaigns and test limited "
            "incentives before investing in expensive retention efforts."
        )
    }
]

# Display recommendations in a 2-column layout
for i in range(0, len(recommendations), 2):

    col1, col2 = st.columns(2)

    for col, recommendation in zip(
        [col1, col2],
        recommendations[i:i + 2]
    ):

        cluster_id = recommendation["cluster"]
        customer_count = cluster_counts.get(cluster_id, 0)

        with col:

            with st.container(border=True):

                st.markdown(
                    f"### {recommendation['name']}"
                )

                st.caption(recommendation["priority"])

                st.metric(
                    "Number of Customers",
                    f"{customer_count:,}"
                )

                st.markdown("**Customer Profile**")

                st.write(recommendation["profile"])

                st.markdown("**Recommended Business Action**")

                st.info(recommendation["action"])


st.divider()

st.subheader("Expected Business Impact")

st.markdown("""
- **Customer Retention:** Strengthen relationships with valuable customers.
- **Revenue Growth:** Encourage repeat purchases from developing customers.
- **Customer Reactivation:** Bring inactive and at-risk customers back.
- **Marketing Efficiency:** Focus promotional spending on customer groups
  with different needs and potential value.
""")

st.caption(
    "Note: These are data-driven business recommendations based on "
    "historical customer patterns. Their actual impact should be "
    "validated through marketing experiments."
)


# --------------------------------------------------
# AI BUSINESS ANALYST ASSISTANT
# --------------------------------------------------

st.divider()

st.subheader("🤖 AI Business Analyst Assistant")

st.caption(
    "Ask questions about sales performance, customer behaviour, "
    "business trends and analytical findings."
)

# Prepare current dashboard context
if not filtered_sales.empty:

    dashboard_context = f"""
    CURRENT DASHBOARD FILTERS:
    Selected countries: {len(selected_countries)} countries
    Start date: {start_date}
    End date: {end_date}

    FILTERED SALES PERFORMANCE:
    Revenue: £{total_revenue:,.2f}
    Orders: {total_orders:,}
    Identified customers: {identified_customers:,}
    Average order value: £{average_order_value:,.2f}

    TOP 5 COUNTRIES BY FILTERED REVENUE:
    {country_revenue.head(5).to_string(index=False)}

    CUSTOMER SEGMENTATION:
    {segment_summary.to_string(index=False)}

    MACHINE LEARNING CLUSTER SUMMARY:
    {cluster_data.to_string(index=False)}

    IMPORTANT:
    Sales figures above use the current dashboard filters.
    Customer segmentation and K-Means results use the
    complete historical customer dataset.
    """

else:
    dashboard_context = """
    The current dashboard filters returned no sales records.
    Do not interpret the filtered sales figures as zero business-wide.
    Customer segmentation and clustering still represent the
    complete historical dataset.
    """



# --------------------------------------------------
# AI ASSISTANT CHAT MANAGEMENT
# --------------------------------------------------

# Initialize chat history
if "ai_chat_history" not in st.session_state:
    st.session_state.ai_chat_history = []

# Chat input directly below the heading
with st.form("ai_chat_form", clear_on_submit=True):
    user_question = st.text_input(
        "Your question",
        placeholder="Ask your business question here...",
        label_visibility="collapsed"
    )

    submitted = st.form_submit_button("Send")

# Process user's question
if submitted and user_question.strip():

    st.session_state.ai_chat_history.append({
        "role": "user",
        "content": user_question
    })

    with st.spinner("Analysing your business data..."):
        try:
            ai_response = get_gemini_response(
                question=user_question,
                dashboard_context=dashboard_context,
                conversation_history=st.session_state.ai_chat_history[:-1],
                analytics_context=analytics_context
            )

            st.session_state.ai_chat_history.append({
                "role": "assistant",
                "content": ai_response
            })

        except Exception as error:
            st.session_state.ai_chat_history.append({
                "role": "assistant",
                "content": "Unable to generate an AI response."
            })
            st.error(f"Technical details: {error}")

# --------------------------------------------------
# CLEAR CHAT OPTION
# --------------------------------------------------

if st.session_state.ai_chat_history:

    if st.button(
        "🗑️ Clear Chat",
        key="clear_ai_chat"
    ):
        st.session_state.ai_chat_history = []
        st.rerun()

# --------------------------------------------------
# DISPLAY CHAT HISTORY (LATEST FIRST)
# --------------------------------------------------

chat_history = st.session_state.ai_chat_history

# Get question-answer pairs
pair_indexes = list(range(0, len(chat_history), 2))

# Display latest conversation first
for i in reversed(pair_indexes):

    user_message = chat_history[i]

    assistant_message = (
        chat_history[i + 1]
        if i + 1 < len(chat_history)
        else None
    )

    # User question
    with st.chat_message("user"):
        st.markdown(user_message["content"])

    # Assistant response
    if assistant_message:
        with st.chat_message("assistant"):
            st.markdown(assistant_message["content"])

    # Delete individual question-answer pair
    if st.button(
        "🗑️ Delete this conversation",
        key=f"delete_chat_pair_{i}"
    ):
        del st.session_state.ai_chat_history[i:i + 2]
        st.rerun()



# --------------------------------------------------
# FOOTER
# --------------------------------------------------


st.divider()

st.caption(
    "AI-Powered Business Intelligence & Customer Analytics Platform"
)

st.caption(
    "Built using Python, Pandas, Scikit-learn, "
    "Streamlit and Plotly."
)

st.divider()

