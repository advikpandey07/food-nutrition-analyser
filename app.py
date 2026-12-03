import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

st.set_page_config(page_title="Food & Nutrition Analyser", page_icon="🥗", layout="wide")

@st.cache_data
def load_data():
    if not os.path.exists("data/gold/gold_nutrition_ml_ready.parquet"):
        from pipeline import run_pipeline
        run_pipeline()
    return pd.read_parquet("data/gold/gold_nutrition_ml_ready.parquet")

df = load_data()

st.title("🥗 Food & Nutrition AI-Ready Analytics Engine")
st.markdown("Automated validation, macro-nutrient density calculation, and category benchmarking.")

# Sidebar Filters
st.sidebar.header("Filter & Benchmark")
selected_categories = st.sidebar.multiselect(
    "Select Food Categories",
    options=df["category"].unique(),
    default=df["category"].unique()[:4]
)

calorie_tier = st.sidebar.multiselect(
    "Calorie Category",
    options=df["calorie_category"].unique().dropna().tolist(),
    default=df["calorie_category"].unique().dropna().tolist()
)

filtered_df = df[
    (df["category"].isin(selected_categories)) & 
    (df["calorie_category"].isin(calorie_tier))
]

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Macro Distribution & Ratios", 
    "⚖️ Category Comparative Analysis", 
    "🔎 Food Explorer",
    "💾 ML-Ready Feature Store"
])

with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Items Analyzed", f"{len(filtered_df):,}")
    col2.metric("Avg Protein Ratio", f"{filtered_df['protein_to_calorie_ratio'].mean():.1f} g/100kcal")
    col3.metric("Avg Caloric Density", f"{filtered_df['caloric_density_100g'].mean():.1f} kcal/100g")
    col4.metric("Categories Inspected", len(selected_categories))

    st.subheader("Protein-to-Calorie Efficiency vs. Caloric Density")
    fig_scatter = px.scatter(
        filtered_df,
        x="caloric_density_100g",
        y="protein_to_calorie_ratio",
        color="category",
        size="serving_size_g",
        hover_data=["food_name", "calories", "protein_g"],
        labels={
            "caloric_density_100g": "Caloric Density (kcal / 100g)",
            "protein_to_calorie_ratio": "Protein / 100 kcal (g)"
        },
        template="plotly_white"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab2:
    st.subheader("Category Comparison: Protein Efficiency & Macros")
    colA, colB = st.columns(2)

    with colA:
        # Box plot of Protein-to-calorie ratio
        fig_box = px.box(
            filtered_df,
            x="category",
            y="protein_to_calorie_ratio",
            color="category",
            title="Protein-to-Calorie Ratio Distribution by Category",
            points="outliers"
        )
        fig_box.update_layout(xaxis_tickangle=-45, showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    with colB:
        # Calorie category distribution stacked bar
        cat_dist = filtered_df.groupby(["category", "calorie_category"], observed=False).size().reset_index(name="count")
        fig_bar = px.bar(
            cat_dist,
            x="category",
            y="count",
            color="calorie_category",
            title="Caloric Density Classification Across Categories",
            barmode="stack",
            color_discrete_sequence=px.colors.sequential.Teal
        )
        fig_bar.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_bar, use_container_width=True)

    # Radar/Spider Chart for Average Category Profiles
    st.subheader("Average Macronutrient Footprint by Category")
    avg_macros = filtered_df.groupby("category")[["protein_g", "carbohydrates_g", "fat_g", "fiber_g"]].mean().reset_index()

    fig_radar = go.Figure()
    for _, row in avg_macros.iterrows():
        fig_radar.add_trace(go.Scatterpolar(
            r=[row["protein_g"], row["carbohydrates_g"], row["fat_g"], row["fiber_g"], row["protein_g"]],
            theta=["Protein (g)", "Carbs (g)", "Fat (g)", "Fiber (g)", "Protein (g)"],
            fill='toself',
            name=row["category"]
        ))
    fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True)), showlegend=True)
    st.plotly_chart(fig_radar, use_container_width=True)

with tab3:
    st.subheader("Inspect Filtered Food Records")
    st.dataframe(
        filtered_df[[
            "food_id", "food_name", "category", "calories", "protein_g", 
            "protein_to_calorie_ratio", "calorie_category", "carb_to_fiber_ratio"
        ]].sort_values(by="protein_to_calorie_ratio", ascending=False),
        use_container_width=True
    )

with tab4:
    st.subheader("ML-Ready Dataset Export")
    st.markdown("Processed pipeline output with imputed values and engineered continuous/categorical features.")
    st.write(filtered_df.head(20))
    
    csv_bytes = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Clean Feature Store (CSV)",
        data=csv_bytes,
        file_name="gold_food_features.csv",
        mime="text/csv"
    )
