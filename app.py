
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Music Clustering AI",
    page_icon="🎵",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM STYLE
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101522;
    color: white;
}
[data-testid="stSidebar"] {
    background-color: #171f30;
}
div[data-testid="stMetric"] {
    background-color: #202b40;
    padding: 20px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("Spotify-2000.csv")

df = load_data()

# --------------------------------------------------
# FEATURES
# --------------------------------------------------

features = [
    "Energy",
    "Valence",
    "Beats Per Minute (BPM)",
    "Popularity"
]

# Check required columns
missing_columns = [col for col in features if col not in df.columns]

if missing_columns:
    st.error(f"Missing columns: {missing_columns}")
    st.stop()

# Convert features to numeric
for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=features).copy()

# --------------------------------------------------
# K-MEANS MODEL
# --------------------------------------------------

@st.cache_resource
def train_model(data, n_clusters):
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(data[features])

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    clusters = model.fit_predict(X_scaled)

    return scaler, model, clusters

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🎵 Music Clustering")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Cluster Analysis",
        "Song Explorer",
        "Song Prediction"
    ]
)

n_clusters = st.sidebar.slider(
    "Number of Clusters",
    min_value=2,
    max_value=10,
    value=5
)

scaler, model, clusters = train_model(df, n_clusters)

df["Cluster"] = clusters

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🎵 Music Genre & Song Clustering")

st.caption(
    "Discover music patterns and similar songs using K-Means clustering."
)

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Songs", f"{len(df):,}")
    col2.metric("Number of Clusters", n_clusters)
    col3.metric("Artists", df["Artist"].nunique())

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        cluster_counts = (
            df["Cluster"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        cluster_counts.columns = ["Cluster", "Songs"]

        fig = px.bar(
            cluster_counts,
            x="Cluster",
            y="Songs",
            color="Cluster",
            title="Songs per Cluster",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.pie(
            cluster_counts,
            names="Cluster",
            values="Songs",
            title="Cluster Distribution",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

# --------------------------------------------------
# CLUSTER ANALYSIS
# --------------------------------------------------

elif page == "Cluster Analysis":

    st.subheader("Musical Characteristics of Clusters")

    cluster_means = (
        df.groupby("Cluster")[features]
        .mean()
        .reset_index()
    )

    fig = px.imshow(
        cluster_means.set_index("Cluster"),
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="Viridis",
        title="Average Musical Features by Cluster",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.scatter(
            df,
            x="Energy",
            y="Valence",
            color="Cluster",
            hover_data=["Title", "Artist"],
            title="Energy vs Valence",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.scatter(
            df,
            x="Beats Per Minute (BPM)",
            y="Popularity",
            color="Cluster",
            hover_data=["Title", "Artist"],
            title="Tempo vs Popularity",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Statistics")

    st.dataframe(
        cluster_means,
        use_container_width=True
    )

# --------------------------------------------------
# SONG EXPLORER
# --------------------------------------------------

elif page == "Song Explorer":

    st.subheader("Explore Spotify Songs")

    selected_cluster = st.selectbox(
        "Select Cluster",
        ["All"] + sorted(df["Cluster"].unique().tolist())
    )

    filtered_df = df.copy()

    if selected_cluster != "All":
        filtered_df = filtered_df[
            filtered_df["Cluster"] == selected_cluster
        ]

    search = st.text_input("Search by song or artist")

    if search:
        filtered_df = filtered_df[
            filtered_df["Title"].astype(str).str.contains(
                search, case=False, na=False
            )
            |
            filtered_df["Artist"].astype(str).str.contains(
                search, case=False, na=False
            )
        ]

    st.write(f"Found songs: {len(filtered_df)}")

    display_columns = [
        "Title",
        "Artist",
        "Top Genre",
        "Year",
        "Energy",
        "Valence",
        "Beats Per Minute (BPM)",
        "Popularity",
        "Cluster"
    ]

    st.dataframe(
        filtered_df[display_columns],
        use_container_width=True
    )

# --------------------------------------------------
# SONG PREDICTION
# --------------------------------------------------

elif page == "Song Prediction":

    st.subheader("🎧 Find Your Song's Cluster")

    st.write(
        "Enter the musical characteristics of a song "
        "to discover its cluster."
    )

    col1, col2 = st.columns(2)

    with col1:
        energy = st.slider(
            "Energy",
            0, 100, 50
        )

        valence = st.slider(
            "Valence",
            0, 100, 50
        )

    with col2:
        bpm = st.slider(
            "Beats Per Minute (BPM)",
            40, 220, 120
        )

        popularity = st.slider(
            "Popularity",
            0, 100, 50
        )

    if st.button("Predict Cluster", type="primary"):

        new_song = pd.DataFrame(
            [[energy, valence, bpm, popularity]],
            columns=features
        )

        scaled_song = scaler.transform(new_song)

        prediction = model.predict(scaled_song)[0]

        st.success(
            f"Your song belongs to Cluster {prediction}"
        )

        similar_songs = df[
            df["Cluster"] == prediction
        ]

        st.subheader("Songs in the Same Cluster")

        st.dataframe(
            similar_songs[
                ["Title", "Artist", "Top Genre", "Energy", "Valence"]
            ].head(10),
            use_container_width=True
        )

st.divider()

st.caption("Music Clustering AI | K-Means Machine Learning")
