
import streamlit as st
import pandas as pd
import numpy as np
import pickle



# Configure the Streamlit page
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS to style the dashboard
st.markdown("""
<style>
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #F8F9FA;
    }

    /* Button styling */
    div.stButton > button {
        color: #FF4B4B;
        border: 1px solid #FF4B4B;
        background-color: #FFFFFF;
        border-radius: 6px;
        padding: 6px 20px;
        font-weight: 500;
        transition: all 0.2s ease-in-out;
    }

    div.stButton > button:hover {
        background-color: #FF4B4B;
        color: #FFFFFF;
        border-color: #FF4B4B;
    }

    /* Cluster result */
    .cluster-id {
        color: #198754;
        font-size: 20px;
        font-weight: bold;
        margin-top: 15px;
    }

    /* Segment text */
    .segment-text {
        font-size: 16px;
        margin-top: 5px;
    }
</style>
""", unsafe_allow_html=True)


# Load cached model artifacts
@st.cache_resource
def load_models():
    try:
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)

        with open("kmeans_model.pkl", "rb") as f:
            kmeans = pickle.load(f)

        with open("product_similarity.pkl", "rb") as f:
            similarity_df = pickle.load(f)

        return scaler, kmeans, similarity_df, True

    except FileNotFoundError:
        return None, None, None, False


# Load all models
scaler, kmeans, similarity_df, loaded = load_models()

# Sidebar Navigation
st.sidebar.markdown("### Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Home", "Clustering", "Recommendation"],
    format_func=lambda x: {
        "Home": "🖥 Home",
        "Clustering": "📅 Clustering",
        "Recommendation": "🎟 Recommendation"
    }[x]
)

# -------------------------------------------------------------
# PAGE 1: HOME
# -------------------------------------------------------------

if page == "Home":
    st.title("🛒 Shopper Spectrum: E-Commerce Analytics")

    st.subheader("Customer Segmentation and Product Recommendations")

    st.markdown("""
    Welcome to the **Shopper Spectrum** analytics platform.

    This portal provides two real-time intelligence engines:

    1. **Customer Segmentation Module:**
       * Uses **Recency, Frequency, and Monetary (RFM)** behavioral parameters.
       * Segments shoppers into actionable business groups.

    2. **Product Recommender Module:**
       * Powered by **Item-Based Collaborative Filtering** with Cosine Similarity.
       * Recommends the top 5 most frequently co-purchased items
         for any queried product.
    """)

    if not loaded:
        st.warning(
            "⚠️ Model files are missing. Please run train_models.py first."
        )


# -------------------------------------------------------------
# PAGE 2: CLUSTERING (Customer Segmentation)
# -------------------------------------------------------------

elif page == "Clustering":

    st.title("Customer Segmentation")

    # Input fields
    recency = st.number_input(
        "Recency (days since last purchase)",
        min_value=1,
        max_value=730,
        value=325,
        step=1
    )

    frequency = st.number_input(
        "Frequency (number of purchases)",
        min_value=1,
        max_value=1000,
        value=1,
        step=1
    )

    monetary = st.number_input(
        "Monetary (total spend)",
        min_value=0.0,
        max_value=2000000.0,
        value=765322.00,
        step=100.0,
        format="%.2f"
    )

    if st.button("Predict Segment"):

        if loaded:

            # Transform user input through StandardScaler
            user_features = np.array([[recency, frequency, monetary]])

            user_scaled = scaler.transform(user_features)

            cluster_id = int(kmeans.predict(user_scaled)[0])

            # Cluster labels
            cluster_labels = {
                0: "High-Value Shopper",
                1: "Regular Shopper",
                2: "Occasional Shopper",
                3: "At-Risk Shopper"
            }

            label_text = cluster_labels.get(
                cluster_id,
                "Occasional Shopper"
            )

            # Display result
            st.markdown(
                f"<p class='cluster-id'>{cluster_id}</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                f"<p class='segment-text'>This customer belongs to: "
                f"<b>{label_text}</b></p>",
                unsafe_allow_html=True
            )

        else:
            st.error(
                "Error: Model files not found. "
                "Please ensure scaler.pkl and kmeans_model.pkl exist."
            )


# -------------------------------------------------------------
# PAGE 3: RECOMMENDATION (Product Recommender)
# -------------------------------------------------------------

elif page == "Recommendation":

    st.title("Product Recommender")

    # Product input
    product_name = st.text_input(
        "Enter Product Name",
        value="GREEN VINTAGE SPOT BEAKER"
    )

    if st.button("Recommend"):

        if loaded:

            query = product_name.strip().upper()

            if query in similarity_df.index:

                # Retrieve similarity scores
                scores = similarity_df[query].sort_values(
                    ascending=False
                )

                # Exclude queried product and select top 5
                recs = scores.iloc[1:6].index.tolist()

                st.write("**Recommended Products:**")

                for item in recs:
                    st.write(item)

            else:
                st.error(
                    f"Product '{query}' not found in the transaction catalog."
                )

        else:
            st.error(
                "Error: product_similarity.pkl file not found. "
                "Please run the training script first."
            )
