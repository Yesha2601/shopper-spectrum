
import pandas as pd
import numpy as np
import pickle



from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity



def run_pipeline(data_path=r"C:\Users\yessh\Downloads\online_retail.csv"):

    print("STEP 1: Loading & Cleaning Dataset...")

    # Load dataset
    try:
        df = pd.read_csv(data_path, encoding="ISO-8859-1")
    except UnicodeDecodeError:
        df = pd.read_csv(data_path, encoding="latin1")

    print(f"Raw record count: {len(df):,}")

    # Drop records where CustomerID is missing
    df = df.dropna(subset=["CustomerID"])
    df["CustomerID"] = df["CustomerID"].astype(int)

    # Exclude cancelled invoices
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df = df[~df["InvoiceNo"].str.startswith("C")]

    # Remove non-positive quantities and prices
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    # Clean descriptions
    df["Description"] = (
        df["Description"].astype(str).str.strip().str.upper()
    )
    df = df[df["Description"] != "NAN"]

    # Convert invoice date
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # Calculate total amount
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

    print(f"Cleaned record count: {len(df):,}")


    print("\nSTEP 2: Computing RFM Features...")

    # Reference date
    ref_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    # Calculate RFM
    rfm = df.groupby("CustomerID").agg({
        "InvoiceDate": lambda x: (ref_date - x.max()).days,
        "InvoiceNo": "nunique",
        "TotalAmount": "sum"
    }).rename(columns={
        "InvoiceDate": "Recency",
        "InvoiceNo": "Frequency",
        "TotalAmount": "Monetary"
    })

    print("RFM Summary (Head):")
    print(rfm.head())


    print("\nSTEP 3: Training K-Means Clustering Model (k=4)...")

    # Scale RFM features
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm)

    # Create K-Means model
    kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

    # Save Scaler
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Save K-Means model
    with open("kmeans_model.pkl", "wb") as f:
        pickle.dump(kmeans, f)

    print("Saved scaler.pkl and kmeans_model.pkl successfully!")


    print("\nSTEP 4: Computing Product Collaborative Filtering Matrix...")

    # Select top 1500 most frequent products
    top_items = df["Description"].value_counts().head(1500).index

    df_filtered = df[df["Description"].isin(top_items)]

    # Create Product-Customer Matrix
    item_matrix = df_filtered.pivot_table(
        index="Description",
        columns="CustomerID",
        values="Quantity",
        aggfunc="sum"
    ).fillna(0)

    print("Collaborative Matrix Shape:", item_matrix.shape)

    # Calculate Cosine Similarity
    sim_scores = cosine_similarity(item_matrix)

    similarity_df = pd.DataFrame(
        sim_scores,
        index=item_matrix.index,
        columns=item_matrix.index
    )

    # Save Product Similarity Model
    with open("product_similarity.pkl", "wb") as f:
        pickle.dump(similarity_df, f)

    print("Saved product_similarity.pkl successfully!")

    print("\nSUCCESS: All 3 .pkl files generated!")


if __name__ == "__main__":
    run_pipeline()