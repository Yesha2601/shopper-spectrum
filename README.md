# Shopper Spectrum – Customer Segmentation & Product Recommendations

# Project Overview
Shopper Spectrum is a Machine Learning project that analyzes customer purchasing behavior and provides product recommendations using transactional retail data.

The project uses **RFM Analysis, K-Means Clustering, and Collaborative Filtering** to understand customer segments and recommend similar products.

#Features
- Customer segmentation using RFM analysis.
- K-Means clustering to group customers.
- Product recommendations using cosine similarity.
- Interactive dashboard built with Streamlit.
- Visual insights into customer purchasing behavior.

#Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Machine Learning

#Machine Learning Algorithms
1. K-Means Clustering: Groups customers based on purchasing behavior.
2. Collaborative Filtering: Recommends products based on product similarity.
3. StandardScaler: Scales customer features before clustering.

#Project Structure
```text
Shopper-Spectrum/
│
├── app.py
├── train_models.py
├── requirements.txt
├── Online_Retail.csv
├── scaler.pkl
├── kmeans_model.pkl
├── product_similarity.pkl
└── README.md
```

#How to Run Locally

1. Clone the repository:
```bash
git clone https://github.com/Yesha2601/shopper-spectrum.git
```

2. Open the project folder:
```bash
cd shopper-spectrum
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:
```bash
python -m streamlit run app.py
```

# Live Demo
(https://shopper-spectrum-jmpqbdc5r4hl3t99shnrp2.streamlit.app/)
# Author
Yesha Parikh

- GitHub: https://github.com/Yesha2601
- LinkedIn: https://www.linkedin.com/in/yesha-parikh-500865320/
