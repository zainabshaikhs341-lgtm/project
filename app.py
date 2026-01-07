import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
import altair as alt

st.title("Mall Customer Segmentation")

# Load dataset
df = pd.read_csv('/content/drive/MyDrive/Mall_Customers.csv')

# Rename columns
df.rename(columns={
    'Annual Income (k$)': 'Income',
    'Spending Score (1-100)': 'SpendingScore',
    'Genre': 'Gender'
}, inplace=True)

# Features
X = df[['Age', 'Income', 'SpendingScore']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Load KMeans model (make sure path is correct)
kmeans = joblib.load('/content/drive/MyDrive/kmeans_model.pkl')

# Predict clusters
df['Cluster'] = kmeans.predict(X_scaled)

# Show top rows
st.write(df.head())

# Colored scatter plot using Altair
chart = alt.Chart(df).mark_circle(size=80).encode(
    x='Income',
    y='SpendingScore',
    color='Cluster:N',   # :N = nominal/categorical
    tooltip=['Age', 'Income', 'SpendingScore', 'Cluster']
).interactive()

st.altair_chart(chart, use_container_width=True)
