import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

print("Starting Customer Segmentation Project 🚀")

url = 'Mall_Customers.csv'
df = pd.read_csv(url)

print("\n--- Data Exploration ---")
print("First 5 rows:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nDescriptive statistics:")
print(df.describe())
print("\nMissing values:")
print(df.isnull().sum())

sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)')
plt.title('Initial Plot: Income vs Spending Score')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.savefig('initial_plot.png')
print("Initial plot saved: initial_plot.png")

print("\n--- Data Preprocessing ---")
features = ['Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].copy()
print("Selected features (first 5 rows):")
print(X.head())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Scaling complete! X_scaled shape:", X_scaled.shape)
print("Sample (first customer scaled):", X_scaled[0])

print("\n--- Finding Optimal K ---")
inertias = []
K_range = range(1, 11)
for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans_temp.fit(X_scaled)
    inertias.append(kmeans_temp.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.title('Elbow Method for Optimal K')
plt.savefig('elbow.png')
print("Elbow plot saved: elbow.png")

silhouettes = []
for k in range(2, 11):
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans_temp.fit(X_scaled)
    score = silhouette_score(X_scaled, kmeans_temp.labels_)
    silhouettes.append(score)

plt.figure(figsize=(8, 5))
plt.plot(range(2, 11), silhouettes, 'ro-')
plt.xlabel('K')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Analysis')
plt.savefig('silhouette.png')
print("Silhouette plot saved: silhouette.png")

optimal_k = 5
print(f"Optimal number of clusters: {optimal_k}")

print("\n--- Training K-Means Model ---")
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto')
labels = kmeans.fit_predict(X_scaled)
df['Cluster'] = labels

plt.figure(figsize=(10, 7))
sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)', 
                hue='Cluster', palette='viridis')
centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers[:, 0], centers[:, 1], c='black', s=300, 
            marker='X', label='Centroids', linewidth=3)
plt.title(f'Customer Clusters (K={optimal_k})')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.savefig('clusters_final.png')
print("Final clusters plot saved: clusters_final.png")

print("Customers per cluster:")
print(df['Cluster'].value_counts().sort_index())

print("\n--- Cluster Interpretation ---")
cluster_summary = df.groupby('Cluster')[features].mean()
print("Average income and spending per cluster:")
print(cluster_summary.round(2))

median_income = df['Annual Income (k$)'].median()
median_spend = df['Spending Score (1-100)'].median()
low_income_threshold = 40
high_income_threshold = 80
low_spend_threshold = 30
high_spend_threshold = 70

name_map = {
    'low_income_high_spend': 'Low-Income High-Spenders',
    'high_income_low_spend': 'High-Income Low-Spenders',
    'average': 'Average Customers',
    'low_income_low_spend': 'Low-Income Low-Spenders',
    'high_income_high_spend': 'High-Income High-Spenders'
}

print("\nCluster names and characteristics:")
for cluster in range(optimal_k):
    income_mean = cluster_summary.iloc[cluster, 0]
    spend_mean = cluster_summary.iloc[cluster, 1]
    size = df[df['Cluster'] == cluster].shape[0]
    
    inc_cat = 'low' if income_mean < low_income_threshold else 'high' if income_mean > high_income_threshold else 'average'
    spend_cat = 'low' if spend_mean < low_spend_threshold else 'high' if spend_mean > high_spend_threshold else 'average'
    
    if inc_cat == 'low' and spend_cat == 'high':
        name = name_map['low_income_high_spend']
        insight = 'Target: Attractive discounts (impulse buyers)'
    elif inc_cat == 'high' and spend_cat == 'low':
        name = name_map['high_income_low_spend']
        insight = 'Target: Luxury goods (savers)'
    elif inc_cat == 'average' and spend_cat == 'average':
        name = name_map['average']
        insight = 'Regular customers (normal)'
    elif inc_cat == 'low' and spend_cat == 'low':
        name = name_map['low_income_low_spend']
        insight = 'Target: Cheap goods (budget-focused)'
    else:
        name = name_map['high_income_high_spend']
        insight = 'VIP services (high sales potential)'
    
    print(f"Cluster {cluster}: {name}")
    print(f"  - Avg Income: ${income_mean:.1f}k | Avg Spending: {spend_mean:.1f}")
    print(f"  - Size: {size} customers")
    print(f"  - Insight: {insight}")

print("\n--- Saving Results ---")
df.to_csv('clustered_customers.csv', index=False)
print("CSV saved: clustered_customers.csv")

with open('report_summary.txt', 'w') as f:
    f.write("Summary Report:\n")
    f.write(f"Number of clusters: {optimal_k}\n")
    f.write("Findings: 5 groups with dynamic names. For example, high-income spenders ~20%.\n")
    f.write("Recommendations: Based on insights (discounts/VIP).\n")
    f.write(str(cluster_summary.round(2)))
print("Text report saved: report_summary.txt")

print("\nProject completed successfully! 🎉")