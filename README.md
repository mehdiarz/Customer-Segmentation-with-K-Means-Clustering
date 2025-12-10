English
Project Title: Customer Segmentation with Unsupervised Learning
Objective
Using unsupervised learning techniques to group mall customers into distinct clusters based on their spending patterns and income levels. The goal is to uncover hidden customer segments without any prior knowledge of categorization.

Dataset
The project uses the Mall_Customers.csv dataset containing information about mall customers, including annual income and spending score (1-100).

Project Steps
1. Data Exploration and Preprocessing:

Load and explore the dataset

Clean and preprocess data (handle missing values, normalization)

Use two columns: 'Annual Income (k$)' and 'Spending Score (1-100)'

2. Clustering Algorithm Selection:

Implement K-Means algorithm

3. Model Training and Evaluation:

Apply K-Means to preprocessed data

Determine optimal number of clusters using evaluation metrics (elbow method, silhouette score)

Visualize clusters with centroids

4. Cluster Interpretation:

Analyze characteristics of each cluster

Assign descriptive names to clusters based on unique attributes

5. Reporting:

Prepare comprehensive findings report

How to Run the Code
bash
pip install pandas matplotlib seaborn scikit-learn
python customer_segmentation.py
Results
The project identified 5 customer clusters:

Cluster 0: Low-Income High-Spenders

Cluster 1: High-Income Low-Spenders

Cluster 2: Average Customers

Cluster 3: Low-Income Low-Spenders

Cluster 4: High-Income High-Spenders

Output Files
initial_plot.png: Initial data visualization

elbow.png: Elbow method plot for optimal K

silhouette.png: Silhouette analysis plot

clusters_final.png: Final clustering visualization

clustered_customers.csv: Clustered customer data

report_summary.txt: Project summary report

Dependencies
Python 3.x

pandas

matplotlib

seaborn

scikit-learn

