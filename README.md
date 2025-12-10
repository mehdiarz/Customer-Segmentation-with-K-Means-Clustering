# Customer Segmentation with K-Means Clustering

## 📋 Project Overview
This project implements customer segmentation using unsupervised machine learning techniques. The goal is to group mall customers into distinct clusters based on their annual income and spending behavior to uncover hidden patterns and customer segments.

## 🎯 Objective
Apply K-Means clustering to identify customer segments from the Mall Customers dataset, enabling targeted marketing strategies and personalized customer experiences.

## 📊 Dataset
**File:** `Mall_Customers.csv`

**Features Used:**
- `Annual Income (k$)` - Customer's yearly income in thousands of dollars
- `Spending Score (1-100)` - Customer's spending score assigned by the mall (1-100)

## 🚀 Quick Start

### Prerequisites
```bash
pip install pandas matplotlib seaborn scikit-learn
```

### Run the Project
```bash
python customer_segmentation.py
```

## 📁 Project Structure
```
customer-segmentation/
├── customer_segmentation.py    # Main Python script
├── Mall_Customers.csv          # Dataset
├── README.md                   # Project documentation
├── initial_plot.png            # Initial data visualization
├── elbow.png                   # Elbow method plot
├── silhouette.png              # Silhouette analysis plot
├── clusters_final.png          # Final clustering visualization
├── clustered_customers.csv     # Output with cluster labels
└── report_summary.txt          # Analysis summary
```

## 🔧 Implementation Steps

### 1. Data Exploration & Preprocessing
- Load and inspect the dataset
- Handle missing values (if any)
- Scale features using StandardScaler
- Visualize initial data distribution

### 2. Optimal Cluster Detection
- Apply Elbow Method to determine optimal K
- Calculate Silhouette Scores for validation
- Select K=5 as optimal number of clusters

### 3. Model Training
- Train K-Means with K=5
- Assign cluster labels to each customer
- Visualize clusters with centroids

### 4. Cluster Analysis
- Analyze cluster characteristics
- Assign descriptive names to each cluster
- Provide marketing insights per segment

## 📈 Results

### Identified Customer Segments:
| Cluster | Name | Characteristics | Size | Marketing Strategy |
|---------|------|----------------|------|-------------------|
| 0 | Low-Income High-Spenders | Low income, high spending | ~35 | Target with attractive discounts |
| 1 | High-Income Low-Spenders | High income, low spending | ~39 | Promote luxury goods and exclusivity |
| 2 | Average Customers | Moderate income and spending | ~39 | Maintain with regular promotions |
| 3 | Low-Income Low-Spenders | Low income, low spending | ~23 | Offer budget-friendly options |
| 4 | High-Income High-Spenders | High income, high spending | ~44 | Provide VIP services and premium offers |

### Visualization Outputs:
1. **Initial Plot**: Shows raw data distribution
2. **Elbow Plot**: Determines optimal K=5
3. **Silhouette Plot**: Validates cluster quality
4. **Final Clusters**: Visualizes 5 distinct customer segments

## 📊 Key Metrics
- **Optimal Clusters**: 5
- **Silhouette Score**: ~0.55 (Good separation)
- **Total Customers**: 200
- **Features Used**: 2 (Income & Spending Score)

## 💡 Business Insights

### For Marketing Teams:
1. **Segment 4 (High-Income High-Spenders)**: Focus on retention with loyalty programs
2. **Segment 0 (Low-Income High-Spenders)**: Target with impulse purchase triggers
3. **Segment 1 (High-Income Low-Spenders)**: Convert to higher spending with premium offerings
4. **Segment 3 (Low-Income Low-Spenders)**: Attract with value deals and necessities
5. **Segment 2 (Average Customers)**: Maintain with balanced marketing approaches

## 🛠️ Technical Details

### Algorithms Used:
- **K-Means Clustering**: For unsupervised segmentation
- **StandardScaler**: For feature normalization
- **Elbow Method**: For optimal K determination
- **Silhouette Analysis**: For cluster quality evaluation

### Evaluation Metrics:
- Within-Cluster Sum of Squares (WCSS)
- Silhouette Coefficient
- Cluster interpretability and business relevance

## 📝 Code Features
- Clean, modular implementation
- Comprehensive data visualization
- Automated report generation
- Error handling and logging
- Export functionality for results

## 🎨 Visualizations Included
1. **Scatter Plots**: For data distribution and clustering results
2. **Line Charts**: For elbow method and silhouette analysis
3. **Color-coded Clusters**: For easy segment identification
4. **Centroid Markers**: For cluster center visualization

## 📤 Output Files
- **`clustered_customers.csv`**: Original dataset with cluster labels added
- **`report_summary.txt`**: Detailed analysis and recommendations
- **`.png` files**: All generated visualizations

## 🔍 Future Enhancements
1. Incorporate additional features (age, gender)
2. Try other clustering algorithms (DBSCAN, Hierarchical)
3. Implement real-time clustering for new customers
4. Add predictive modeling for customer behavior
5. Create interactive dashboard for visualization

## 👥 Contributors
- Course: Data Mining Fundamentals
- Project: Exercise 3 - Unsupervised Learning
- Deadline: December 11, 2025

## 📚 References
- Scikit-learn Documentation
- Mall Customer Segmentation Data
- Data Mining Fundamentals Course Materials

## ⚠️ Note
This project is for educational purposes as part of the "مبانی داده کاوی" (Data Mining Fundamentals) course curriculum.

## 🏆 Success Criteria Met
- ✓ Data preprocessing completed
- ✓ Optimal clusters identified (K=5)
- ✓ Clusters visualized and interpreted
- ✓ Business insights generated
- ✓ Comprehensive reporting provided

---

**Happy Clustering!** 🎯✨
