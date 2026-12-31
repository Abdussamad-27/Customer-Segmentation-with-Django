# Customer Segmentation with Django

A Machine Learning web application that groups shopping mall customers based on their annual income and spending behaviour using **K-Means and Hierarchical Clustering**.

The application helps understand different customer groups so businesses can plan better marketing strategies and personalized offers.

## Project Overview

Customer Segmentation is an unsupervised Machine Learning technique used to divide customers into meaningful groups based on their characteristics.

This project uses customer information such as:
- Customer ID
- Age
- Annual Income
- Spending Score (1–100)

Two clustering algorithms are implemented and compared to understand customer spending patterns.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Django | Web application framework |
| Pandas | Data handling and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning algorithms |
| SciPy | Hierarchical clustering |
| Matplotlib | Data visualization |
| HTML & CSS | Frontend development |

## Machine Learning Algorithms

### 1. K-Means Clustering
- Groups customers into a predefined number of clusters.
- Uses the Elbow Method to help identify a suitable number of clusters.
- Helps identify different customer spending patterns.

### 2. Hierarchical Clustering
- Uses Agglomerative Clustering.
- Applies Ward linkage.
- Uses a Dendrogram to visualize hierarchical relationships between customers.

## Key Features

- **Home Page:** Introduction to the customer segmentation project.
- **Data Page:** Displays the first 10 customer records and basic statistical information.
- **Clustering Page:** Allows users to select a clustering algorithm and number of clusters (2–8).
- **Results Page:** Displays customer clusters, scatter plots, average income and spending score for each cluster.
- **Algorithm Comparison:** Compares K-Means and Hierarchical Clustering side by side.
- **Model Evaluation:** Uses Silhouette Score to evaluate and compare clustering performance.
- **Cluster Interpretation:** Provides understandable labels such as High Income, Low Spending.

## Project Workflow

1. Load the customer dataset using Pandas.
2. Explore and understand the dataset.
3. Select Annual Income and Spending Score.
4. Apply StandardScaler for feature scaling.
5. Implement K-Means clustering.
6. Visualize the Elbow Method.
7. Implement Hierarchical Clustering.
8. Visualize the Dendrogram.
9. Evaluate both algorithms using Silhouette Score.
10. Display results and visualizations in the Django application.

## Dataset

**File:** `customers.csv`

The dataset contains customer information, including:
- Customer ID
- Age
- Annual Income
- Spending Score

The clustering process uses Annual Income and Spending Score to group customers.

## Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Abdussamad-27/Customer-Segmentation-with-Django.git
```

### 2. Navigate to the Project Folder

```bash
cd Customer-Segmentation-with-Django
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Required Libraries

```bash
pip install django pandas numpy scikit-learn scipy matplotlib
```

### 6. Run the Django Server

```bash
python manage.py runserver
```

### 7. Open the Application

Visit the following URL in your browser:

```text
http://127.0.0.1:8000/
```

## Project Objective

The main objective of this project is to apply unsupervised Machine Learning algorithms in a practical Django web application.

It demonstrates how customer data can be analyzed, segmented, visualized and interpreted to support business decision-making.

## Author

**Abdussamad S**

GitHub: [@Abdussamad-27](https://github.com/Abdussamad-27)

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback.
