# 🛒 Amazon Sales Dashboard

An interactive Streamlit dashboard that analyses Amazon product data: how discounts relate to customer ratings, what customers say in their reviews, which products rank best, which products look unusual, and whether a product's rating can be predicted.

**🔗 Live app:** 

https://amezonsalesprojects-nsawwj4dzqgnavxzyehuhb.streamlit.app/
---

## Overview

The project takes a raw Amazon product listing file (`amazon.csv`, 1,465 products and 16 columns), cleans it, and walks through seven connected analyses. Every result is shown on one dashboard page with tables, charts and short written conclusions, so a non-technical reader can follow the story from top to bottom.

**Main question:** *Do bigger discounts lead to happier customers?*

## Dashboard Sections

| # | Section | What it does |
|---|---------|--------------|
| 1 | **Data Overview & Cleaning** | Converts prices, discount percentages, ratings and rating counts to numbers, fills missing values, removes duplicates |
| 2 | **Distributions & Outliers** | Histograms, box plots and skewness checks for price, discount, rating and rating count |
| 3 | **Do Discounts Affect Ratings?** | Scatter plot, discount-range comparison, Pearson and Spearman correlation, and three regression models that control for price, rating count and category |
| 4 | **Review Sentiment Analysis** | VADER sentiment scoring of review text, sentiment mix by category, Kruskal-Wallis test, and rating-versus-sentiment mismatches |
| 5 | **Product Ranking Score** | A weighted score built from adjusted rating, popularity, discount and price, plus a sensitivity test with changed weights |
| 6 | **Anomaly Detection** | Compares the IQR rule with a from-scratch Isolation Forest and classifies the most unusual products |
| 7 | **Rating Prediction Models** | Baseline, Linear Regression and Gradient Boosting (both written in NumPy), with cross-validation, error analysis and feature importance |

## Key Takeaways

- **Discounts and ratings are almost unrelated.** The correlations are close to zero, and discounts explain very little of the variation in ratings even after controlling for price, rating count and category.
- **Correlation is not causation.** Brand and product quality can affect both discount and rating, sellers may discount to attract buyers, and not every buyer leaves a rating.
- **Ratings are adjusted for popularity.** A Bayesian-style adjusted rating stops products with only a handful of ratings from topping the list.
- **Anomalies are explained, not just flagged.** The most unusual products are labelled, for example possible data error, suspicious discount, unusually popular product or potential commercial opportunity.

## Dataset

`amazon.csv` is expected in the project root. Columns used:

`product_id`, `product_name`, `category`, `discounted_price`, `actual_price`, `discount_percentage`, `rating`, `rating_count`, `review_title`, `review_content`

## Tech Stack

- **Python**, **pandas**, **NumPy**
- **Matplotlib**, **Seaborn** for charts
- **SciPy**, **statsmodels** for statistical tests and regression
- **vaderSentiment** for review sentiment
- **Streamlit** for the dashboard

## Run Locally

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <your-repo-folder>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the dashboard
streamlit run Amazon_sale_report_dashboard.py
```

Example `requirements.txt`:

```
streamlit
pandas
numpy
matplotlib
seaborn
scipy
statsmodels
vaderSentiment
```

## Project Structure

```
├── Amazon_sale_report_dashboard.py   # Streamlit app (analysis + dashboard)
├── amazon.csv                        # Source dataset
├── requirements.txt                  # Python dependencies
└── README.md
```

## Limitations

- Reviews are combined into one text per product, which can hide negative opinions in the average sentiment score.
- VADER scores words rather than meaning, so it can misread sarcasm and complaints about delivery or packaging.
- Ratings and reviews come from different customers, and categories with few products give less reliable results.
- The data is observational, so the findings show association, not cause.

## Author

**Himanshu Wadhai**

