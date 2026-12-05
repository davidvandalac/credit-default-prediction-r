# credit-default-prediction-r
Credit card default prediction in R: logistic regression, decision trees, KNN, neural networks and fuzzy clustering.

The goal is to predict which credit card clients will miss next month's payment, a standard credit scoring problem. I used the UCI Credit Card Default dataset (a Taiwanese bank, April–September 2005), drew a random sample of 3,000 clients and removed 82 multivariate outliers using Mahalanobis distance. That left 2,918 clients, 22.8% of whom defaulted. The data was split 70/30, stratified on default, so every model is scored on the same 874 test clients.

## Results

| Model | Accuracy | Sensitivity (defaulters caught) | Specificity | Kappa |
|---|---|---|---|---|
| Logistic regression | 81.5% | 26.1% | 97.8% | 0.31 |
| Classification tree (pruned) | **82.0%** | 31.2% | 97.0% | 0.36 |
| KNN (k = 15) | 81.7% | 27.1% | 97.8% | 0.32 |
| Neural network, 5 hidden neurons | 78.7% | 41.7% | 89.6% | 0.34 |
| Neural network, 3 hidden neurons | 78.6% | **49.3%** | 87.3% | **0.38** |

What I took from it:

- Accuracy barely separates the models. They all land between 78.6% and 82%, and predicting "no default" for everyone would already score 77.2%. The real differences show up in sensitivity.
- The most accurate model is a single rule. Pruning with the 1-SE rule cut the tree from 88 splits to one: a client who is 2 or more months late on the latest payment (`PAY_0 >= 2`) is flagged as a likely defaulter.
- The 3-neuron network catches almost half of the defaulters, compared with about a quarter for logistic regression, but it also turns away more good clients. If an unpaid loan costs the bank more than rejecting a good client, this is the model I'd use.
- Recent payment behavior matters much more than demographics. In the logistic regression each extra month of delay roughly doubles the odds of default (OR = 2.12), while age, sex and education aren't significant.

![Fuzzy C-Means clusters](images/05_fcm_clusters_pca.png)

## Also in the project

- Fuzzy C-Means clustering (k = 2, chosen by elbow and silhouette) on the 7 standardized numeric variables. It separates a larger group with lower limits that pays slightly more reliably (69% of clients) from a group with higher limits and more payment delays (31%). The overall silhouette is 0.28, so the two groups overlap a lot.
- Multinomial logistic regression predicting education level from the financial variables. It reaches 53.7% accuracy, so credit data says little about a client's education.
- A regression tree for credit limit. The RMSE is about NT$100,758, roughly 62% of the average limit, which suggests the limit depends on things the dataset doesn't have, like income and collateral.

## Running the code

1. Download `UCI_Credit_Card.csv` from [Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) and put it in the same folder as `analysis.R`.
2. Install the packages:
   ```r
   install.packages(c("dplyr","ggplot2","e1071","nnet","rpart","rpart.plot","class","neuralnet","caret","corrplot","cluster","factoextra","Hmisc"))
   ```
3. Set the working directory to that folder and run `analysis.R`. Random seeds are fixed with `set.seed()`.

## Limitations

All classifiers use a 0.5 probability cutoff. With only 23% defaulters, that pushes the classic models toward predicting "no default", which is why their sensitivity is low. Lowering the cutoff or weighting the classes would be the next thing to try.

Author: David Vandalac
