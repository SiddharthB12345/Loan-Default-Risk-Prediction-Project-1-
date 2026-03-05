Loan Default Risk Prediction

Overview

This project explores how machine learning can be used to predict loan default risk using structured borrower and loan data. The goal was not simply to build a classifier, but to walk through a realistic modeling workflow that moves from understanding the data to evaluating how different modeling choices affect real-world decision outcomes. The dataset contains 255,347 loan records with 16 usable features after removing an ID column. The target variable (Default) is binary, with roughly 11.6% of borrowers labeled as defaulters. This naturally imbalanced distribution reflects real credit datasets where default events are relatively rare, making it important to design models that can detect minority-class events effectively.

Understanding the Data

Before modeling, I explored how borrower characteristics differed between defaulters and non-defaulters. Several patterns emerged during this stage. Borrowers who defaulted tended to be younger, had lower income and credit scores, shorter employment histories, higher interest rates, and higher debt-to-income ratios. These trends are consistent with financial intuition: borrowers with less financial stability or greater repayment burden appear more vulnerable to default. The dataset contained no missing values, so the focus remained on understanding feature behavior rather than performing extensive cleaning or imputation.

Modeling Process

To ensure fair evaluation, the data was split using a stratified 75/25 train-test split so that both sets preserved the original class imbalance. Numeric variables were standardized and categorical variables were one-hot encoded using a ColumnTransformer inside a scikit-learn Pipeline, which ensured that preprocessing was applied consistently without data leakage. I began with a baseline Logistic Regression model. Although the model achieved a ROC-AUC of approximately 0.75, its recall at the default decision threshold of 0.5 was extremely low, meaning that very few defaulters were correctly identified. This illustrated an important lesson in applied machine learning: a model can appear statistically strong in terms of ranking ability while still performing poorly when making actual classification decisions.

Lowering the classification threshold substantially improved recall, demonstrating how decision boundaries influence model behavior. However, instead of relying only on threshold adjustments, I introduced class-weighted learning so that the model would treat default cases as more important during training. A class-weighted Logistic Regression increased recall dramatically to roughly 70 percent, confirming that cost-sensitive learning plays a critical role when working with imbalanced data.

To capture non-linear relationships and potential interactions between features, I then trained Random Forest models. The unweighted Random Forest behaved similarly to the baseline logistic model, showing reasonable ranking performance but extremely poor recall. Once class weighting was applied, the Random Forest produced the most balanced results across evaluation metrics. To verify that performance was not dependent on a single data split, I performed five-fold stratified cross-validation on the training set, which produced a mean ROC-AUC close to 0.75.

Model Performance

The final class-weighted Random Forest achieved a ROC-AUC of approximately 0.76 on the holdout test set, with recall around 0.61 and an F1 score close to 0.36. Compared with the baseline logistic regression model, which detected only about three percent of defaulters at the default threshold, the final model improved defaulter detection by roughly twenty times while maintaining stable ranking performance. The cross-validation results were consistent with the holdout evaluation, suggesting that the model’s predictive ability is not dependent on a single training split.

Key Insights

One of the most important insights from this project is that overall ranking performance remained relatively stable across models. The dataset contained consistent predictive signal, as reflected by ROC-AUC values around 0.75 regardless of algorithm choice. The largest improvements came from modifying how the models handled class imbalance rather than from switching algorithms alone. This reinforced the importance of aligning evaluation metrics with the underlying business objective. In credit risk settings, failing to identify defaulters can lead directly to financial losses, making recall a more meaningful metric than raw accuracy.

Feature importance analysis from the final Random Forest indicated that age, interest rate, income, months employed, and loan amount were among the strongest predictors of default. These findings align with financial risk theory, where borrower stability and loan pricing are central drivers of repayment behavior. Interestingly, credit score and debt-to-income ratio showed lower importance than expected, suggesting that default risk may emerge from interactions among multiple factors rather than any single variable dominating the prediction.

Business Perspective

From a practical standpoint, the final cost-sensitive Random Forest model identifies over sixty percent of defaulters while maintaining a manageable number of false positives. This reflects a realistic tradeoff between minimizing financial losses and avoiding excessive rejection of creditworthy borrowers. Rather than optimizing a single metric in isolation, the modeling process focused on understanding how different techniques—such as threshold tuning, class weighting, and ensemble learning—affect decision quality in a real-world credit risk scenario.

How to Run
pip install -r requirements.txt
python project_1_final.py