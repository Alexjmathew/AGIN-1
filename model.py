import pandas as pd
import numpy as np
from datetime import date
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder, PowerTransformer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, \
    StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import joblib
import os


def train_and_save_model():
    print("Training model...")

    # Load data
    df = pd.read_csv('EasyVisa.csv')
    current_year = date.today().year
    df['company_age'] = current_year - df['yr_of_estab']
    df.drop(['case_id', 'yr_of_estab'], axis=1, inplace=True)

    # Balance classes
    denied_df = df[df['case_status'] == 'Denied']
    certified_df = df[df['case_status'] == 'Certified']
    denied_oversampled = denied_df.sample(len(certified_df), replace=True, random_state=42)
    balanced_df = pd.concat([certified_df, denied_oversampled])

    X = balanced_df.drop('case_status', axis=1)
    y = balanced_df['case_status'].apply(lambda x: 1 if x == 'Denied' else 0)

    # Define preprocessing pipeline
    or_columns = ['has_job_experience', 'requires_job_training', 'full_time_position', 'education_of_employee']
    oh_columns = ['continent', 'unit_of_wage', 'region_of_employment']
    num_features = ['no_of_employees', 'prevailing_wage', 'company_age']

    preprocessor = ColumnTransformer(
        transformers=[
            ("OneHot", OneHotEncoder(handle_unknown='ignore', sparse_output=False), oh_columns),
            ("Ordinal", OrdinalEncoder(), or_columns),
            ("PowerTrans", PowerTransformer(method='yeo-johnson'), ['no_of_employees', 'company_age']),
            ("Scale", StandardScaler(), ['prevailing_wage'])
        ]
    )

    # Train model
    X_processed = preprocessor.fit_transform(X)

    base_estimators = [
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
        ('et', ExtraTreesClassifier(n_estimators=100, random_state=42)),
        ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42)),
        ('knn', KNeighborsClassifier(n_neighbors=3))
    ]

    stack_model = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(max_iter=1000),
        cv=3
    )

    stack_model.fit(X_processed, y)

    # Save model and preprocessor
    joblib.dump(preprocessor, 'preprocessor.joblib')
    joblib.dump(stack_model, 'model.joblib')

    print("Model saved successfully!")

    # Define categories for frontend
    categories = {
        'continent': ['Asia', 'Europe', 'North America', 'South America', 'Africa', 'Oceania'],
        'education_of_employee': ["Bachelor's", "Master's", "High School", "Doctorate"],
        'has_job_experience': ['Y', 'N'],
        'requires_job_training': ['Y', 'N'],
        'region_of_employment': ['Northeast', 'Midwest', 'South', 'West'],
        'unit_of_wage': ['Year', 'Month', 'Week', 'Hour'],
        'full_time_position': ['Y', 'N']
    }

    return categories


# If running directly, train the model
if __name__ == "__main__":
    categories = train_and_save_model()
    print("Training complete!")