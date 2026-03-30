import pandas as pd

data = pd.read_csv('mail_data.csv')
print(data.head())

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# load dataset
raw_mail_data = pd.read_csv('mail_data.csv')

# replace null values
mail_data = raw_mail_data.where((pd.notnull(raw_mail_data)), '')

# label spam = 0, ham = 1
mail_data.loc[mail_data['Category'] == 'spam', 'Category'] = 0
mail_data.loc[mail_data['Category'] == 'ham', 'Category'] = 1

# separating data
X = mail_data['Message']
Y = mail_data['Category'].astype('int')

# split data
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=3)

# feature extraction
feature_extraction = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)

X_train_features = feature_extraction.fit_transform(X_train)
X_test_features = feature_extraction.transform(X_test)

# model training
model = LogisticRegression()
model.fit(X_train_features, Y_train)

# prediction
prediction_on_training_data = model.predict(X_train_features)
print("Training Accuracy:", accuracy_score(Y_train, prediction_on_training_data))

prediction_on_test_data = model.predict(X_test_features)
print("Test Accuracy:", accuracy_score(Y_test, prediction_on_test_data))

# custom prediction
input_mail = ["You won a free lottery prize!"]
input_data_features = feature_extraction.transform(input_mail)

prediction = model.predict(input_data_features)

if prediction[0] == 1:
    print("Ham Mail")
else:
    print("Spam Mail")