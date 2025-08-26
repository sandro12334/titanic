# import torch
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# import useful modules
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split


# get & clean data
df = pd.read_csv('data/train.csv')

df['Age'] = df['Age'].fillna(df['Age'].mean())
df =  pd.get_dummies(df, columns=['Sex', 'Embarked'])
df['Sex_male'], df['Sex_female'] = df['Sex_male'].astype(int), df['Sex_female'].astype(int)
df['Embarked_C'], df['Embarked_S'], df['Embarked_Q'] = df['Embarked_C'].astype(int), df['Embarked_S'].astype(int), df['Embarked_Q'].astype(int)

X = df[['Pclass', 'Age', 'SibSp', 'Parch', 'Sex_female', 'Sex_male', 'Embarked_C', 'Embarked_Q', 'Embarked_S']]
y = df['Survived']

# split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# turn into tensors
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32)

# data to TensorDataset
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

# TensorData to Dataloader
BATCH_SIZE = 32

train_dataloader = DataLoader(train_dataset,
                              batch_size=BATCH_SIZE,
                              shuffle=True)
test_dataloader = DataLoader(test_dataset,
                             batch_size=BATCH_SIZE,
                             shuffle=False)