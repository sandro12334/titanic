# import torch
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# import useful modules
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

device = 'cuda' if torch.cuda.is_available() else 'cpu'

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

# create model
class survived_titanic(nn.Module):
  def __init__(self, input_shape, hidden_unit, output_shape):
    super().__init__()
    self.block1 = nn.Sequential(
      nn.Linear(in_features=input_shape,
                out_features=hidden_unit),
      nn.ReLU(),
      nn.Linear(in_features=hidden_unit,
                out_features=hidden_unit),
      nn.ReLU(),
      nn.Linear(in_features=hidden_unit,
                out_features=output_shape)
    )

  def forward(self, x):
    return self.block1(x)
  
model = survived_titanic(
  input_shape=9,
  hidden_unit=16,
  output_shape=1
).to(device)

class_names = ['Died', 'Survived']


# define optimizer and loss function
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn = nn.BCEWithLogitsLoss()

# train function
def train(model, dataloader, loss_func, optimizer, acc_func=accuracy_score, device=device):
  """ trains given model on given dataloader """
  model.train()
  loss, acc = 0, 0

  for X, y in iter(dataloader):
    X, y = X.to(device), y.to(device)

    # forward pass
    y_logits = model(X)
    y_pred = (torch.sigmoid(y_logits) > 0.5).int()

    # get accuracy
    acc += acc_func(y_pred.numpy(), y.numpy()) # accuracy_score expects numpy so convert torch.tensors to numpy

    # get loss
    train_loss = loss_func(y_logits, y.unsqueeze(1).float())
    loss += train_loss.item()

    # set optimizers to zero gradient
    optimizer.zero_grad()

    # backpropagation get right gradients to optimizer with them
    train_loss.backward()

    # optimizer with new gradients
    optimizer.step()
  
  # get avg loss & acc
  acc /= len(dataloader)
  loss/= len(dataloader)

  return loss, acc

# test fuction
def test(model, dataloader, loss_func, acc_func=accuracy_score, device=device):
  """ test given model on given dataloader """
  model.eval()
  loss, acc = 0, 0

  for X, y in dataloader:
    X, y = X.to(device), y.to(device)

    # forward pass
    y_logits = model(X)
    y_pred = (torch.sigmoid(y_logits) > 0.5).int()

    # get acc
    acc += acc_func(y_pred.numpy(), y.numpy())

    # get loss
    test_loss = loss_func(y_logits, y.unsqueeze(1).float())
    loss += test_loss.item()
  
  # get avg loss & acc
  loss /= len(dataloader)
  acc /= len(dataloader)

  return loss, acc


## Save & Load Model
model_path = 'titanic_model.pth'

if os.path.exists(model_path):
  # load model
  print(f"Model exists. Loading...")
  model.load_state_dict(torch.load(model_path, weights_only=True))
else:
  # train loop
  epochs = 500
  results = {
    "train_loss": [],
    "train_acc": [],
    "test_loss": [],
    "test_acc": []
  }

  for epoch in range(epochs):
    print(f"Epoch: {epoch+1}")

    train_loss, train_acc = train(model, train_dataloader, loss_fn, optimizer, accuracy_score)

    test_loss, test_acc = test(model, test_dataloader, loss_fn, accuracy_score)


    results['train_loss'].append(train_loss)
    results['train_acc'].append(train_acc)
    results['test_loss'].append(test_loss)
    results['test_acc'].append(test_acc)

    print(f"Train Loss: {train_loss:.2f} | Train Accuracy: {train_acc*100:.2f}\nTest Loss: {test_loss:.2f} | Test Accuracy: {test_acc*100:.2f}")

  # save model
  torch.save(model.state_dict(), model_path)
  print(f"Model has been saved!")