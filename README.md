# In this prgect we are going to identify fruits in several machine learing methods
# For running the code we need to python 3.10.11
# !/usr/bin/env python3
# we need these libraries
# we to dataset (fruit.txt)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


data = pd.read_table('fruit.txt')
data.head(25)

# Display the first 25 rows of the dataset
data.groupby('fruit_name').size()

# scatter matrix
from pandas.plotting import scatter_matrix
from matplotlib import cm
# feature names
feature_name = ['mass','width','height','color_score']
x = data[feature_name]
y = data['fruit_label']
cmap = cm.get_cmap('gist_ncar')
scatter = scatter_matrix(x,c = y,marker= 'o',s=40,hist_kwds={'bins':15},figsize=(9,9),cmap = cmap)
plt.suptitle('scatter-matrix for each input variable')
plt.savefig('fruits_scatter_matrix')

# selecting features and labels
x = data[['mass','width','height','color_score']]
y = data.fruit_label

# For splite x and y as train becuase we should trained some of (x) not all
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=0)

# for normalization
# x = (x0 - np.min(x0)) / (np.max(x0) - np.min(x0))
# print(x)
# Another way for normalization which is eazy by use of a library from sklearn
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.fit_transform(x_test)

# LogisticRegression()
from sklearn import linear_model
model = linear_model.LogisticRegression()
model.fit(x_train,y_train)

model.predict(x_train)

# A perfect way for identify the model
model.score(x_train,y_train)
model.predict(x_test)

model.score(x_test,y_test)

# Model of decisionTreeClassifier
from sklearn.tree import DecisionTreeClassifier
md= DecisionTreeClassifier()
md.fit(x_train,y_train)

md.predict(x_train)
# for identify the model
md.score(x_train,y_train)

md.predict(x_test)

md.score(x_test,y_test)

# KNeighborsClassifier
from sklearn.neighbors import KNeighborsClassifier
mn = KNeighborsClassifier()
mn.fit(x_train,y_train)

mn.score(x_train,y_train)

mn.predict(x_test)

mn.score(x_test,y_test)

