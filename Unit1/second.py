import pandas as pd 
import numpy as np
import seaborn as sns
from sklearn.datasets import fetch_openml


df = fetch_openml('titanic',version = 1, as_frame= True)['data']

# df.to_csv('titanic.csv', index=False)
df = pd.read_csv('titanic.csv')
df.info()

print(df.isnull())

print(df.isnull().sum())

sns.set()

miss_val_per = pd.DataFrame((df.isnull().sum()/len(df))*100)

miss_val_per.plot(kind='bar', title='Missing Value Percentage', ylabel='Percentage')

print(f'Values before droping any feature : {df.shape}')

df.drop(['body'],axis=1, inplace = True)
print(f'Values After droping any feature : {df.shape}')


#2 Imputation (generate value against missing value) 

from sklearn.impute import SimpleImputer

print(f'Number of null values before imputation:{df.age.isnull().sum()}')
impu = SimpleImputer(strategy='mean')
df['age'] = impu.fit_transform(df[['age']])

print(f'Number of null values after imputation:{df.age.isnull().sum()}')

def get_parameters(df): 
    parameters = {}
    for col in df.columns[df.isnull().any()]:
        if df[col].dtype=='float64' or df[col].dtype=='int64' or df[col].dtype== 'int32':
            strategy = 'mean'
        else:
            strategy ='most_frequent'
        missing_val = df[col][df[col].isnull()].values[0]
        parameters[col] = {'missing_val': missing_val, 'strategy': strategy}
    return parameters 
get_parameters(df)

parameters = get_parameters(df)

for col, param in parameters.items():
    missing_val= param['missing_val']
    strategy = param['strategy']
    impu = SimpleImputer(missing_values= missing_val, strategy= strategy)
    df[col] = impu.fit_transform(df[[col]])
    

# Feature Engineering
print(df.head())

df['family']= df['sibsp'] + df['parch']
print(df.head())

df.loc[df['family']>0, 'travelled_alone'] = 0 

df.loc[df['family']==0, 'travelled_alone'] = 1


df['travelled_alone'].value_counts().plot(title='Passenger Travelled Alone', kind='bar', ylabel='Count')



# Data Encoding 
# One Hot Encoder



from sklearn.preprocessing import OneHotEncoder
df[['female','male']] = OneHotEncoder().fit_transform(df[['sex']]).toarray()
print(df[['Sex','female','male']])

df['sex']=OneHotEncoder().fit_transform(df[['sex']]).toarray()[:,1]

df.describe()




from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

num_cols = df.select_dtypes(include=['int64','int32','float64']).columns
print(num_cols) 
# df[num_cols]

df[num_cols].describe()

