import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
from sklearn.preprocessing import StandardScaler
from  sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score,recall_score,f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

df=pd.read_csv("loan_approval_data.csv")


#_____________________________HAndle missing values_____________________________________

categorical_cols=df.select_dtypes(include=["object"]).columns
numerical_cols=df.select_dtypes(include=["number"]).columns

num_imp=SimpleImputer(strategy="mean")
df[numerical_cols]=num_imp.fit_transform(df[numerical_cols])

cat_imp=SimpleImputer(strategy="most_frequent")
df[categorical_cols]=cat_imp.fit_transform(df[categorical_cols])

#print(df.head())

#print(df.isnull().sum())


#__________________________EDA___________________________________________

#how balanced our claessare

classes_count=df['Loan_Approved'].value_counts()
plt.pie(classes_count,labels=["no","yes"],autopct="%1.1f%%")
plt.title("is loan approves or not")
#plt.show()


# analyze category
gender_cnt=df["Gender"].value_counts()
sns.barplot(gender_cnt)
#plt.show()

    #outlier =-- box plots
fig, axes = plt.subplots(2,2)

sns.boxplot(ax=axes[0,0],data=df,x="Loan_Approved",y="Applicant_Income")
sns.boxplot(ax=axes[0,1],data=df,x="Loan_Approved",y="Credit_Score")
sns.boxplot(ax=axes[1,0],data=df,x="Loan_Approved",y="DTI_Ratio")
sns.boxplot(ax=axes[1,1],data=df,x="Loan_Approved",y="Savings")

#plt.show()

#Credit score with loan approved

sns.histplot(

    data=df,
    x="Credit_Score",
    hue="Loan_Approved",
    bins=20,
    multiple="dodge"

)
# plt.show()


#--------------------------------Encoding------------------

#label and one hot

le=LabelEncoder()

df["Education_Level"]=le.fit_transform(df["Education_Level"])
df["Loan_Approved"]=le.fit_transform(df["Loan_Approved"])

cols=["Employment_Status","Marital_Status","Loan_Purpose","Property_Area","Gender","Employer_Category"]
ohe=OneHotEncoder(drop="first",sparse_output=False,handle_unknown="ignore")
encoded=ohe.fit_transform(df[cols])

encoded_df=pd.DataFrame(encoded,columns=ohe.get_feature_names_out(cols),index=df.index)
df=pd.concat([df.drop(columns=cols),encoded_df],axis=1)

#print(encoded_df.head())

#----------------------------------HEATMAP-------------------------------------------
num_cols=df.select_dtypes(include="number")
corr_matrix=num_cols.corr()
plt.figure(figsize=(15,8))
sns.heatmap(

    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"

)

#----------------------------------Feature scaling----------------------------------------

X=df.drop("Loan_Approved",axis=1)
y=df["Loan_Approved"]

X_train,X_test,y_train,y_test =train_test_split(
 X,y,test_size=0.2,random_state=42
)

scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.fit_transform(X_test)


#----------------------LOGISTIC REGRESSIOJN MODEL-------------------------------

Log_model=LogisticRegression()
print(Log_model.fit(X_train_scaled,y_train))
y_pred=Log_model.predict(X_test_scaled)
#print(y_pred)

print("Precision score: ", precision_score(y_test,y_pred))
print("Recall score: ",recall_score(y_test,y_pred))
print("Accuracy score: ",accuracy_score(y_test,y_pred))
print("F1 score: ",f1_score(y_test,y_pred))
print("confusion matrix:",confusion_matrix(y_test,y_pred))

#------------------------KNN  CLASSIFIER-------------------------------------

knn_model=KNeighborsClassifier(n_neighbors=5)
print(knn_model.fit(X_train_scaled,y_train))
y_pred=knn_model.predict(X_test_scaled)
print("KNN MODEL")
print("Precision score: ", precision_score(y_test,y_pred))
print("Recall score: ",recall_score(y_test,y_pred))
print("Accuracy score: ",accuracy_score(y_test,y_pred))
print("F1 score: ",f1_score(y_test,y_pred))
print("confusion matrix:",confusion_matrix(y_test,y_pred))


#---------------------------NAIYE  BAYE"S  CLASSIFIER--------------------------------

naive_model=GaussianNB()
print(naive_model.fit(X_train_scaled,y_train))
y_pred=naive_model.predict(X_test_scaled)
print("NAIVE BAYE's MODEL")
print("Precision score: ", precision_score(y_test,y_pred))
print("Recall score: ",recall_score(y_test,y_pred))
print("Accuracy score: ",accuracy_score(y_test,y_pred))
print("F1 score: ",f1_score(y_test,y_pred))
print("confusion matrix:",confusion_matrix(y_test,y_pred))