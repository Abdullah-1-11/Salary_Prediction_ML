# Libraries
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
import joblib


def clean_data():
    # read dataset through os
    path=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path=os.path.join(path,"Data","Salary_Dataset.csv") 
    data=pd.read_csv(file_path)
    
    # drop irrelevant column
    data=data.drop(columns=["Unnamed: 0","Country","Race"],axis=1)
    # clean age column
    data["Age"]=data["Age"].fillna(data["Age"].mean())
    # clean gender column
    data["Gender"]=data["Gender"].fillna(data["Gender"].mode()[0])
    # clean educaton level column
    data["Education Level"]=data["Education Level"].map({"Bachelor's":"Bachelor",
                                                         "Master's":"Master",
                                                         "PhD":"Phd",
                                                         "Master's Degree":"Master",
                                                         "phD":"Phd",
                                                         "High School":"High School"})
    data["Education Level"]=data["Education Level"].fillna(data["Education Level"].mode()[0])
    # clean job title
    data["Job Title"]=data["Job Title"].str.title()
    data["Job Title"]=data["Job Title"].fillna(data["Job Title"].mode()[0])
    # clean experience column
    data["Years of Experience"]=data["Years of Experience"].fillna(data["Years of Experience"].mean())
    # clean salary column
    data["Salary"]=data["Salary"].fillna(data["Salary"].mean())

    # label encoding for education column
    label=LabelEncoder()
    data["Education Level"]=label.fit_transform(data["Education Level"])
    
    # OneHotEncoder for Gender, Job Title columns
    target_columns=["Gender","Job Title"]
    ohe=OneHotEncoder(drop="first",dtype=int,sparse_output=False)
    transformed_data=ohe.fit_transform(data[target_columns])
    col=ohe.get_feature_names_out(target_columns)
    data.drop(target_columns,inplace=True,axis=1)
    final_data=pd.DataFrame(data=transformed_data,columns=col)
    data=pd.concat([data,final_data],axis=1)
    
    # target column (Salary) goes at end
    target_column_salary=data["Salary"]
    data=data.drop("Salary",axis=1)
    data["Salary"]=target_column_salary
    
    # Save Onehotencoder & Labelencoder
    folder_path=os.path.join(path,"Models")
    file_path_onehotencoder=os.path.join(folder_path,"Onehotencoder.pkl")
    file_path_labelencoder=os.path.join(folder_path,"Labelencoder.pkl")
    joblib.dump(ohe,file_path_onehotencoder)
    joblib.dump(label,file_path_labelencoder)

    # return data for use in model training file
    return data

if __name__==("__main__"):
    clean_data()
