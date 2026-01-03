# Libraries
import joblib
import os
import pandas as pd

# Load Model through os
path_dir=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_file_path=os.path.join(path_dir,"Models","Model.pkl")
model=joblib.load(model_file_path)
# Load Labelencoder through os
Labelencoder_file_path=os.path.join(path_dir,"Models","Labelencoder.pkl")
label=joblib.load(Labelencoder_file_path)
# Load Onehotencoder through os
Onehotencoder_file_path=os.path.join(path_dir,"Models","Onehotencoder.pkl")
ohe=joblib.load(Onehotencoder_file_path)

# user input prediction code
age = int(input("Age: "))
gender = input("Gender: ").title()
education = input("Education Level: ").title()
job_title = input("Job Title: ").title()
experience = int(input("Years of Experience: "))

# Create temporary dictionary1
tem_dictionary={
    "Age":age,
    "Gender":gender,
    "Education Level":label.transform([education])[0],
    "Job Title":job_title,
    "Years of Experience":experience,
}
tem_dataframe1=pd.DataFrame([tem_dictionary])
target_columns=["Gender","Job Title"]

# transformed user input data by using OneHotEncoder
user_transformed_data=ohe.transform(tem_dataframe1[target_columns])
user_transformed_data_columns=ohe.get_feature_names_out(target_columns)

# Create temporary dictionary2
temp_dataframe2=pd.DataFrame(data=user_transformed_data,columns=user_transformed_data_columns)

# user input data into training dataset shape
tem_dataframe1=tem_dataframe1.drop(target_columns,axis=1)
final_user_data_for_prediction=pd.concat([tem_dataframe1,temp_dataframe2],axis=1)

# finally prediction
prediction=model.predict(final_user_data_for_prediction)
print("Predicted Salary: ",prediction[0])