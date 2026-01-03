# Libraries
from data_preprocessing import clean_data
from sklearn.metrics import r2_score,mean_absolute_error,root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

def train():
    data =clean_data()
    # input and target column
    x=data.drop("Salary",axis=1)
    y=data["Salary"]
    
    # Train test split
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
    
    # Use RandomForestRegressor
    model=RandomForestRegressor(n_estimators=100,random_state=42,max_depth=None)
    model.fit(x_train,y_train)
    predict_model_value=model.predict(x_test)
    accuracy=r2_score(y_test,predict_model_value)*100
    mae=mean_absolute_error(y_test,predict_model_value)
    mse=root_mean_squared_error(y_test,predict_model_value)
    print("Accuray Score: ",accuracy)
    print("mean_absolute_error: ",mae)
    print("root_mean_squared_error ",mse)

    
    # Save model through os
    base_dir=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    folder_path=os.path.join(base_dir,"Models")
    file_path=os.path.join(folder_path,"Model.pkl")
    joblib.dump(model,file_path)
    return y_test,predict_model_value

if __name__==("__main__"):
    train()