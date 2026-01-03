# libraries
from data_preprocessing import clean_data
from model_training import train
import matplotlib.pyplot as plt
import pandas as pd
import os

# Make path for saving graphs
path=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder_path=os.path.join(path,"Visulization_Graphs")

# read data
data=clean_data()
salary=data["Salary"]
 
# ====== salary distribution ======
plt.figure(figsize=(10,5))
plt.hist(salary,bins=20,color="skyblue",edgecolor="black")
plt.xlabel("salary")
plt.ylabel("Frequency")
plt.grid(linewidth=0.4,color="gray")
plt.title("Salary Distribution")
plt.tight_layout()
file_path=os.path.join(folder_path,"Salary_Distribution.png")
plt.savefig(file_path)

# ====== experience vs salary ======
plt.figure(figsize=(10,5))
experience=data["Years of Experience"]
plt.scatter(experience,salary,color="green")
plt.grid(linewidth=0.4,color="gray")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Experience vs Salary")
plt.tight_layout()
file_path=os.path.join(folder_path,"Experience_vs_Salary.png")
plt.savefig(file_path)

# ====== Actual vs predicted graph ======
plt.figure(figsize=(10,5))
y_test,predict_model_value=train()
plt.scatter(y_test,predict_model_value,color="red",alpha=0.5)
plt.plot([min(y_test),max(y_test)],[min(y_test),max(y_test)],"b--")
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Actual Salary vs Predicted Salary")
plt.tight_layout()
file_path=os.path.join(folder_path,"Actual_Salary_vs_Predicted_Salary.png")
plt.savefig(file_path)
