# 💼 Salary Prediction using Machine Learning

## 📌 Project Overview
This project is an **end-to-end machine learning solution** that predicts an employee's salary based on personal and professional features.  
It demonstrates a complete workflow including **data preprocessing, feature encoding, model training, evaluation, prediction, and visualization**.

The dataset contains **6,703 records**, and multiple machine learning models were trained to select the **best-performing model** for predictions.

This project is suitable for a **professional portfolio**, showcasing Python programming, machine learning, feature engineering, model evaluation, and data visualization skills.

---

## 📊 Dataset Details

The dataset **`Salary_Dataset.csv`** contains the following columns:

| Column | Description |
|------|------------|
| **Age** | Age of the employee (numeric) |
| **Gender** | Gender of the employee (`Male`, `Female`) |
| **Education Level** | Highest education achieved (`Bachelor`, `Master`, `PhD`, `High School`) |
| **Job Title** | Professional role of the employee (e.g., Software Engineer, Data Analyst) |
| **Years of Experience** | Total work experience in years (numeric) |
| **Salary** | Target variable – salary in USD (numeric) |
| **Country** | Country of the employee (**dropped**) |
| **Race** | Race of the employee (**dropped**) |

> **Note:** `Country` and `Race` columns were intentionally dropped to avoid bias and keep the model generalizable.

---

## 🛠️ Folder Structure

```text
salary_prediction/
│
├── Code/
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_prediction.py
│   └── visualization.py
│
├── Data/
│   └── Salary_Dataset.csv
│
├── Models/
│   ├── Model.pkl
│   ├── Labelencoder.pkl
│   └── Onehotencoder.pkl
│
└── Visualization_Graphs/
    ├── Salary_Distribution.png
    ├── Experience_vs_Salary.png
    └── Actual_Salary_vs_Predicted_Salary.png
   ```
---

## 🧹 Data Preprocessing

1. Dropped irrelevant columns: `Country` and `Race`
2. Handled missing values:
   - **Age** → Mean
   - **Gender** → Mode
   - **Education Level** → Standardized and filled with mode
   - **Job Title** → Title case and mode
   - **Years of Experience** → Mean
   - **Salary** → Mean
3. Feature encoding:
   - **Education Level** → Label Encoding
   - **Gender** and **Job Title** → One-Hot Encoding

> Processed data is cleaned and ready for model training.

---

## 🤖 Models Tried and Results

| Model | R² Score | MAE | RMSE |
|-----|---------|-----|------|
| Linear Regression | 84.37% | 14,949 | 20,430 |
| Decision Tree Regressor | 95.17% | 6,741 | 11,363 |
| Random Forest Regressor | 97.91% | 2,930 | 7,467 |
| XGBoost | 97.42% | 4,866 | 8,306 |
| LightGBM | 96.78% | 5,714 | 9,276 |
| Support Vector Machine | 94.27% | 44,526 | 51,435 |
| K-Nearest Neighbors | 95.97% | 4,480 | 10,369 |

### 📌 Model Selection
- **RandomForestRegressor** achieved the **highest R² score** and **lowest error values**
- Ensemble models performed better than linear and distance-based models
- SVM showed high error despite good accuracy

> ✅ **Final Model Selected:** **RandomForestRegressor**

---

## 📈 Visualizations

Visualizations generated using **Matplotlib**:

1. **Salary Distribution** – Frequency of salaries  
2. **Experience vs Salary** – Relationship between experience and salary  
3. **Actual vs Predicted Salary** – Prediction accuracy of the final model  

> All graphs are saved in the `Visualization_Graphs/` folder.

---

## 💻 Model Prediction

- User inputs:
  - Age
  - Gender
  - Education Level
  - Job Title
  - Years of Experience
- Inputs are transformed using saved **LabelEncoder** and **OneHotEncoder**
- Salary is predicted using **RandomForestRegressor**
- Prediction script: `model_prediction.py`

---

## 🔧 How to Run the Project


### 1️⃣ Install required libraries
pip install -r requirements.txt


### 2️⃣ Run scripts in order

```bash
python Code/data_preprocessing.py
python Code/model_training.py
python Code/model_prediction.py
python Code/visualization.py

```

---

## 🏆 Key Highlights

- Complete end-to-end machine learning workflow
- Multiple models tested and compared
- Final model selection based on performance metrics
- Strong R² score (**~98%**) with low MAE and RMSE
- Clean preprocessing and professional feature engineering
- Portfolio-ready and recruiter-friendly project

---

## 📌 Notes

- `Country` and `Race` columns were dropped to reduce bias
- Focused on features that generalize well
- Project can be extended into a **Flask or Streamlit web app**

---

## 🔗 Author

**Abdullah**

📧 Email: 00111abdullah00111@gmail.com