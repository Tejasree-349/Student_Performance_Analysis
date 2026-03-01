STUDENT PERFORMANCE ANALYSIS:

DESCRIPTION:
This project analyzes and visualizes student performance data to identify key trends and insights.  
It includes an end-to-end workflow: data cleaning, exploratory data analysis (EDA), feature engineering, visualization, and a Linear Regression model to predict average student scores.
The goal is to showcase practical Python, Pandas, NumPy, Matplotlib, and scikit-learn skills.

DATASET:
Source: [Kaggle - Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)  
- 1000 student records  
- 8 features: `gender`, `race/ethnicity`, `parental level of education`, `lunch`, `test preparation course`, `math score`, `reading score`, `writing score`  

TECHNOLOGY STACK:
- Python  
- Pandas  
- NumPy  
- Matplotlib  
- scikit-learn  

STEPS TAKEN:

1. Load Dataset: 
   - Imported CSV using Pandas and explored basic statistics.  

2. Exploratory Data Analysis (EDA):
   - Checked dataset info, missing values, and statistical summary.  
   - Analyzed average scores by `gender` and `test preparation course`.  

3. Visualization:
   - Bar charts to compare scores by gender and test preparation course.  

4. Feature Engineering: 
   - Created `average_score` as the target variable.  
   - Encoded categorical variables using one-hot encoding.  

5. Machine Learning Model:
   - Split data into train/test sets (80/20).  
   - Trained Linear Regression model to predict `average_score`.  
   - Evaluated model using MAE and R² score.  

6. Insights & Feature Importance: 
   - Males perform better in Math, females perform better in Reading & Writing.  
   - Test preparation significantly improves scores.  
   - `math`, `reading`, and `writing` scores contribute equally to `average_score`.  
