## 🚀 Models Implemented
1. **Logistic Regression (PySpark)** – Scalable model using Spark MLlib.  
2. **Artificial Neural Network (TensorFlow)** – Deep learning model for text sentiment.  
3. **Quadratic Discriminant Analysis (sklearn)** – Statistical approach for classification.  

---

## ⚙️ Requirements
- Python 3.8+
- PySpark
- TensorFlow
- scikit-learn
- Pandas
- NumPy

Install dependencies:
``` bash
    pip install pyspark tensorflow scikit-learn pandas numpy
```

## ▶️ How to Run
1. Place dataset file Musical_instruments_reviews.csv in project folder.
2. Run the Python script:
```
  python sentiment_analysis.py
```
3. The script will output accuracy, confusion matrix, and classification reports for each model.

## 📊 Workflow
flowchart TD
    A[Dataset: Musical_instruments_reviews.csv] --> B[Preprocessing]
    B --> C1[Logistic Regression (PySpark)]
    B --> C2[Artificial Neural Network (TensorFlow)]
    B --> C3[Quadratic Discriminant Analysis (sklearn)]
    
    C1 --> D[Predictions & Confusion Matrix]
    C2 --> D
    C3 --> D
    D --> E[Evaluation Metrics: Accuracy, Precision, Recall, F1]


## 📊 Sample Output
Logistic Regression Accuracy (PySpark) ✅
ANN Accuracy (TensorFlow) 🤖
QDA Accuracy (scikit-learn) 📈

## 🔗 Connect with Me
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/aurangzeb55)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/aurangzeb-sheikh-71ba6b2ba)
