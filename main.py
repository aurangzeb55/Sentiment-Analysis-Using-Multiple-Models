# -----------------------------------------
# Sentiment Analysis using Multiple Models
# -----------------------------------------

# 1. Logistic Regression in PySpark
# -----------------------------------------
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.pipeline import Pipeline

# Initialize Spark session
spark = SparkSession.builder.appName("SentimentAnalysis").getOrCreate()

# Load dataset
data = spark.read.csv("Musical_instruments_reviews.csv", header=True, inferSchema=True)

# Data preprocessing
data_filtered = data.filter(data['reviewText'].isNotNull())
data_filtered = data_filtered.withColumn('overall', col('overall').cast('float'))
data_filtered = data_filtered.withColumn(
    'sentiment', when(col('overall') >= 4.0, 1).otherwise(0)
)

# Feature extraction
tokenizer = Tokenizer(inputCol="reviewText", outputCol="words")
remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
hashingTF = HashingTF(inputCol="filtered_words", outputCol="rawFeatures", numFeatures=10000)
idf = IDF(inputCol="rawFeatures", outputCol="features")

# Logistic Regression
lr = LogisticRegression(labelCol="sentiment", featuresCol="features")

# Pipeline
pipeline = Pipeline(stages=[tokenizer, remover, hashingTF, idf, lr])

# Train-test split
train, test = data_filtered.randomSplit([0.8, 0.2])
model = pipeline.fit(train)
predictions = model.transform(test)

# Evaluate model
evaluator = BinaryClassificationEvaluator(labelCol="sentiment")
accuracy = evaluator.evaluate(predictions)
print(f"Logistic Regression Test Accuracy: {accuracy}")

# Confusion Matrix
conf_matrix = predictions.groupBy("sentiment", "prediction").count().orderBy("sentiment", "prediction")
conf_matrix.show()


# 2. Artificial Neural Network in TensorFlow
# -----------------------------------------
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Convert to Pandas for TensorFlow processing
data_pd = data_filtered.select("reviewText", "sentiment").toPandas()

# TF-IDF preprocessing
tfidf = TfidfVectorizer(max_features=10000)
X = tfidf.fit_transform(data_pd['reviewText']).toarray()
y = data_pd['sentiment'].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ANN Model
ann_model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# Compile model
ann_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train model
ann_model.fit(X_train, y_train, epochs=5, batch_size=64, validation_data=(X_test, y_test))

# Evaluate model
loss, accuracy = ann_model.evaluate(X_test, y_test)
print(f"Artificial Neural Network Test Accuracy: {accuracy}")

# Confusion Matrix & Classification Report
from sklearn.metrics import confusion_matrix, classification_report
y_pred = (ann_model.predict(X_test) > 0.5).astype("int32")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))


# 3. Quadratic Discriminant Analysis (QDA) in sklearn
# ---------------------------------------------------
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

# Train-test split (reuse TF-IDF features)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# QDA model
qda = QuadraticDiscriminantAnalysis()
qda.fit(X_train, y_train)

# Predictions
y_pred = qda.predict(X_test)
accuracy = qda.score(X_test, y_test)
print(f"Quadratic Discriminant Analysis Test Accuracy: {accuracy}")

# Confusion Matrix & Report
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
