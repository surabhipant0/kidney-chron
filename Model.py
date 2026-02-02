import numpy as np
import pandas as pd
from flask import Flask, render_template
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
# Load dataset using pandas and importing csv file
data_file = pd.read_csv(r"C:\Project\CKD\new_model.csv")
x = data_file.drop(columns='Class', axis=1)
y = data_file['Class']
# Splitting the data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=2)
# Training the model
model = LogisticRegression()
model.fit(x_train, y_train)
# Evaluate model and its accuracy score
x_train_prediction = model.predict(x_train)
training_data_accuracy = accuracy_score(x_train_prediction, y_train)
print('Accuracy on training data: ', training_data_accuracy)
x_test_prediction = model.predict(x_test)
testing_data_accuracy = accuracy_score(x_test_prediction, y_test)
print('Accuracy on testing data: ', testing_data_accuracy)
# Sample input data for prediction
input_data = (80, 1.02, 0, 0, 1, 23, 0.7, 141, 4.2, 14.4, 8406, 4.71, 0)
input_data_as_nparray = np.asarray(input_data)
input_data_reshaped = input_data_as_nparray.reshape(1, -1)
prediction = model.predict(input_data_reshaped)
print(prediction)
if prediction[0] == 1:
    print("Person has Kidney Chronic Disease")
else:
    print("Person does not have Kidney Chronic Disease")
# flask to connect html page with this
app = Flask(__name__)
@app.route('/')
def home():
    has_ckd = prediction[0] == 1
    recommended_groceries = []
    if has_ckd:
        recommended_groceries = [
            {"name": "Fish", "price": 5.0, "image": "https://ichef.bbci.co.uk/images/ic/480xn/p091595d.jpg.webp"},
            {"name": "Egg", "price": 0.2, "image": "https://media.istockphoto.com/id/152023785/photo/eggs-backgroung.jpg?s=612x612&w=0&k=20&c=dm1JsfZUTjcqEn7SKcayI0MNhrXk6lbDMQ0AIuHvK84="},
            {"name": "Apple", "price": 1.5, "image": "https://media.istockphoto.com/id/183422512/photo/fresh-red-apples-on-white-background.jpg?s=612x612&w=0&k=20&c=OmfmcQLh3mwp4pFVQn9Sr2U8VCyIgGtV6fuaDmd3Yrk="},
            {"name": "Orange", "price": 1.2, "image": "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c4/Orange-Fruit-Pieces.jpg"},
            {"name": "Olive Oil", "price": 7.0, "image": "https://cdn.britannica.com/55/157155-050-D07F5610/Containers-olive-oil.jpg"},
            {"name": "Cauliflower", "price": 2.5, "image": "https://encrypted-tbn3.gstatic.com/images?q=tbn:ANd9GcSjnvP7CrTzBsIfj-3KfMTLGjcJUfyqxV3LTZ6FRstkY0CBqwSN1"}
        ]
        return render_template('index.html', recommended_groceries=recommended_groceries)
    else:
        return render_template('about.html')
if __name__ == "__main__":
    app.run(debug=True)
