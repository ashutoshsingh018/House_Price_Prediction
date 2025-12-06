import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

data = joblib.load("houseprice.pkl")
lr_clf = data['model']
X_columns = data['columns']
locations=data['locations']

def predict_price(location, sqft, bath, bhk):
    try:
        loc_index = np.where(X_columns == location)[0][0]
    except IndexError:
        loc_index = -1

    x = np.zeros(len(X_columns))
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    if loc_index >= 0:
        x[loc_index] = 1

    return lr_clf.predict([x])[0]

@app.route('/')
def home():
    return render_template('home.html',locations=locations)

@app.route('/predict', methods=['POST'])
def predict():
    location = request.form['location']
    sqft = float(request.form['sqft'])
    bath = int(request.form['bath'])
    bhk = int(request.form['bhk'])

    price = predict_price(location, sqft, bath, bhk)
    return render_template('result.html', price=round(price, 2))

if __name__ == "__main__":
    app.run(debug=True)
