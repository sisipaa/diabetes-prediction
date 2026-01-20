from flask import Flask, request, render_template, redirect, url_for
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# =====================
# LOAD MODEL
# =====================
model = joblib.load('model_lgbm.pkl')
scaler = joblib.load('scaler.pkl')

# =====================
# DATA FILE
# =====================
DATA_FILE = 'data_input.csv'

COLUMNS = [
    'Glucose',
    'BMI',
    'Age',
    'Hasil',
    'Emoji',
    'Probability'
]

# BUAT FILE BARU JIKA BELUM ADA
if not os.path.exists(DATA_FILE):
    pd.DataFrame(columns=COLUMNS).to_csv(DATA_FILE, index=False)

# =====================
# HOME
# =====================
@app.route('/')
def home():
    df = pd.read_csv(DATA_FILE)
    return render_template('index.html', tables=df.to_dict(orient='records'))

# =====================
# PREDICT
# =====================
@app.route('/predict', methods=['POST'])
def predict():
    f = request.form

    X = np.array([[
        float(f['Pregnancies']),
        float(f['Glucose']),
        float(f['BloodPressure']),
        float(f['SkinThickness']),
        float(f['Insulin']),
        float(f['BMI']),
        float(f['DiabetesPedigreeFunction']),
        float(f['Age'])
    ]])

    X_scaled = scaler.transform(X)
    pred = model.predict(X_scaled)[0]
    prob = round(float(model.predict_proba(X_scaled).max()), 3)

    if pred == 1:
        hasil = "Diabetes"
        emoji = "💔🍬"
        pesan = "⚠️ Kamu TERINDIKASI diabetes"
        warna = "#ffccd5"
    else:
        hasil = "Tidak Diabetes"
        emoji = "💖🍓"
        pesan = "✅ Kamu TIDAK terindikasi diabetes"
        warna = "#d8f5e8"

    # =====================
    # SIMPAN DATA (JUMLAH PAS)
    # =====================
    df = pd.read_csv(DATA_FILE)

    new_row = {
        'Glucose': float(f['Glucose']),
        'BMI': float(f['BMI']),
        'Age': float(f['Age']),
        'Hasil': hasil,
        'Emoji': emoji,
        'Probability': prob
    }

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(DATA_FILE, index=False)

    return render_template(
        'index.html',
        pesan=pesan,
        warna=warna,
        hasil=hasil,
        emoji=emoji,
        prob=prob,
        tables=df.to_dict(orient='records')
    )

# =====================
# DELETE
# =====================
@app.route('/delete/<int:index>')
def delete(index):
    df = pd.read_csv(DATA_FILE)
    df = df.drop(index)
    df.reset_index(drop=True, inplace=True)
    df.to_csv(DATA_FILE, index=False)
    return redirect(url_for('home'))

# =====================
# RUN
# =====================
if __name__ == "__main__":
    app.run(debug=True)
