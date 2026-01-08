from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle

# 1. Inisialisasi aplikasi Flask
app = Flask(__name__)

# 2. Muat model dan tokenizer yang sudah disimpan
model = tf.keras.models.load_model('model.h5')
with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

# Fungsi untuk memproses teks input
def preprocess_text(text):
    # Mengubah teks menjadi sequence
    sequence = tokenizer.texts_to_sequences([text])
    # Melakukan padding
    padded_sequence = pad_sequences(sequence, maxlen=256, padding='post', truncating='post')
    return padded_sequence

# 3. Definisikan route untuk halaman utama
@app.route('/')
def home():
    # Menampilkan file index.html dari folder templates
    return render_template('index.html')

# 4. Definisikan route untuk prediksi (API endpoint)
@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Ambil teks dari form input
        email_text = request.json['email_text']

        # Lakukan pra-pemrosesan pada teks
        processed_text = preprocess_text(email_text)

        # Lakukan prediksi
        prediction = model.predict(processed_text)
        probability = prediction[0][0]

        # Tentukan label berdasarkan probabilitas (threshold 0.5)
        if probability > 0.5:
            result = "Spam"
        else:
            result = "Bukan Spam (Ham)"

        # Kembalikan hasil dalam format JSON
        return jsonify({'prediction': result, 'probability': float(probability)})

# 5. Jalankan aplikasi
if __name__ == '__main__':
    app.run(debug=True)