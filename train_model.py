# 1. IMPORT SEMUA LIBRARY YANG DIBUTUHKAN
import numpy as np
import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import pickle

print("Memulai proses training dengan model BiLSTM...")

# Download stopwords jika belum ada
nltk.download('stopwords')

# 2. MUAT DAN BERSIHKAN DATASET
# Pastikan nama file ini sesuai dengan file Anda (misal: 'emails.csv')
data = pd.read_csv('email.csv', encoding='latin1')

# Ganti 'label' dengan 'Category'
ham_msg = data[data['Category'] == 'ham']
spam_msg = data[data['Category'] == 'spam']
ham_msg_balanced = ham_msg.sample(n=len(spam_msg), random_state=42)
balanced_data = pd.concat([ham_msg_balanced, spam_msg]).reset_index(drop=True)

# Fungsi pembersihan teks
def clean_text(text):
    text = text.replace('Subject', '')
    punctuations_list = string.punctuation
    temp = str.maketrans('', '', punctuations_list)
    text = text.translate(temp)
    stop_words = stopwords.words('english')
    imp_words = []
    for word in str(text).split():
        word = word.lower()
        if word not in stop_words:
            imp_words.append(word)
    output = " ".join(imp_words)
    return output

# Ganti 'text' dengan 'Message'
balanced_data['Message'] = balanced_data['Message'].apply(lambda x: clean_text(x))

# 3. UBAH TEKS MENJADI ANGKA (TOKENISASI & PADDING)
X = balanced_data['Message']
y = balanced_data['Category'].map({'ham': 0, 'spam': 1})

tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(X)
sequences = tokenizer.texts_to_sequences(X)
padded_sequences = pad_sequences(sequences, maxlen=256, padding='post', truncating='post')

# 4. BAGI DATASET & BANGUN MODEL BiLSTM
X_train, X_test, y_train, y_test = train_test_split(padded_sequences, y, test_size=0.2, random_state=42)
vocab_size = len(tokenizer.word_index) + 1

model = tf.keras.models.Sequential([
    tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=128),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64)), # Menggunakan BiLSTM
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# 5. LATIH MODEL (COMPILE & FIT)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
print("Model BiLSTM siap, memulai training...")
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1)

print("Training selesai.")

# 6. SIMPAN MODEL DAN TOKENIZER
model.save('model.h5')
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

print("✅ Model BiLSTM dan Tokenizer berhasil disimpan sebagai 'model.h5' dan 'tokenizer.pickle'")