import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def predict_message(pred_text):
    
    df = pd.read_csv('spam.csv', encoding='latin-1')
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    tokenizer = Tokenizer(num_words=10000)
    tokenizer.fit_on_texts(df['message'])
    
    X = pad_sequences(tokenizer.texts_to_sequences(df['message']), maxlen=100)
    y = df['label'].values
    
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(10000, 16, input_length=100),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    model.fit(X, y, epochs=10, validation_split=0.2)
    
    seq = pad_sequences(tokenizer.texts_to_sequences([pred_text]), maxlen=100)
    pred = model.predict(seq)[0][0]
    
    label = 'spam' if pred > 0.5 else 'ham'
    return [pred, label]

if __name__ == '__main__':
    print(predict_message("Free money!!!"))