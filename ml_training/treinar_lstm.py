import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime
# ML Framework
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, classification_report
# Exportação ONNX
import tf2onnx


def get_latest_dataset(data_dir):
    files = glob.glob(os.path.join(data_dir, "*.parquet"))
    if not files: return None
    return max(files, key=os.path.getctime)

def create_sequences(X, y, time_steps=10):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
        ys.append(y[i + time_steps])
    return np.array(Xs), np.array(ys)

def run_training():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "output")
    
    dataset_path = get_latest_dataset(output_dir)
    if not dataset_path:
        print(f"[TRAINER] Erro: Dataset não encontrado.")
        return

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    onnx_output_path = os.path.join(output_dir, f"model_proximus_lstm_{timestamp}.onnx")

    print(f"[TRAINER] Lendo dataset: {dataset_path}")
    df = pd.read_parquet(dataset_path)
    
    # 1. Preparar Features
    df['Hora_Segundos'] = pd.to_timedelta(df['Hora']).dt.total_seconds()

    scaler_x = StandardScaler()
    # Usando RSSI_Suavizado para ajudar a rede a convergir
    X_raw = df[['Hora_Segundos', 'RSSI_Suavizado']].values.astype(np.float32)
    X_scaled = scaler_x.fit_transform(X_raw)
    y_raw = df['Distancia'].values.astype(np.float32)

    # 2. Criar Janelas Temporais
    TIME_STEPS = 10
    X_seq, y_seq = create_sequences(X_scaled, y_raw, time_steps=TIME_STEPS)

    # 3. Split Treino/Teste (Shuffle=True agora é seguro pois as janelas já estão criadas)
    X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, shuffle=True, random_state=42)

    # 4. Construir Modelo LSTM
    model = Sequential([
        Input(shape=(TIME_STEPS, 2)),
        LSTM(64, return_sequences=True),
        Dropout(0.1),
        LSTM(32),
        Dense(16, activation='relu'),
        Dense(1)
    ])

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), loss='mse')

    print(f"[TRAINER] Iniciando treinamento LSTM...")
    # Aumentando para 50 epochs com early stopping para não viciar
    callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    model.fit(X_train, y_train, epochs=50, batch_size=16, validation_split=0.2, callbacks=[callback], verbose=1)

    # 5. Avaliação
    y_pred = model.predict(X_test).flatten()
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n[TRAINER] LSTM concluído. R² Score: {r2:.4f} | MSE: {mse:.4f}")

    # Relatório de Classificação
    y_test_bins = np.round(y_test).astype(int)
    y_pred_bins = np.round(y_pred).astype(int)
    print("\n[EVAL] Relatório de Classificação:")
    print(classification_report(y_test_bins, y_pred_bins, zero_division=0))

    # 6. Salvar ONNX (Método Robusto)
    print("[TRAINER] Exportando para ONNX...")
    @tf.function
    def predict_fn(input_tensor):
        return model(input_tensor)

    input_signature = [tf.TensorSpec([None, TIME_STEPS, 2], tf.float32, name="float_input")]
    
    model_proto, _ = tf2onnx.convert.from_function(
        predict_fn, 
        input_signature, 
        opset=13, 
        output_path=onnx_output_path
    )
    
    print(f"[TRAINER] Sucesso! Modelo salvo em: {onnx_output_path}")

if __name__ == "__main__":
    run_training()
