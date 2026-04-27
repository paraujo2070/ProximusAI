import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime

# Bibliotecas de ML
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_squared_error, r2_score, classification_report

# Bibliotecas ONNX
try:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
except ImportError:
    print("\n[TRAINER] Erro: Instale 'skl2onnx' e 'onnxruntime'.\n")
    import sys
    sys.exit(1)


def get_latest_dataset(data_dir):
    files = glob.glob(os.path.join(data_dir, "*.parquet"))
    if not files: return None
    return max(files, key=os.path.getctime)

def run_training(dataset_path_arg=None, onnx_output_arg=None):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "output")
    
    dataset_path = dataset_path_arg if dataset_path_arg else get_latest_dataset(output_dir)
    if not dataset_path:
        print(f"[TRAINER] Erro: Dataset não encontrado em {output_dir}")
        return None

    if not onnx_output_arg:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        onnx_output_path = os.path.join(output_dir, f"model_proximus_rf_{timestamp}.onnx")
    else:
        onnx_output_path = onnx_output_arg

    print(f"[TRAINER] Lendo dataset: {dataset_path}")
    df = pd.read_parquet(dataset_path)
    
    df['Hora_Segundos'] = pd.to_timedelta(df['Hora']).dt.total_seconds()
    df['grupo_tempo'] = (df['Hora_Segundos'] // 60).astype(int) 

    # Para RF, o RSSI_Bruto costuma ser suficiente, mas você pode testar com o Suavizado também
    features = ['Hora_Segundos', 'RSSI_Bruto']
    X = df[features].values.astype(np.float32)
    y = df['Distancia'].values.astype(np.float32)
    groups = df['grupo_tempo'].values

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    preprocessor = ColumnTransformer(
        transformers=[
            ('hora_scaler', StandardScaler(), [0]),
            ('rssi_bruto', 'passthrough', [1])
        ]
    )

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(
            n_estimators=200, 
            max_depth=15, 
            min_samples_split=10,
            random_state=42,
            n_jobs=-1
        ))
    ])
    
    print("[TRAINER] Iniciando treinamento Random Forest...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\n[TRAINER] Random Forest concluído.")
    print(f"R² Score: {r2:.4f} | MSE: {mse:.4f}")

    # Relatório de Classificação (Categorizando por metros para métricas de Precision/Recall)
    y_test_bins = np.round(y_test).astype(int)
    y_pred_bins = np.round(y_pred).astype(int)
    
    print("\n[EVAL] Relatório de Classificação (Baseado em faixas de 1 metro):")
    print(classification_report(y_test_bins, y_pred_bins, zero_division=0))
    
    try:
        initial_type = [('float_input', FloatTensorType([None, 2]))]
        onx = convert_sklearn(pipeline, initial_types=initial_type, target_opset=12)
        with open(onnx_output_path, "wb") as f:
            f.write(onx.SerializeToString())
        print(f"[TRAINER] Exportado para ONNX: {onnx_output_path}")
    except Exception as e:
        print(f"[TRAINER] Erro ao exportar ONNX: {e}")

    return onnx_output_path

if __name__ == "__main__":
    run_training()
