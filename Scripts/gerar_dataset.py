import pandas as pd
import numpy as np
from geopy.distance import geodesic
from datetime import datetime
import os
import sys

try:
    from filterpy.kalman import KalmanFilter
    from filterpy.common import Q_discrete_white_noise
except ImportError:
    print("\nERRO: A biblioteca 'filterpy' não está instalada. Execute: pip install filterpy\n")
    sys.exit(1)

# Configurações
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_COORDS = (-7.841972, -35.314854)
INPUT_PATH = os.path.join(BASE_DIR, 'Dados', 'ble_radar_export.csv')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
CALIBRATION_START_INDEX = 4894  # Ponto onde o celular está na referência

def get_next_output_path():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    date_str = datetime.now().strftime('%Y-%m-%d')
    seq = 1
    while True:
        path = os.path.join(OUTPUT_DIR, f"dataset_{date_str}_{seq:02d}.parquet")
        if not os.path.exists(path): return path
        seq += 1

def aplicar_kalman_calibrado(lats, lons, r_variance_lat, r_variance_lon, offset_lat, offset_lon):
    """Aplica Kalman usando variância e offset calculados na calibração"""
    n = len(lats)
    kf = KalmanFilter(dim_x=4, dim_z=2)
    
    # Corrigindo o bias inicial antes de filtrar
    lats_corrigidos = lats - offset_lat
    lons_corrigidos = lons - offset_lon

    kf.x = np.array([lats_corrigidos[0], lons_corrigidos[0], 0, 0])
    dt = 1.0
    kf.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
    kf.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
    
    # R (Incerteza da Medição) baseada na calibração real
    kf.R = np.diag([r_variance_lat, r_variance_lon])
    
    # Q (Incerteza do Processo) - Ajustado para ser mais rígido se R for alto
    kf.Q = Q_discrete_white_noise(dim=2, dt=dt, var=1e-8, block_size=2)
    kf.P *= 100.0

    filt_lats, filt_lons = np.zeros(n), np.zeros(n)
    for i in range(n):
        kf.predict()
        kf.update(np.array([lats_corrigidos[i], lons_corrigidos[i]]))
        filt_lats[i], filt_lons[i] = kf.x[0], kf.x[1]
        
    return filt_lats, filt_lons

def processar_ble_data():
    output_path = get_next_output_path()
    print(f"Lendo: {INPUT_PATH}")
    
    try:
        df = pd.read_csv(INPUT_PATH, sep=';')
    except Exception as e:
        print(f"Erro: {e}")
        return

    df = df.dropna(subset=['Latitude', 'Longitude']).copy()
    df['Hora'] = pd.to_datetime(df['Data']).dt.strftime('%H:%M:%S')

    # --- FASE DE CALIBRAÇÃO (Leitura 4894 em diante) ---
    print(f"Calibrando a partir do índice {CALIBRATION_START_INDEX}...")
    df_calib = df.iloc[CALIBRATION_START_INDEX:]
    
    if len(df_calib) > 0:
        # Calcula o erro médio (Bias/Offset)
        offset_lat = df_calib['Latitude'].mean() - REF_COORDS[0]
        offset_lon = df_calib['Longitude'].mean() - REF_COORDS[1]
        
        # Calcula a variância real do sensor parado
        r_var_lat = df_calib['Latitude'].var()
        r_var_lon = df_calib['Longitude'].var()
        
        # Se a variância for zero (poucos dados), usa um valor padrão mínimo
        r_var_lat = max(r_var_lat, 1e-10)
        r_var_lon = max(r_var_lon, 1e-10)
        
        print(f"Offset detectado: Lat {offset_lat:.8f}, Lon {offset_lon:.8f}")
        print(f"Variância do Sensor (R): Lat {r_var_lat:.12f}, Lon {r_var_lon:.12f}")
    else:
        print("Aviso: Dados insuficientes para calibração. Usando padrões.")
        offset_lat, offset_lon = 0, 0
        r_var_lat, r_var_lon = (0.0001**2), (0.0001**2)

    # --- FILTRAGEM ---
    # 1. RSSI: Preservar bruto e criar versão suavizada (Filtro de Mediana)
    print("Processando colunas de RSSI (Bruto e Suavizado)...")
    df['RSSI_Suavizado'] = df['RSSI_Real'].rolling(window=7, center=True, min_periods=1).median()

    # 2. LOCALIZAÇÃO: Kalman Calibrado
    print("Aplicando Kalman com parâmetros de calibração...")
    df['Lat_K'], df['Lon_K'] = aplicar_kalman_calibrado(
        df['Latitude'].values, df['Longitude'].values, 
        r_var_lat, r_var_lon, offset_lat, offset_lon
    )

    # 3. DISTÂNCIA
    print("Recalculando distâncias...")
    df['Distancia'] = df.apply(
        lambda row: geodesic(REF_COORDS, (row['Lat_K'], row['Lon_K'])).meters,
        axis=1
    )

    # Exportação final com ambas as colunas de RSSI
    df_final = df[['Hora', 'RSSI_Real', 'RSSI_Suavizado', 'Distancia']].rename(
        columns={'RSSI_Real': 'RSSI_Bruto'}
    )
    
    # Ajuste fino: Se o celular está na referência, a distância deve tender a 0
    # O Kalman pode deixar um resíduo, então forçamos valores muito baixos para 0
    df_final.loc[df_final['Distancia'] < 0.5, 'Distancia'] = 0.0

    df_final.to_parquet(output_path, index=False)
    print(f"\nSucesso! Arquivo gerado: {output_path}")
    print(df_final.iloc[CALIBRATION_START_INDEX-5:CALIBRATION_START_INDEX+5]) # Mostra transição da calibração

if __name__ == "__main__":
    processar_ble_data()
