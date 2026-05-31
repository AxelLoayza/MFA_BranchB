"""
Advanced preprocessing pipeline for biometric signature data
Prepares data for LSTM model inference
"""
import numpy as np
from typing import List, Dict, Tuple
from scipy import signal
from scipy.interpolate import interp1d
import logging

logger = logging.getLogger(__name__)


def preprocess_signature(
    stroke_points: List,
    real_length: int,
    target_frequency: int = 100,
    target_length: int = 400,
    normalization_mode: str = "balanced"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Complete preprocessing pipeline for signature data
    
    Pipeline:
    1. Recuperar longitud real (deshacer padding)
    2. Resampling a 100 Hz
    3. Suavizado de coordenadas
    4. Calcular velocidad y aceleración (diferencias centrales)
    5. Calcular ángulo unwrap
    6. Calcular curvatura
    7. Normalizar por feature
    8. Truncado inteligente (si > 400 puntos)
    9. Padding final con máscara (a 400 puntos)
    
    Args:
        stroke_points: Lista de puntos normalizados (puede incluir padding)
        real_length: Longitud real antes del padding aplicado en apiContainer
        target_frequency: Frecuencia objetivo en Hz (default 100)
        target_length: Longitud objetivo final (default 400)
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: 
            - features array (target_length, 8): [x, y, vx, vy, v_mag, theta, curv, pressure]
            - mask array (target_length,): 1 para puntos reales, 0 para padding
    """
    logger.info(f"Starting preprocessing: {len(stroke_points)} points, real_length={real_length}")
    
    # Step 1: Recuperar longitud real (eliminar padding de apiContainer)
    original_sequence = recover_original_sequence(stroke_points, real_length)
    logger.info(f"Step 1: Recovered original sequence: {len(original_sequence)} points")
    
    # Validar que tenemos suficientes puntos
    if len(original_sequence) < 100:
        raise ValueError(f"Signature too short after removing padding: {len(original_sequence)} < 100")
    
    # Step 2: Resampling a frecuencia objetivo (100 Hz)
    resampled = resample_to_frequency(original_sequence, target_frequency)
    logger.info(f"Step 2: Resampled to {target_frequency} Hz: {len(resampled)} points")
    
    # Step 3: Suavizado de coordenadas (Savitzky-Golay filter)
    smoothed = smooth_coordinates(resampled)
    logger.info(f"Step 3: Smoothed coordinates")
    
    # Step 4-6: Calcular features (velocidad, aceleración, ángulo, curvatura)
    features = extract_advanced_features(smoothed)
    logger.info(f"Step 4-6: Extracted features: shape={features.shape}")
    
    # Step 7: Normalización por feature
    features_normalized = normalize_features(features, mode=normalization_mode)
    logger.info(f"Step 7: Normalized features")
    
    # Validar normalización
    validate_normalization(features_normalized)
    
    # Step 8: Truncado inteligente si > target_length
    if len(features_normalized) > target_length:
        truncated, valid_indices = intelligent_truncate(features_normalized, target_length)
        logger.info(f"Step 8: Intelligent truncation: {len(features_normalized)} -> {len(truncated)}")
        features_normalized = truncated
    
    # Step 9: Padding final con máscara
    padded_features, mask = apply_padding_with_mask(features_normalized, target_length)
    logger.info(f"Step 9: Final padding: {len(features_normalized)} -> {padded_features.shape[0]} with mask")
    
    return padded_features, mask


def generate_master_feature(list_of_signatures: List[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, list]:
    """
    Calcula el 'Feature Maestro' a partir de 5 firmas procesadas.
    
    Args:
        list_of_signatures: Lista de 5 tuplas. Cada tupla contiene:
            - features_array: np.ndarray (400, 8)
            - mask: np.ndarray (400,)
            Solo tomamos en cuenta los features.
            
    Returns:
        Dict con los tensores promedio (mean) y desviación estándar (std) 
        como listas para fácil serialización a JSON.
    """
    logger.info(f"Generando Feature Maestro a partir de {len(list_of_signatures)} firmas")
    
    # Manejo de máscara: cada elemento puede ser (features, mask) o solo features.
    # Normalizamos las posiciones de padding a NaN para ignorarlas en las estadísticas.
    processed = []
    for item in list_of_signatures:
        if isinstance(item, tuple) or isinstance(item, list):
            f, m = item
        else:
            # Compatibilidad: si reciben solo el tensor de features
            f = item
            m = np.ones(f.shape[0], dtype=bool)

        if f.shape[1] != 8:
            raise ValueError(f"Dimensión incorrecta en Tensor. Esperado (*,8), recibido {f.shape}")

        # Crear copia y marcar padding como NaN para que np.nanmean/std lo ignore
        f_copy = f.astype(np.float64, copy=True)
        # Aceptar m siendo booleano o 0/1
        mask_bool = np.asarray(m).astype(bool)
        if mask_bool.shape[0] != f_copy.shape[0]:
            raise ValueError("Mask length does not match feature sequence length")

        # Setear las filas de padding a NaN
        f_copy[~mask_bool, :] = np.nan
        processed.append(f_copy)

    # Apilamos en un nuevo eje: shape (N, T, 8)
    stacked = np.stack(processed, axis=0)

    # Calculamos los promedios y desviaciones ignorando NaNs (padding)
    mean_tensor = np.nanmean(stacked, axis=0)
    std_tensor = np.nanstd(stacked, axis=0)
    
    # Reemplazar posibles NaNs residuales (ej. columna totalmente padding) por 0
    mean_tensor = np.nan_to_num(mean_tensor, nan=0.0)
    std_tensor = np.nan_to_num(std_tensor, nan=1.0)

    return {
        "mean": mean_tensor.tolist(),
        "std": std_tensor.tolist()
    }


def compute_dtw_medoid_raw(signatures: List[List]) -> Tuple[int, List[List[float]], List[List[float]]]:
    """
    Compute the most representative raw signature using DTW medoid.

    The medoid is selected over the x/y trajectory of the raw signatures,
    preserving the natural shape of one real sample instead of averaging it.
    """
    trajectories: List[np.ndarray] = []
    original_trajectories: List[np.ndarray] = []

    for signature_points in signatures:
        original_trajectory = np.array([[p.x, p.y] for p in signature_points], dtype=float)
        if len(original_trajectory) < 2:
            raise ValueError("No valid trajectory points found for DTW medoid")
        original_trajectories.append(original_trajectory)
        trajectories.append(resample_xy_trajectory(original_trajectory, target_points=200))

    n_signatures = len(trajectories)
    distance_matrix = np.zeros((n_signatures, n_signatures), dtype=float)

    for i in range(n_signatures):
        for j in range(i + 1, n_signatures):
            distance = dtw_distance_2d(trajectories[i], trajectories[j])
            distance_matrix[i, j] = distance
            distance_matrix[j, i] = distance

    average_distances = distance_matrix.mean(axis=1)
    medoid_index = int(np.argmin(average_distances))
    medoid_sequence = original_trajectories[medoid_index].tolist()

    logger.info(
        f"DTW raw medoid selected: index={medoid_index}, average_distance={average_distances[medoid_index]:.4f}"
    )

    return medoid_index, medoid_sequence, distance_matrix.tolist()


def resample_xy_trajectory(trajectory: np.ndarray, target_points: int = 200) -> np.ndarray:
    """
    Resample a raw x/y trajectory to a fixed number of points for DTW comparison.

    This keeps the enrollment path lightweight without changing the stored medoid.
    """
    n_points = len(trajectory)

    if n_points <= 2 or n_points <= target_points:
        return trajectory

    original_index = np.linspace(0.0, 1.0, n_points)
    target_index = np.linspace(0.0, 1.0, target_points)

    resampled = np.zeros((target_points, 2), dtype=float)
    resampled[:, 0] = np.interp(target_index, original_index, trajectory[:, 0])
    resampled[:, 1] = np.interp(target_index, original_index, trajectory[:, 1])
    return resampled


def dtw_distance_2d(sequence_a: np.ndarray, sequence_b: np.ndarray) -> float:
    """Compute DTW distance between two 2D trajectories using Euclidean cost."""
    len_a = len(sequence_a)
    len_b = len(sequence_b)

    if len_a == 0 or len_b == 0:
        return float("inf")

    cost_matrix = np.full((len_a + 1, len_b + 1), np.inf, dtype=float)
    cost_matrix[0, 0] = 0.0

    for i in range(1, len_a + 1):
        for j in range(1, len_b + 1):
            point_cost = float(np.linalg.norm(sequence_a[i - 1] - sequence_b[j - 1]))
            cost_matrix[i, j] = point_cost + min(
                cost_matrix[i - 1, j],
                cost_matrix[i, j - 1],
                cost_matrix[i - 1, j - 1],
            )

    return float(cost_matrix[len_a, len_b])


def recover_original_sequence(stroke_points: List, real_length: int) -> np.ndarray:
    """
    Recuperar secuencia original eliminando el padding aplicado en apiContainer
    
    Args:
        stroke_points: Puntos con posible padding
        real_length: Longitud real original
        
    Returns:
        np.ndarray: Secuencia original (real_length, 4) [x, y, t, p]
    """
    # Convertir a numpy array
    sequence = np.array([
        [p.x, p.y, p.t, p.p] for p in stroke_points
    ])
    
    # Si la longitud coincide con real_length, no hay padding
    if len(sequence) == real_length:
        return sequence
    
    # Si hay padding, tomar solo los primeros real_length puntos
    # Asumiendo que el padding se aplicó al final
    if len(sequence) > real_length:
        return sequence[:real_length]
    
    # Si real_length > len(sequence), algo está mal
    logger.warning(f"real_length ({real_length}) > actual length ({len(sequence)})")
    return sequence


def resample_to_frequency(sequence: np.ndarray, target_freq: int = 100) -> np.ndarray:
    """
    Resampling a frecuencia objetivo (100 Hz) con anti-aliasing
    
    Usa interpolación LINEAL (óptima para señales biométricas):
    - Movimiento humano es naturalmente suave (2-15 Hz)
    - Evita artefactos y overshoots de splines cúbicas
    - Más rápida y predecible para producción
    
    Aplica filtro anti-aliasing si frecuencia original < 50 Hz.
    
    Args:
        sequence: Array (n, 4) [x, y, t, p]
        target_freq: Frecuencia objetivo en Hz
        
    Returns:
        np.ndarray: Secuencia resampleada
    """
    n_points = len(sequence)
    
    if n_points < 2:
        return sequence
    
    # Timestamps originales (en milisegundos)
    t_original = sequence[:, 2]
    
    # Duración total en segundos
    duration_s = (t_original[-1] - t_original[0]) / 1000.0
    
    if duration_s <= 0:
        logger.warning("Duration is zero or negative, returning original sequence")
        return sequence
    
    # Calcular frecuencia original aproximada
    original_freq = (n_points - 1) / duration_s
    
    # Número de puntos objetivo según frecuencia
    n_target = int(duration_s * target_freq)
    
    # Evitar muy pocos o muchos puntos
    n_target = max(100, min(n_target, 2000))
    
    # Crear timestamps uniformes
    t_uniform = np.linspace(t_original[0], t_original[-1], n_target)
    
    # Interpolar cada feature
    resampled = np.zeros((n_target, 4))
    
    for i in range(4):  # x, y, t, p
        # 🔥 ANTI-ALIASING: Si frecuencia original < 50 Hz (Nyquist para 100 Hz)
        if original_freq < 50 and n_points > 10:
            try:
                # Aplicar filtro pasa-bajas antes de interpolar
                sos = signal.butter(4, 0.8, btype='low', output='sos')
                filtered_data = signal.sosfiltfilt(sos, sequence[:, i])
            except Exception as e:
                logger.warning(f"Anti-aliasing filter failed for feature {i}: {str(e)}")
                filtered_data = sequence[:, i]
        else:
            filtered_data = sequence[:, i]
        
        # Interpolación lineal (óptima para señales biométricas)
        resampled[:, i] = np.interp(t_uniform, t_original, filtered_data)
    
    logger.info(f"Resampled from {original_freq:.1f} Hz ({n_points} pts) to {target_freq} Hz ({n_target} pts)")
    
    return resampled


def smooth_coordinates(sequence: np.ndarray, window_length: int = 7, polyorder: int = 3) -> np.ndarray:
    """
    Suavizado de coordenadas usando filtro Savitzky-Golay
    
    Args:
        sequence: Array (n, 4) [x, y, t, p]
        window_length: Longitud de la ventana (debe ser impar)
        polyorder: Orden del polinomio
        
    Returns:
        np.ndarray: Secuencia suavizada
    """
    n = len(sequence)
    
    # Ajustar window_length si es necesario
    if window_length >= n:
        window_length = n if n % 2 == 1 else n - 1
    if window_length < polyorder + 2:
        window_length = polyorder + 2
    if window_length % 2 == 0:
        window_length += 1
    
    smoothed = sequence.copy()
    
    # Suavizar x e y (no t ni p para preservar timestamps y presión original)
    for i in [0, 1]:  # x, y
        smoothed[:, i] = signal.savgol_filter(sequence[:, i], window_length, polyorder)
    
    return smoothed


def extract_advanced_features(sequence: np.ndarray) -> np.ndarray:
    """
    Extraer features avanzadas: velocidad, aceleración, ángulo, curvatura
    
    Features finales (8):
    1. x (suavizado)
    2. y (suavizado)
    3. vx (velocidad en x)
    4. vy (velocidad en y)
    5. v_magnitude (magnitud de velocidad)
    6. theta (ángulo unwrap)
    7. curvature (curvatura)
    8. pressure (presión)
    
    Args:
        sequence: Array (n, 4) [x, y, t, p]
        
    Returns:
        np.ndarray: Features (n, 8)
    """
    n = len(sequence)
    features = np.zeros((n, 8))
    
    x = sequence[:, 0]
    y = sequence[:, 1]
    t = sequence[:, 2]
    p = sequence[:, 3]
    
    # Features 1-2: Coordenadas suavizadas
    features[:, 0] = x
    features[:, 1] = y
    
    # Calcular dt (en segundos)
    dt = np.diff(t) / 1000.0  # milisegundos a segundos
    dt[dt == 0] = 0.001  # Evitar división por cero
    
    # Features 3-4: Velocidad con diferencias centrales
    vx = np.zeros(n)
    vy = np.zeros(n)
    
    # Diferencias centrales (interior)
    for i in range(1, n - 1):
        dt_avg = (dt[i-1] + dt[i]) / 2.0
        vx[i] = (x[i+1] - x[i-1]) / (2 * dt_avg) if dt_avg > 0 else 0
        vy[i] = (y[i+1] - y[i-1]) / (2 * dt_avg) if dt_avg > 0 else 0
    
    # Bordes: diferencias hacia adelante/atrás
    if n > 1:
        vx[0] = (x[1] - x[0]) / dt[0] if dt[0] > 0 else 0
        vy[0] = (y[1] - y[0]) / dt[0] if dt[0] > 0 else 0
        vx[-1] = (x[-1] - x[-2]) / dt[-1] if dt[-1] > 0 else 0
        vy[-1] = (y[-1] - y[-2]) / dt[-1] if dt[-1] > 0 else 0
    
    features[:, 2] = vx
    features[:, 3] = vy
    
    # Feature 5: Magnitud de velocidad
    v_magnitude = np.sqrt(vx**2 + vy**2)
    features[:, 4] = v_magnitude
    
    # Feature 6: Ángulo unwrap
    theta = np.arctan2(vy, vx)
    theta_unwrap = np.unwrap(theta)  # Unwrap para continuidad
    features[:, 5] = theta_unwrap
    
    # Feature 7: Curvatura
    # Curvatura = |vx*ay - vy*ax| / (vx^2 + vy^2)^(3/2)
    ax = np.zeros(n)
    ay = np.zeros(n)
    
    # Aceleración con diferencias centrales
    for i in range(1, n - 1):
        dt_avg = (dt[i-1] + dt[i]) / 2.0
        ax[i] = (vx[i+1] - vx[i-1]) / (2 * dt_avg) if dt_avg > 0 else 0
        ay[i] = (vy[i+1] - vy[i-1]) / (2 * dt_avg) if dt_avg > 0 else 0
    
    # Bordes
    if n > 1:
        ax[0] = (vx[1] - vx[0]) / dt[0] if dt[0] > 0 else 0
        ay[0] = (vy[1] - vy[0]) / dt[0] if dt[0] > 0 else 0
        ax[-1] = (vx[-1] - vx[-2]) / dt[-1] if dt[-1] > 0 else 0
        ay[-1] = (vy[-1] - vy[-2]) / dt[-1] if dt[-1] > 0 else 0
    
    # Curvatura
    numerator = np.abs(vx * ay - vy * ax)
    denominator = (vx**2 + vy**2)**(3/2)
    denominator[denominator == 0] = 1e-10  # Evitar división por cero
    curvature = numerator / denominator
    
    # Clip curvatura a rango razonable
    curvature_clip = np.clip(curvature, -10, 10)
    features[:, 6] = curvature_clip
    
    # Feature 8: Presión
    features[:, 7] = p
    
    return features


def _load_global_stats():
    """Try to load global stats (mean/std) from Task2 artifacts if available."""
    try:
        from pathlib import Path
        base = Path(__file__).resolve().parents[2]  # cloud_service/private
        stats_path = base / "Task2_Embedding" / "global_stats.json"
        if stats_path.exists():
            import json
            with open(stats_path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        return None
    return None


def normalize_features(features: np.ndarray, mode: str = "balanced") -> np.ndarray:
    """
    Normalización por feature. Modos disponibles:
    - "per_sample": normalización basada únicamente en estadísticas de la muestra (comportamiento previo)
    - "global": usa estadísticas globales si están disponibles (min/max y mean/std del master)
    - "balanced": centra por muestra (invariancia traslación) y escala por std global robusta si existe

    Nota: no se cambian el número de características para preservar compatibilidad con el modelo.
    
    Args:
        features: Array (n, 8) sin normalizar
        
    Returns:
        np.ndarray: Features normalizadas (n, 8)
    """
    normalized = features.copy().astype(np.float64)

    mode = (mode or "balanced").lower()
    global_stats = _load_global_stats()

    # PER-SAMPLE: behavior similar to previous implementation (statistics from the sample)
    if mode == "per_sample":
        # x,y min-max per sample
        for i in [0, 1]:
            min_val = features[:, i].min()
            max_val = features[:, i].max()
            if max_val > min_val:
                normalized[:, i] = (features[:, i] - min_val) / (max_val - min_val)

        for i in [2, 3, 4, 6]:
            mean_val = features[:, i].mean()
            std_val = features[:, i].std()
            if std_val > 0:
                normalized[:, i] = (features[:, i] - mean_val) / std_val

        theta_mean = features[:, 5].mean()
        theta_std = features[:, 5].std()
        if theta_std > 0:
            normalized[:, 5] = (features[:, 5] - theta_mean) / theta_std
        else:
            normalized[:, 5] = 0.0

        return normalized

    # GLOBAL: try to use loaded global stats; fall back to per-sample when missing
    if mode == "global":
        if global_stats is not None:
            # x,y use global min/max if provided, else per-sample
            try:
                gmin = np.array(global_stats.get("min", []))
                gmax = np.array(global_stats.get("max", []))
                for i in [0, 1]:
                    if gmax.size > i and gmax[i] > gmin[i]:
                        normalized[:, i] = (features[:, i] - gmin[i]) / (gmax[i] - gmin[i])
                    else:
                        mn = features[:, i].min(); mx = features[:, i].max()
                        if mx > mn:
                            normalized[:, i] = (features[:, i] - mn) / (mx - mn)

                # use global mean/std for dynamic features where available
                gmean = np.array(global_stats.get("mean", []))
                gstd = np.array(global_stats.get("std", []))
                for i in [2, 3, 4, 5, 6]:
                    if gstd.size > i and gstd[i] > 1e-6:
                        normalized[:, i] = (features[:, i] - gmean[i]) / gstd[i]
                    else:
                        m = features[:, i].mean(); s = features[:, i].std()
                        if s > 0:
                            normalized[:, i] = (features[:, i] - m) / s

                return normalized
            except Exception:
                # fallback
                mode = "per_sample"

    # BALANCED (default): center per-sample (remove mean for x/y) and scale by global std if available
    # This provides translation invariance while preserving scale relations across users
    # Step A: center x,y per-sample
    for i in [0, 1]:
        mu = features[:, i].mean()
        normalized[:, i] = features[:, i] - mu

    # Step B: scale dynamic features by robust global std if available
    if global_stats is not None:
        try:
            gstd = np.array(global_stats.get("std", []))
            # apply robust clipping to gstd (avoid very small values)
            for i in [0, 1, 2, 3, 4, 5, 6]:
                if gstd.size > i and gstd[i] > 1e-6:
                    normalized[:, i] = normalized[:, i] / max(gstd[i], 1e-6)
                else:
                    s = features[:, i].std()
                    if s > 1e-6:
                        normalized[:, i] = normalized[:, i] / s
        except Exception:
            # fallback to per-sample std
            for i in [2, 3, 4, 5, 6]:
                s = features[:, i].std()
                if s > 0:
                    normalized[:, i] = normalized[:, i] / s
    else:
        # No global stats: use per-sample std as fallback for scale
        for i in [2, 3, 4, 5, 6]:
            s = features[:, i].std()
            if s > 0:
                normalized[:, i] = normalized[:, i] / s

    # Finally, map x,y to [0,1] range by robust min/max (clip percentiles)
    for i in [0, 1]:
        low = np.percentile(normalized[:, i], 1)
        high = np.percentile(normalized[:, i], 99)
        if high > low:
            normalized[:, i] = (normalized[:, i] - low) / (high - low)
            normalized[:, i] = np.clip(normalized[:, i], 0.0, 1.0)

    # Theta: normalize by its std
    tstd = normalized[:, 5].std()
    if tstd > 0:
        normalized[:, 5] = normalized[:, 5] / tstd
    else:
        normalized[:, 5] = 0.0

    # Pressure keep as-is
    normalized[:, 7] = features[:, 7]

    return normalized


def validate_normalization(features: np.ndarray):
    """
    Validar que la normalización se hizo correctamente
    Lanza excepción si hay problemas
    
    Args:
        features: Array (n, 8) normalizado
    """
    # Coordenadas en [0, 1] (con margen de tolerancia)
    assert features[:, :2].min() >= -0.01, f"x/y min too low: {features[:, :2].min()}"
    assert features[:, :2].max() <= 1.01, f"x/y max too high: {features[:, :2].max()}"
    
    # Z-score features (vx, vy, v_mag, theta_unwrap, curvature): ~95% en [-3, 3]
    z_features = features[:, [2, 3, 4, 5, 6]]
    z_mean = np.abs(z_features).mean()
    assert z_mean < 2.5, f"Z-score mean too high: {z_mean}"
    
    # Presión en [0, 1]
    assert features[:, 7].min() >= -0.01, f"pressure min too low: {features[:, 7].min()}"
    assert features[:, 7].max() <= 1.01, f"pressure max too high: {features[:, 7].max()}"
    
    # Sin NaN/Inf
    assert not np.any(np.isnan(features)), "Features contain NaN"
    assert not np.any(np.isinf(features)), "Features contain Inf"
    
    logger.info("✓ Normalization validation passed")


def intelligent_truncate(sequence: np.ndarray, target: int = 400) -> Tuple[np.ndarray, List[int]]:
    """
    Truncado inteligente eliminando warm-up y lifting
    
    Args:
        sequence: Array (n, 8) con features
        target: Longitud objetivo (default 400)
        
    Returns:
        Tuple[np.ndarray, List[int]]: 
            - Secuencia truncada
            - Índices válidos
    """
    n = len(sequence)
    
    if n <= target:
        return sequence, list(range(n))
    
    # Detectar warm-up dinámicamente usando magnitud de velocidad (feature 4)
    velocities = sequence[:, 4]  # v_magnitude
    
    # Warm-up: hasta que velocidad supera 20% del máximo
    max_velocity = velocities.max()
    if max_velocity > 0:
        warmup_threshold = 0.2 * max_velocity
        warmup_end = np.argmax(velocities > warmup_threshold)
    else:
        warmup_end = 0
    
    # Lifting: últimos 5%
    lifting_start = int(n * 0.95)
    
    # Región válida (excluir warm-up y lifting)
    valid = sequence[warmup_end:lifting_start]
    
    if len(valid) > target:
        # Tomar ventana central
        center = len(valid) // 2
        half = target // 2
        start_idx = max(0, center - half)
        end_idx = start_idx + target
        
        # Ajustar si nos pasamos del final
        if end_idx > len(valid):
            end_idx = len(valid)
            start_idx = end_idx - target
        
        truncated = valid[start_idx:end_idx]
        indices = list(range(warmup_end + start_idx, warmup_end + end_idx))
        
        logger.info(f"Truncated {n} -> {len(truncated)} (removed warm-up: {warmup_end}, lifting: {n-lifting_start})")
        return truncated, indices
    
    indices = list(range(warmup_end, lifting_start))
    return valid, indices


def apply_padding_with_mask(sequence: np.ndarray, target_length: int = 400) -> Tuple[np.ndarray, np.ndarray]:
    """
    Padding final con máscara
    
    Args:
        sequence: Array (n, 8) con features
        target_length: Longitud objetivo (default 400)
        
    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - Secuencia con padding (target_length, 8)
            - Máscara (target_length,): 1 para reales, 0 para padding
    """
    n = len(sequence)
    
    if n >= target_length:
        return sequence[:target_length], np.ones(target_length)
    
    # Crear array con padding de zeros
    padded = np.zeros((target_length, sequence.shape[1]))
    padded[:n] = sequence
    
    # Crear máscara: 1 para puntos reales, 0 para padding
    mask = np.zeros(target_length)
    mask[:n] = 1
    
    logger.info(f"Applied padding: {n} -> {target_length} points")
    return padded, mask
