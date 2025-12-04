import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import pickle
from google.cloud import storage
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VehicleDataLoader:
    def __init__(self, data_path='data/', use_gcs=False, bucket_name=None):
        self.data_path = data_path
        self.use_gcs = use_gcs
        self.bucket_name = bucket_name
        np.random.seed(42)
    
    def load_from_gcs(self, blob_name='vehicle_data.csv'):
        try:
            client = storage.Client()
            bucket = client.bucket(self.bucket_name)
            blob = bucket.blob(blob_name)
            data = blob.download_as_text()
            from io import StringIO
            df = pd.read_csv(StringIO(data))
            logger.info(f'Loaded {len(df)} records from GCS')
            return df
        except Exception as e:
            logger.error(f'GCS load failed: {e}')
            return None
    
    def load_kaggle_data(self):
        if self.use_gcs and self.bucket_name:
            df = self.load_from_gcs()
            if df is not None:
                return self._process_kaggle_data(df)
        
        csv_path = os.path.join(self.data_path, 'vehicle_data.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            logger.info(f'Loaded {len(df)} records from local file')
            return self._process_kaggle_data(df)
        
        logger.warning('No dataset found, generating synthetic data')
        return self._generate_realistic_data()
    
    def _process_kaggle_data(self, df):
        df.columns = df.columns.str.lower().str.replace(' ', '_')
        
        if 'timestamp' not in df.columns:
            df['timestamp'] = [datetime.now() - timedelta(seconds=i*10) for i in range(len(df))]
        if 'vehicle_id' not in df.columns:
            df['vehicle_id'] = np.random.randint(1, 101, len(df))
        if 'speed' in df.columns:
            df['speed_kmh'] = df['speed']
        elif 'speed_kmh' not in df.columns:
            df['speed_kmh'] = np.random.uniform(0, 120, len(df))
        
        # Realistic network conditions
        df['bandwidth_mbps'] = np.where(
            df['speed_kmh'] > 80, 
            np.random.uniform(50, 400, len(df)),
            np.random.uniform(150, 900, len(df))
        )
        
        # 20% poor connectivity zones
        poor_conn = np.random.random(len(df)) < 0.20
        df.loc[poor_conn, 'bandwidth_mbps'] = np.random.uniform(10, 120, sum(poor_conn))
        
        df['network_latency_ms'] = np.where(
            df['speed_kmh'] > 80,
            np.random.uniform(60, 180, len(df)),
            np.random.uniform(10, 90, len(df))
        )
        
        # Edge constraints
        df['edge_cpu_available'] = np.random.uniform(40, 100, len(df))
        df['edge_battery_level'] = np.random.uniform(20, 100, len(df))
        df['edge_memory_mb'] = np.random.uniform(512, 2048, len(df))
        
        # CPU usage
        df['cpu_usage_percent'] = 30 + (df['speed_kmh'] / 120) * 60 + np.random.uniform(-10, 10, len(df))
        df['cpu_usage_percent'] = df['cpu_usage_percent'].clip(20, 95)
        
        if 'acceleration' not in df.columns:
            df['acceleration'] = np.random.uniform(-5, 5, len(df))
        
        # Variable data sizes
        df['data_size_mb'] = 1 + abs(df['acceleration']) * 4 + (df['speed_kmh'] / 25) + np.random.uniform(0, 18, len(df))
        
        # Smart priority assignment
        df['priority'] = 'Normal'
        df.loc[df['speed_kmh'] > 100, 'priority'] = 'Important'
        df.loc[abs(df['acceleration']) > 3.5, 'priority'] = 'Critical'
        df.loc[(df['speed_kmh'] < 20) & (abs(df['acceleration']) < 1), 'priority'] = 'Normal'
        
        # Computational complexity
        df['computational_complexity'] = (df['data_size_mb'] * df['cpu_usage_percent']) / 100
        
        # REALISTIC processing times
        edge_base_time = df['computational_complexity'] * np.random.uniform(10, 28, len(df))
        edge_penalty = np.where(
            (df['edge_cpu_available'] < 55) | (df['edge_battery_level'] < 35),
            np.random.uniform(80, 250, len(df)),
            0
        )
        df['edge_processing_time_ms'] = edge_base_time + edge_penalty
        
        # Cloud processing with GPU acceleration
        cloud_speedup = np.where(df['data_size_mb'] > 12, 0.55, 1.0)
        cloud_gpu_boost = np.where(df['computational_complexity'] > 50, 0.7, 1.0)
        df['cloud_processing_time_ms'] = df['computational_complexity'] * np.random.uniform(12, 35, len(df)) * cloud_speedup * cloud_gpu_boost
        
        # Total times with network overhead
        df['total_edge_time'] = df['edge_processing_time_ms'] + df['network_latency_ms'] * 0.25
        df['total_cloud_time'] = df['cloud_processing_time_ms'] + df['network_latency_ms'] * 1.4
        
        # Complex workloads favor cloud
        complex_workload = (df['data_size_mb'] > 12) & (df['bandwidth_mbps'] > 450)
        df.loc[complex_workload, 'total_cloud_time'] *= 0.48
        
        # Battery-critical situations
        critical_battery = df['edge_battery_level'] < 28
        df.loc[critical_battery, 'total_edge_time'] *= 3.2
        
        # High complexity workloads
        high_complexity = df['computational_complexity'] > 60
        df.loc[high_complexity, 'total_cloud_time'] *= 0.6
        
        df['network_quality_score'] = (df['bandwidth_mbps'] / 1000) / (df['network_latency_ms'] / 100 + 0.1)
        df['edge_health_score'] = (df['edge_cpu_available'] * df['edge_battery_level'] * df['edge_memory_mb']) / 10000
        df['workload_intensity'] = df['data_size_mb'] * df['cpu_usage_percent'] / (df['bandwidth_mbps'] + 1)
        df['time_difference_ratio'] = df['total_edge_time'] / (df['total_cloud_time'] + 1)
        df['battery_cpu_interaction'] = df['edge_battery_level'] * df['edge_cpu_available'] / 100
        df['latency_bandwidth_ratio'] = df['network_latency_ms'] / (df['bandwidth_mbps'] + 1)
        
        logger.info(f'Processed {len(df)} records with realistic constraints')
        return df
    
    def _generate_realistic_data(self, n_samples=8000):
        timestamps = [datetime.now() - timedelta(seconds=i*10) for i in range(n_samples)]
        hour_of_day = np.array([t.hour for t in timestamps])
        is_rush_hour = ((hour_of_day >= 7) & (hour_of_day <= 9)) | ((hour_of_day >= 17) & (hour_of_day <= 19))
        
        data = {
            'timestamp': timestamps,
            'vehicle_id': np.random.randint(1, 150, n_samples)
        }
        
        base_speed = np.random.uniform(15, 110, n_samples)
        data['speed_kmh'] = np.where(is_rush_hour, base_speed * 0.55, base_speed)
        data['acceleration'] = np.random.uniform(-4.5, 4.5, n_samples)
        
        is_highway = data['speed_kmh'] > 80
        data['bandwidth_mbps'] = np.where(is_highway, np.random.uniform(50, 400, n_samples), np.random.uniform(150, 900, n_samples))
        
        poor_conn = np.random.random(n_samples) < 0.20
        data['bandwidth_mbps'] = np.where(poor_conn, np.random.uniform(10, 120, n_samples), data['bandwidth_mbps'])
        
        data['network_latency_ms'] = np.where(is_highway, np.random.uniform(60, 180, n_samples), np.random.uniform(10, 90, n_samples))
        data['edge_cpu_available'] = np.random.uniform(40, 100, n_samples)
        data['edge_battery_level'] = np.random.uniform(20, 100, n_samples)
        data['edge_memory_mb'] = np.random.uniform(512, 2048, n_samples)
        data['cpu_usage_percent'] = np.clip(35 + (data['speed_kmh'] / 120) * 55 + np.random.uniform(-8, 18, n_samples), 20, 95)
        data['data_size_mb'] = 2.5 + abs(data['acceleration']) * 4.5 + (data['speed_kmh'] / 22) + np.random.uniform(0, 15, n_samples)
        
        priority = ['Normal'] * n_samples
        for i in range(n_samples):
            if data['speed_kmh'][i] > 100 or abs(data['acceleration'][i]) > 3.5:
                priority[i] = 'Critical'
            elif data['speed_kmh'][i] > 70 or abs(data['acceleration'][i]) > 2:
                priority[i] = 'Important'
        data['priority'] = priority
        
        df = pd.DataFrame(data)
        df['computational_complexity'] = (df['data_size_mb'] * df['cpu_usage_percent']) / 100
        
        edge_base = df['computational_complexity'] * np.random.uniform(10, 28, n_samples)
        edge_penalty = np.where((df['edge_cpu_available'] < 55) | (df['edge_battery_level'] < 35),
                                np.random.uniform(80, 250, n_samples), 0)
        df['edge_processing_time_ms'] = edge_base + edge_penalty
        
        cloud_speedup = np.where(df['data_size_mb'] > 12, 0.55, 1.0)
        cloud_gpu = np.where(df['computational_complexity'] > 50, 0.7, 1.0)
        df['cloud_processing_time_ms'] = df['computational_complexity'] * np.random.uniform(12, 35, n_samples) * cloud_speedup * cloud_gpu
        
        df['total_edge_time'] = df['edge_processing_time_ms'] + df['network_latency_ms'] * 0.25
        df['total_cloud_time'] = df['cloud_processing_time_ms'] + df['network_latency_ms'] * 1.4
        
        complex = (df['data_size_mb'] > 12) & (df['bandwidth_mbps'] > 450)
        df.loc[complex, 'total_cloud_time'] *= 0.48
        
        critical_batt = df['edge_battery_level'] < 28
        df.loc[critical_batt, 'total_edge_time'] *= 3.2
        
        high_comp = df['computational_complexity'] > 60
        df.loc[high_comp, 'total_cloud_time'] *= 0.6

        df['network_quality_score'] = (df['bandwidth_mbps'] / 1000) / (df['network_latency_ms'] / 100 + 0.1)
        df['edge_health_score'] = (df['edge_cpu_available'] * df['edge_battery_level'] * df['edge_memory_mb']) / 10000
        df['workload_intensity'] = df['data_size_mb'] * df['cpu_usage_percent'] / (df['bandwidth_mbps'] + 1)
        df['time_difference_ratio'] = df['total_edge_time'] / (df['total_cloud_time'] + 1)
        df['battery_cpu_interaction'] = df['edge_battery_level'] * df['edge_cpu_available'] / 100
        df['latency_bandwidth_ratio'] = df['network_latency_ms'] / (df['bandwidth_mbps'] + 1)
        
        logger.info(f'Generated {n_samples} synthetic records')
        return df
