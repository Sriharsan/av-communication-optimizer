import requests
import random
import time
import logging
from datetime import datetime
import speedtest

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RealtimeNetworkAPI:
    def __init__(self, use_real_api=True):
        self.use_real_api = use_real_api
        self.speedtest_client = None
        if use_real_api:
            try:
                self.speedtest_client = speedtest.Speedtest()
                logger.info('Speedtest API initialized successfully')
            except Exception as e:
                logger.warning(f'Speedtest API initialization failed: {e}. Using simulation.')
                self.use_real_api = False
    
    def get_network_metrics(self):
        '''Get real-time network bandwidth and latency'''
        if self.use_real_api and self.speedtest_client:
            try:
                logger.info('Fetching real network metrics...')
                self.speedtest_client.get_best_server()
                
                # Download speed (Mbps)
                download_speed = self.speedtest_client.download() / 1_000_000
                
                # Latency (ms)
                latency = self.speedtest_client.results.ping
                
                logger.info(f'Real metrics - Bandwidth: {download_speed:.2f} Mbps, Latency: {latency:.2f} ms')
                return download_speed, latency
            except Exception as e:
                logger.error(f'Real network test failed: {e}. Using simulation.')
                return self._simulate_network_metrics()
        else:
            return self._simulate_network_metrics()
    
    def _simulate_network_metrics(self):
        '''Simulate network metrics (fallback)'''
        bandwidth = random.uniform(100, 900)
        latency = random.uniform(10, 150)
        logger.info(f'Simulated metrics - Bandwidth: {bandwidth:.2f} Mbps, Latency: {latency:.2f} ms')
        return bandwidth, latency
    
    def get_vehicle_telemetry(self, vehicle_id):
        '''Simulate real-time vehicle telemetry API call'''
        telemetry = {
            'vehicle_id': vehicle_id,
            'timestamp': datetime.now().isoformat(),
            'speed_kmh': random.uniform(20, 120),
            'acceleration': random.uniform(-4, 4),
            'cpu_usage_percent': random.uniform(30, 90),
            'edge_battery_level': random.uniform(25, 100),
            'edge_cpu_available': random.uniform(45, 95),
            'edge_memory_mb': random.uniform(512, 2048),
            'data_size_mb': random.uniform(2, 25)
        }
        logger.info(f'Telemetry fetched for vehicle {vehicle_id}')
        return telemetry
    
    def get_cloud_latency(self, region='us-central1'):
        '''Simulate cloud region latency check'''
        region_latencies = {
            'us-central1': random.uniform(10, 30),
            'us-east1': random.uniform(20, 50),
            'europe-west1': random.uniform(80, 120),
            'asia-southeast1': random.uniform(100, 180)
        }
        latency = region_latencies.get(region, random.uniform(30, 100))
        logger.info(f'Cloud latency ({region}): {latency:.2f} ms')
        return latency
    
    def get_edge_device_status(self, device_id):
        '''Simulate edge device health check API'''
        status = {
            'device_id': device_id,
            'online': random.choice([True, True, True, False]),  # 75% online
            'cpu_temp': random.uniform(40, 85),
            'memory_available': random.uniform(512, 2048),
            'battery_health': random.uniform(70, 100),
            'last_heartbeat': datetime.now().isoformat()
        }
        return status

class GoogleCloudAPI:
    '''Simulate Google Cloud Platform API calls'''
    
    @staticmethod
    def get_cloud_run_metrics():
        '''Simulate Cloud Run instance metrics'''
        return {
            'active_instances': random.randint(1, 8),
            'avg_response_time_ms': random.uniform(20, 80),
            'requests_per_second': random.uniform(100, 5000),
            'cpu_utilization': random.uniform(20, 75)
        }
    
    @staticmethod
    def get_compute_engine_availability(zone='us-central1-a'):
        '''Simulate GCE availability check'''
        return {
            'zone': zone,
            'available': True,
            'cpu_quota_remaining': random.randint(10, 100),
            'estimated_latency_ms': random.uniform(5, 25)
        }
    
    @staticmethod
    def predict_scaling_needs(current_load):
        '''Simulate predictive auto-scaling'''
        if current_load > 80:
            return {'action': 'scale_up', 'target_instances': 5}
        elif current_load < 20:
            return {'action': 'scale_down', 'target_instances': 1}
        else:
            return {'action': 'maintain', 'target_instances': 2}
