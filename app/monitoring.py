from google.cloud import monitoring_v3
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CloudMonitoring:
    def __init__(self, project_id=None, use_monitoring=False):
        self.project_id = project_id
        self.use_monitoring = use_monitoring
        if use_monitoring and project_id:
            try:
                self.client = monitoring_v3.MetricServiceClient()
                self.project_name = f'projects/{project_id}'
                logger.info('Cloud Monitoring initialized')
            except Exception as e:
                logger.error(f'Monitoring initialization failed: {e}')
                self.use_monitoring = False
    
    def write_metric(self, metric_type, value, labels=None):
        if not self.use_monitoring:
            return
        
        try:
            series = monitoring_v3.TimeSeries()
            series.metric.type = f'custom.googleapis.com/{metric_type}'
            
            if labels:
                for key, val in labels.items():
                    series.metric.labels[key] = str(val)
            
            now = time.time()
            seconds = int(now)
            nanos = int((now - seconds) * 10 ** 9)
            interval = monitoring_v3.TimeInterval({'end_time': {'seconds': seconds, 'nanos': nanos}})
            point = monitoring_v3.Point({'interval': interval, 'value': {'double_value': value}})
            series.points = [point]
            
            self.client.create_time_series(name=self.project_name, time_series=[series])
            logger.info(f'Metric written: {metric_type} = {value}')
        except Exception as e:
            logger.error(f'Failed to write metric: {e}')
    
    def log_prediction(self, location, latency, confidence):
        self.write_metric('av_optimizer/prediction_count', 1, {'location': location})
        self.write_metric('av_optimizer/latency_ms', latency)
        self.write_metric('av_optimizer/confidence', confidence)
