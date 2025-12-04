import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PerformanceAnalyzer:
    def __init__(self, df, predictions, probabilities=None):
        self.df = df.copy()
        self.predictions = predictions
        self.probabilities = probabilities
        self.df['predicted_location'] = ['Edge' if p == 1 else 'Cloud' for p in predictions]
        self.df['optimal_time'] = np.where(predictions == 1, 
                                           self.df['total_edge_time'], 
                                           self.df['total_cloud_time'])
        if probabilities is not None:
            self.df['confidence'] = np.max(probabilities, axis=1)
    
    def calculate_metrics(self):
        edge_count = sum(self.predictions == 1)
        cloud_count = sum(self.predictions == 0)
        
        avg_latency = self.df['optimal_time'].mean()
        cloud_only_latency = self.df['total_cloud_time'].mean()
        edge_only_latency = self.df['total_edge_time'].mean()
        
        latency_reduction = ((cloud_only_latency - avg_latency) / cloud_only_latency * 100)
        
        critical_avg_latency = self.df[self.df['priority'] == 'Critical']['optimal_time'].mean()
        bandwidth_utilization = (self.df['bandwidth_mbps'].mean() / 1000) * 100
        
        # Cost analysis (estimated)
        edge_cost_per_request = 0.0001  # .0001 per request
        cloud_cost_per_request = 0.0003  # .0003 per request
        total_cost = (edge_count * edge_cost_per_request) + (cloud_count * cloud_cost_per_request)
        cloud_only_cost = len(self.predictions) * cloud_cost_per_request
        cost_savings = ((cloud_only_cost - total_cost) / cloud_only_cost * 100)
        
        return {
            'edge_processing_pct': (edge_count / len(self.predictions)) * 100,
            'cloud_processing_pct': (cloud_count / len(self.predictions)) * 100,
            'avg_latency_ms': avg_latency,
            'latency_reduction_pct': latency_reduction,
            'critical_latency_ms': critical_avg_latency,
            'bandwidth_utilization_pct': bandwidth_utilization,
            'total_requests': len(self.predictions),
            'edge_only_latency': edge_only_latency,
            'cloud_only_latency': cloud_only_latency,
            'cost_savings_pct': cost_savings,
            'estimated_cost_usd': total_cost,
            'avg_confidence': self.df['confidence'].mean() if 'confidence' in self.df else 0
        }
    
    def get_priority_distribution(self):
        priority_dist = self.df.groupby(['priority', 'predicted_location']).size().reset_index(name='count')
        return priority_dist
    
    def get_constraint_analysis(self):
        # Analyze why certain decisions were made
        edge_df = self.df[self.df['predicted_location'] == 'Edge']
        cloud_df = self.df[self.df['predicted_location'] == 'Cloud']
        
        return {
            'edge_avg_battery': edge_df['edge_battery_level'].mean(),
            'cloud_avg_battery': cloud_df['edge_battery_level'].mean(),
            'edge_avg_data_size': edge_df['data_size_mb'].mean(),
            'cloud_avg_data_size': cloud_df['data_size_mb'].mean(),
            'edge_avg_bandwidth': edge_df['bandwidth_mbps'].mean(),
            'cloud_avg_bandwidth': cloud_df['bandwidth_mbps'].mean()
        }
