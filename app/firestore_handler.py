from google.cloud import firestore
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FirestoreHandler:
    def __init__(self, use_firestore=False):
        self.use_firestore = use_firestore
        if use_firestore:
            try:
                self.db = firestore.Client()
                logger.info('Firestore client initialized')
            except Exception as e:
                logger.error(f'Firestore initialization failed: {e}')
                self.use_firestore = False
    
    def save_prediction(self, prediction_data):
        if not self.use_firestore:
            return None
        
        try:
            doc_ref = self.db.collection('predictions').document()
            prediction_data['timestamp'] = datetime.now()
            doc_ref.set(prediction_data)
            logger.info(f'Prediction saved: {doc_ref.id}')
            return doc_ref.id
        except Exception as e:
            logger.error(f'Failed to save prediction: {e}')
            return None
    
    def get_recent_predictions(self, limit=100):
        if not self.use_firestore:
            return []
        
        try:
            docs = self.db.collection('predictions').order_by('timestamp', direction=firestore.Query.DESCENDING).limit(limit).stream()
            predictions = [doc.to_dict() for doc in docs]
            return predictions
        except Exception as e:
            logger.error(f'Failed to fetch predictions: {e}')
            return []
    
    def get_statistics(self):
        if not self.use_firestore:
            return {}
        
        try:
            docs = self.db.collection('predictions').stream()
            predictions = [doc.to_dict() for doc in docs]
            
            total = len(predictions)
            edge_count = sum(1 for p in predictions if p.get('predicted_location') == 'Edge')
            cloud_count = total - edge_count
            
            return {
                'total_predictions': total,
                'edge_count': edge_count,
                'cloud_count': cloud_count,
                'edge_percentage': (edge_count / total * 100) if total > 0 else 0,
                'cloud_percentage': (cloud_count / total * 100) if total > 0 else 0
            }
        except Exception as e:
            logger.error(f'Failed to get statistics: {e}')
            return {}
