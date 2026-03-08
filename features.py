import pandas as pd
import numpy as np

class FeatureCalculator:
    def __init__(self, player_data):
        self.player_data = player_data
    
    def calculate_creation_index(self):
        """Creation index for midfielders"""
        self.player_data['creation_index'] = (
            0.5 * self.player_data['xA_per90'] + 
            0.3 * self.player_data['key_passes_per90'] + 
            0.2 * self.player_data['progressive_passes_per90']
        )
        return self.player_data['creation_index']
    
    def calculate_progression_index(self):
        """Ball progression index"""
        self.player_data['progression_index'] = (
            0.6 * self.player_data['progressive_passes_per90'] + 
            0.4 * self.player_data['progressive_carries'] / self.player_data['minutes'] * 90
        )
        return self.player_data['progression_index']
    
    def get_feature_vector(self, player_id):
        """Get standardized feature vector for similarity analysis"""
        features = [
            'progressive_passes_per90', 'key_passes_per90', 'xA_per90',
            'pass_completion_pct', 'pressures_per90', 'xG_per90'
        ]
        
        player_row = self.player_data[self.player_data.player_id == player_id]
        if player_row.empty:
            return None
        
        return player_row[features].values[0]
    
    def get_u20_candidates(self, min_minutes=300):
        """Get potential U20 candidates based on performance"""
        # Filter by minimum minutes
        candidates = self.player_data[self.player_data.minutes >= min_minutes].copy()
        
        # Calculate composite score (high performance, relatively low minutes)
        candidates['composite_score'] = (
            candidates['creation_index'] + 
            candidates['xG_per90'] * 2 -
            np.log(candidates['minutes'] + 1) * 0.1  # Slight penalty for high minutes
        )
        
        return candidates.nlargest(10, 'composite_score')
