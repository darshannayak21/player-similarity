import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

class PlayerSimilarity:
    def __init__(self, player_data):
        self.player_data = player_data
        self.scaler = StandardScaler()
        self.features = [
            'progressive_passes_per90', 'key_passes_per90', 'xA_per90',
            'pass_completion_pct', 'pressures_per90', 'xG_per90'
        ]
        
        # Prepare scaled features
        self._prepare_features()
    
    def _prepare_features(self):
        """Prepare and scale features for similarity analysis"""
        # Fill NaN values
        feature_data = self.player_data[self.features].fillna(0)
        
        # Scale features
        self.scaled_features = self.scaler.fit_transform(feature_data)
        
    def find_similar_players(self, target_player_name, k=3):
        """Find k most similar players to target player"""
        # Find target player
        target_idx = None
        for idx, row in self.player_data.iterrows():
            if row['player_name'] == target_player_name:
                target_idx = idx
                break
        
        if target_idx is None:
            return f"Player '{target_player_name}' not found"
        
        # Get target player's feature vector
        target_vector = self.scaled_features[target_idx].reshape(1, -1)
        
        # Calculate similarities
        similarities = cosine_similarity(target_vector, self.scaled_features)[0]
        
        # Get indices of most similar players (excluding the target player)
        similar_indices = np.argsort(similarities)[::-1][1:k+1]  # Exclude self
        
        # Return results
        results = []
        for idx in similar_indices:
            player_info = self.player_data.iloc[idx]
            results.append({
                'player_name': player_info['player_name'],
                'team': player_info['team'],
                'similarity_score': similarities[idx],
                'minutes': player_info['minutes']
            })
        
        return results
    
    def calculate_pedri_similarity_score(self, target_player_name="Pedri"):
        """Calculate Pedri similarity score for all players"""
        similar_players = self.find_similar_players(target_player_name, k=len(self.player_data))
        
        if isinstance(similar_players, str):  # Error message
            return similar_players
        
        # Add similarity scores to dataframe
        similarity_dict = {player['player_name']: player['similarity_score'] 
                          for player in similar_players}
        
        self.player_data['pedri_similarity'] = self.player_data['player_name'].map(similarity_dict)
        return self.player_data.nlargest(10, 'pedri_similarity')
