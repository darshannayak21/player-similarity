import google.generativeai as genai
import re

class FootballChatbot:
    def __init__(self, api_key, player_data):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-pro')
        self.player_data = player_data
        
    def parse_query(self, user_input):
        """Parse user query and extract intent and entities"""
        user_input = user_input.lower()
        
        # Extract player names (simple approach)
        player_names = self.player_data['player_name'].str.lower().tolist()
        mentioned_players = [name for name in player_names if name in user_input]
        
        # Intent detection
        if any(word in user_input for word in ['similar', 'like', 'comparable']):
            return 'similarity', mentioned_players
        elif any(word in user_input for word in ['heatmap', 'heat map', 'passes']):
            return 'heatmap', mentioned_players
        elif any(word in user_input for word in ['compare', 'vs', 'versus']):
            return 'compare', mentioned_players
        elif any(word in user_input for word in ['minutes', 'played', 'time']):
            return 'minutes', mentioned_players
        elif any(word in user_input for word in ['u20', 'young', 'wonderkid']):
            return 'u20', []
        elif any(word in user_input for word in ['xg', 'goals', 'shooting']):
            return 'xg', mentioned_players
        else:
            return 'general', mentioned_players
    
    def get_player_stats(self, player_name):
        """Get basic stats for a player"""
        player_data = self.player_data[
            self.player_data['player_name'].str.lower() == player_name.lower()
        ]
        
        if player_data.empty:
            return f"Player '{player_name}' not found in the dataset."
        
        player = player_data.iloc[0]
        return {
            'name': player['player_name'],
            'team': player['team'],
            'minutes': player['minutes'],
            'passes_per90': round(player['passes_per90'], 1),
            'xG_per90': round(player['xG_per90'], 2),
            'xA_per90': round(player['xA_per90'], 2),
            'pass_completion': round(player['pass_completion_pct'], 1)
        }
    
    def generate_response(self, user_query):
        """Generate response using Gemini API with context"""
        intent, players = self.parse_query(user_query)
        
        # Get player stats if players mentioned
        player_stats = []
        for player in players[:3]:  # Limit to 3 players
            stats = self.get_player_stats(player)
            if isinstance(stats, dict):
                player_stats.append(stats)
        
        # Create context for Gemini
        context = f"""
        You are a football analytics assistant. The user asked: "{user_query}"
        
        Available player statistics: {player_stats if player_stats else 'No specific players mentioned'}
        
        Intent detected: {intent}
        
        Please provide a helpful response about football analytics. Keep it concise and informative.
        If specific stats are provided, use them in your response.
        """
        
        try:
            response = self.model.generate_content(context)
            return response.text
        except Exception as e:
            return f"Sorry, I couldn't process your request: {str(e)}"
