import matplotlib.pyplot as plt
import numpy as np
from mplsoccer import Pitch
import plotly.graph_objects as go
import plotly.express as px
import networkx as nx
import pandas as pd

class Visualizer:
    def __init__(self, data_pipeline):
        self.data_pipeline = data_pipeline
    
    def plot_pass_heatmap(self, player_name, competition_id, season_id):
        """Create pass heatmap for a player"""
        matches = self.data_pipeline.get_matches(competition_id, season_id)
        
        all_passes = []
        for match_id in matches.match_id[:5]:  # Limit to first 5 matches for demo
            try:
                events = self.data_pipeline.get_events(match_id)
                player_passes = events[(events.player == player_name) & 
                                     (events.type == 'Pass')]
                
                for _, pass_event in player_passes.iterrows():
                    if pd.notna(pass_event.location):
                        all_passes.append(pass_event.location)
            except:
                continue
        
        if not all_passes:
            return None
        
        # Create pitch
        pitch = Pitch(pitch_color='grass', line_color='white', linewidth=2)
        fig, ax = pitch.draw(figsize=(12, 8))
        
        # Extract coordinates
        x_coords = [pos[0] for pos in all_passes]
        y_coords = [pos[1] for pos in all_passes]
        
        # Create heatmap
        pitch.kdeplot(x_coords, y_coords, ax=ax, shade=True, cmap='Reds', alpha=0.7)
        
        plt.title(f'{player_name} - Pass Heatmap', fontsize=16, pad=20)
        return fig
    
    def plot_pass_network(self, match_id, team_name):
        """Create pass network for a team in a match"""
        try:
            events = self.data_pipeline.get_events(match_id)
            team_events = events[events.team == team_name]
            passes = team_events[team_events.type == 'Pass']
            
            # Calculate average positions
            avg_positions = {}
            for player in passes.player.unique():
                player_passes = passes[passes.player == player]
                if not player_passes.empty:
                    avg_x = np.mean([pos[0] for pos in player_passes.location if pd.notna(pos)])
                    avg_y = np.mean([pos[1] for pos in player_passes.location if pd.notna(pos)])
                    avg_positions[player] = (avg_x, avg_y)
            
            # Count passes between players
            pass_counts = {}
            for _, pass_event in passes.iterrows():
                if pd.notna(pass_event.pass_recipient):
                    passer = pass_event.player
                    receiver = pass_event.pass_recipient
                    
                    if (passer, receiver) in pass_counts:
                        pass_counts[(passer, receiver)] += 1
                    else:
                        pass_counts[(passer, receiver)] = 1
            
            # Create network graph
            pitch = Pitch(pitch_color='grass', line_color='white', linewidth=2)
            fig, ax = pitch.draw(figsize=(12, 8))
            
            # Draw nodes (players)
            for player, (x, y) in avg_positions.items():
                ax.scatter(x, y, s=300, c='red', alpha=0.8, zorder=5)
                ax.text(x, y-3, player.split()[-1], ha='center', va='top', 
                       fontsize=8, fontweight='bold', color='white')
            
            # Draw edges (passes)
            for (passer, receiver), count in pass_counts.items():
                if passer in avg_positions and receiver in avg_positions and count > 3:
                    x1, y1 = avg_positions[passer]
                    x2, y2 = avg_positions[receiver]
                    
                    ax.plot([x1, x2], [y1, y2], 'white', alpha=0.6, 
                           linewidth=count/5, zorder=1)
            
            plt.title(f'{team_name} - Pass Network', fontsize=16, pad=20)
            return fig
            
        except Exception as e:
            print(f"Error creating pass network: {e}")
            return None
    
    def plot_player_comparison_radar(self, player1_data, player2_data, player1_name, player2_name):
        """Create radar chart comparing two players"""
        categories = ['Passes per90', 'Progressive Passes per90', 'Key Passes per90', 
                     'xG per90', 'xA per90', 'Pass Completion %', 'Pressures per90']
        
        # Normalize values to 0-100 scale
        def normalize_values(values, max_vals):
            return [(v/m)*100 if m > 0 else 0 for v, m in zip(values, max_vals)]
        
        # Get max values for normalization
        all_data = pd.concat([player1_data, player2_data])
        max_vals = [
            all_data['passes_per90'].max(),
            all_data['progressive_passes_per90'].max(),
            all_data['key_passes_per90'].max(),
            all_data['xG_per90'].max(),
            all_data['xA_per90'].max(),
            100,  # Pass completion is already a percentage
            all_data['pressures_per90'].max()
        ]
        
        p1_values = [
            player1_data['passes_per90'].iloc[0],
            player1_data['progressive_passes_per90'].iloc[0],
            player1_data['key_passes_per90'].iloc[0],
            player1_data['xG_per90'].iloc[0],
            player1_data['xA_per90'].iloc[0],
            player1_data['pass_completion_pct'].iloc[0],
            player1_data['pressures_per90'].iloc[0]
        ]
        
        p2_values = [
            player2_data['passes_per90'].iloc[0],
            player2_data['progressive_passes_per90'].iloc[0],
            player2_data['key_passes_per90'].iloc[0],
            player2_data['xG_per90'].iloc[0],
            player2_data['xA_per90'].iloc[0],
            player2_data['pass_completion_pct'].iloc[0],
            player2_data['pressures_per90'].iloc[0]
        ]
        
        p1_norm = normalize_values(p1_values, max_vals)
        p2_norm = normalize_values(p2_values, max_vals)
        
        # Create radar chart
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=p1_norm + [p1_norm[0]],  # Close the radar
            theta=categories + [categories[0]],
            fill='toself',
            name=player1_name,
            line_color='blue'
        ))
        
        fig.add_trace(go.Scatterpolar(
            r=p2_norm + [p2_norm[0]],
            theta=categories + [categories[0]],
            fill='toself',
            name=player2_name,
            line_color='red'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )),
            showlegend=True,
            title=f"Player Comparison: {player1_name} vs {player2_name}"
        )
        
        return fig
    
    def plot_shot_map(self, player_name, competition_id, season_id):
        """Create shot map for a player"""
        matches = self.data_pipeline.get_matches(competition_id, season_id)
        
        all_shots = []
        for match_id in matches.match_id[:10]:  # Limit for demo
            try:
                events = self.data_pipeline.get_events(match_id)
                player_shots = events[(events.player == player_name) & 
                                    (events.type == 'Shot')]
                
                for _, shot in player_shots.iterrows():
                    if pd.notna(shot.location) and pd.notna(shot.shot_statsbomb_xg):
                        all_shots.append({
                            'x': shot.location[0],
                            'y': shot.location[1],
                            'xG': shot.shot_statsbomb_xg,
                            'goal': shot.shot_outcome == 'Goal'
                        })
            except:
                continue
        
        if not all_shots:
            return None
        
        # Create pitch
        pitch = Pitch(pitch_color='grass', line_color='white', linewidth=2)
        fig, ax = pitch.draw(figsize=(12, 8))
        
        # Plot shots
        for shot in all_shots:
            color = 'red' if shot['goal'] else 'blue'
            size = shot['xG'] * 1000 + 50  # Scale size by xG
            ax.scatter(shot['x'], shot['y'], s=size, c=color, alpha=0.7)
        
        plt.title(f'{player_name} - Shot Map', fontsize=16, pad=20)
        return fig
