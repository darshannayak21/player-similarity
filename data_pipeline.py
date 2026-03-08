import pandas as pd
from statsbombpy import sb
import os
import pickle

class DataPipeline:
    def __init__(self, cache_dir="assets"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def get_competitions(self):
        """Get available competitions"""
        cache_file = f"{self.cache_dir}/competitions.pkl"
        if os.path.exists(cache_file):
            return pickle.load(open(cache_file, 'rb'))
        
        comps = sb.competitions()
        pickle.dump(comps, open(cache_file, 'wb'))
        return comps
    
    def get_matches(self, competition_id, season_id):
        """Get matches for a competition/season"""
        cache_file = f"{self.cache_dir}/matches_{competition_id}_{season_id}.pkl"
        if os.path.exists(cache_file):
            return pickle.load(open(cache_file, 'rb'))
        
        matches = sb.matches(competition_id=competition_id, season_id=season_id)
        pickle.dump(matches, open(cache_file, 'wb'))
        return matches
    
    def get_events(self, match_id):
        """Get events for a match"""
        cache_file = f"{self.cache_dir}/events_{match_id}.pkl"
        if os.path.exists(cache_file):
            return pickle.load(open(cache_file, 'rb'))
        
        events = sb.events(match_id=match_id)
        pickle.dump(events, open(cache_file, 'wb'))
        return events
    
    def get_lineups(self, match_id):
        """Get lineups for a match"""
        cache_file = f"{self.cache_dir}/lineups_{match_id}.pkl"
        if os.path.exists(cache_file):
            return pickle.load(open(cache_file, 'rb'))
        
        lineups = sb.lineups(match_id=match_id)
        pickle.dump(lineups, open(cache_file, 'wb'))
        return lineups
    
    def build_player_table(self, competition_id, season_id):
        """Build comprehensive player stats table"""
        cache_file = f"{self.cache_dir}/player_stats_{competition_id}_{season_id}.pkl"
        if os.path.exists(cache_file):
            return pickle.load(open(cache_file, 'rb'))
        
        matches = self.get_matches(competition_id, season_id)
        all_player_stats = []
        
        for match_id in matches.match_id:
            try:
                events = self.get_events(match_id)
                lineups = self.get_lineups(match_id)
                
                # Calculate player stats for this match
                match_stats = self._calculate_match_stats(events, lineups, match_id)
                all_player_stats.extend(match_stats)
            except:
                continue
        
        # Aggregate stats by player
        player_df = pd.DataFrame(all_player_stats)
        if player_df.empty:
            return pd.DataFrame()
        
        aggregated = player_df.groupby(['player_id', 'player_name', 'team']).agg({
            'minutes': 'sum',
            'passes': 'sum',
            'passes_completed': 'sum',
            'progressive_passes': 'sum',
            'key_passes': 'sum',
            'shots': 'sum',
            'goals': 'sum',
            'xG': 'sum',
            'xA': 'sum',
            'progressive_carries': 'sum',
            'pressures': 'sum'
        }).reset_index()
        
        # Calculate per90 stats
        aggregated['pass_completion_pct'] = aggregated['passes_completed'] / aggregated['passes'] * 100
        aggregated['passes_per90'] = aggregated['passes'] / aggregated['minutes'] * 90
        aggregated['progressive_passes_per90'] = aggregated['progressive_passes'] / aggregated['minutes'] * 90
        aggregated['key_passes_per90'] = aggregated['key_passes'] / aggregated['minutes'] * 90
        aggregated['xG_per90'] = aggregated['xG'] / aggregated['minutes'] * 90
        aggregated['xA_per90'] = aggregated['xA'] / aggregated['minutes'] * 90
        aggregated['pressures_per90'] = aggregated['pressures'] / aggregated['minutes'] * 90
        
        pickle.dump(aggregated, open(cache_file, 'wb'))
        return aggregated
    
    def _calculate_match_stats(self, events, lineups, match_id):
        """Calculate player stats for a single match"""
        # Calculate minutes played
        minutes_played = self._calculate_minutes_played(events, lineups)
        
        player_stats = []
        for player_id, minutes in minutes_played.items():
            if minutes < 1:  # Skip players with minimal time
                continue
            
            player_events = events[events.player_id == player_id]
            player_name = player_events.player.iloc[0] if not player_events.empty else "Unknown"
            team = player_events.team.iloc[0] if not player_events.empty else "Unknown"
            
            # Calculate various stats
            passes = len(player_events[player_events.type == 'Pass'])
            passes_completed = len(player_events[(player_events.type == 'Pass') & 
                                               (player_events.pass_outcome.isna())])
            
            # Progressive passes (simplified definition)
            prog_passes = len(player_events[(player_events.type == 'Pass') & 
                                          (player_events.pass_end_location.notna())])
            
            key_passes = len(player_events[(player_events.type == 'Pass') & 
                                         (player_events.pass_shot_assist == True)])
            
            shots = len(player_events[player_events.type == 'Shot'])
            goals = len(player_events[(player_events.type == 'Shot') & 
                                    (player_events.shot_outcome == 'Goal')])
            
            xG = player_events[player_events.type == 'Shot']['shot_statsbomb_xg'].sum()
            xA = 0  # Simplified for now
            
            progressive_carries = len(player_events[player_events.type == 'Carry'])
            pressures = len(player_events[player_events.type == 'Pressure'])
            
            player_stats.append({
                'player_id': player_id,
                'player_name': player_name,
                'team': team,
                'minutes': minutes,
                'passes': passes,
                'passes_completed': passes_completed,
                'progressive_passes': prog_passes,
                'key_passes': key_passes,
                'shots': shots,
                'goals': goals,
                'xG': xG,
                'xA': xA,
                'progressive_carries': progressive_carries,
                'pressures': pressures
            })
        
        return player_stats
    
    def _calculate_minutes_played(self, events, lineups):
        """Calculate minutes played for each player"""
        minutes_played = {}
        
        # Get match duration (simplified to 90 minutes)
        match_duration = 90
        
        # Initialize all players with 0 minutes
        for team_lineup in lineups.values():
            for player in team_lineup:
                minutes_played[player['player_id']] = 0
        
        # Track substitutions
        subs = events[events.type == 'Substitution']
        
        # For starting players, assume they played full match unless substituted
        for team_lineup in lineups.values():
            for player in team_lineup:
                player_id = player['player_id']
                
                # Check if player was substituted off
                sub_off = subs[subs.player_id == player_id]
                if not sub_off.empty:
                    minutes_played[player_id] = sub_off.iloc[0]['minute']
                else:
                    # Check if player started (simplified check)
                    player_events = events[events.player_id == player_id]
                    if not player_events.empty:
                        minutes_played[player_id] = match_duration
        
        # Handle substitutions on
        for _, sub in subs.iterrows():
            if 'substitution_replacement' in sub and pd.notna(sub['substitution_replacement']):
                replacement_id = sub['substitution_replacement']['id']
                minutes_remaining = match_duration - sub['minute']
                minutes_played[replacement_id] = minutes_remaining
        
        return minutes_played
