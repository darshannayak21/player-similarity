import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from data_pipeline import DataPipeline
from features import FeatureCalculator
from viz import Visualizer
from similarity import PlayerSimilarity
from chatbot import FootballChatbot
import os

# Page config
st.set_page_config(
    page_title="Football Player Scout",
    page_icon="⚽",
    layout="wide"
)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
    st.session_state.player_data = None

# Initialize components
@st.cache_resource
def load_data():
    pipeline = DataPipeline()
    return pipeline

@st.cache_data
def get_player_data(competition_id, season_id):
    pipeline = load_data()
    return pipeline.build_player_table(competition_id, season_id)

def main():
    st.title("⚽ Football Player Scout")
    st.markdown("Advanced football analytics using StatsBomb data")
    
    # Sidebar for competition selection
    st.sidebar.header("Data Selection")
    
    # Load available competitions
    pipeline = load_data()
    competitions = pipeline.get_competitions()
    
    # Competition selector
    comp_options = [(f"{row.competition_name} - {row.season_name}", 
                    row.competition_id, row.season_id) 
                   for _, row in competitions.iterrows()]
    
    if comp_options:
        selected_comp = st.sidebar.selectbox(
            "Select Competition/Season",
            comp_options,
            format_func=lambda x: x[0]
        )
        
        competition_id = selected_comp[1]
        season_id = selected_comp[2]
        
        # Load player data
        with st.spinner("Loading player data..."):
            player_data = get_player_data(competition_id, season_id)
        
        if not player_data.empty:
            st.session_state.player_data = player_data
            st.session_state.data_loaded = True
            
            # Initialize components
            feature_calc = FeatureCalculator(player_data)
            feature_calc.calculate_creation_index()
            feature_calc.calculate_progression_index()
            
            viz = Visualizer(pipeline)
            similarity = PlayerSimilarity(player_data)
            
            # Main menu
            st.sidebar.header("Analytics Menu")
            menu_option = st.sidebar.selectbox(
                "Choose Analysis",
                [
                    "1. Player Minutes",
                    "2. Pass Heatmap", 
                    "3. Pass Completion",
                    "4. Pass Network",
                    "5. Compare Players",
                    "6. Similar Players",
                    "7. Next Wonderkids",
                    "8. U20 Talents",
                    "9. xG/xA Leaders",
                    "10. Chatbot"
                ]
            )
            
            # Route to different analyses
            if menu_option == "1. Player Minutes":
                show_player_minutes(player_data)
            elif menu_option == "2. Pass Heatmap":
                show_pass_heatmap(viz, player_data, competition_id, season_id)
            elif menu_option == "3. Pass Completion":
                show_pass_completion(player_data)
            elif menu_option == "4. Pass Network":
                show_pass_network(viz, pipeline, competition_id, season_id)
            elif menu_option == "5. Compare Players":
                show_player_comparison(viz, player_data)
            elif menu_option == "6. Similar Players":
                show_similar_players(similarity, player_data)
            elif menu_option == "7. Next Wonderkids":
                show_wonderkids(feature_calc)
            elif menu_option == "8. U20 Talents":
                show_u20_talents(feature_calc)
            elif menu_option == "9. xG/xA Leaders":
                show_xg_xa_leaders(player_data)
            elif menu_option == "10. Chatbot":
                show_chatbot(player_data)
        
        else:
            st.error("No player data available for selected competition/season")
    else:
        st.error("No competitions available")

def show_player_minutes(player_data):
    st.header("1. Player Minutes Analysis")
    
    # Player search
    player_name = st.selectbox(
        "Select Player",
        player_data['player_name'].unique()
    )
    
    if player_name:
        player_info = player_data[player_data['player_name'] == player_name].iloc[0]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Minutes", f"{player_info['minutes']:.0f}")
        with col2:
            st.metric("Matches Equivalent", f"{player_info['minutes']/90:.1f}")
        with col3:
            st.metric("Team", player_info['team'])
        
        # Top minutes table
        st.subheader("Top Players by Minutes")
        top_minutes = player_data.nlargest(10, 'minutes')[
            ['player_name', 'team', 'minutes']
        ]
        st.dataframe(top_minutes)

def show_pass_heatmap(viz, player_data, competition_id, season_id):
    st.header("2. Pass Heatmap")
    
    player_name = st.selectbox(
        "Select Player for Heatmap",
        player_data['player_name'].unique()
    )
    
    if st.button("Generate Heatmap"):
        with st.spinner("Creating heatmap..."):
            fig = viz.plot_pass_heatmap(player_name, competition_id, season_id)
            if fig:
                st.pyplot(fig)
            else:
                st.warning("No pass data available for this player")

def show_pass_completion(player_data):
    st.header("3. Pass Completion Analysis")
    
    # Filter players with minimum passes
    min_passes = st.slider("Minimum Passes", 50, 500, 100)
    filtered_data = player_data[player_data['passes'] >= min_passes]
    
    if not filtered_data.empty:
        # Top completion rates
        st.subheader("Top Pass Completion Rates")
        top_completion = filtered_data.nlargest(10, 'pass_completion_pct')[
            ['player_name', 'team', 'passes', 'pass_completion_pct']
        ]
        st.dataframe(top_completion)
        
        # Scatter plot
        st.subheader("Pass Volume vs Completion Rate")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(filtered_data['passes'], filtered_data['pass_completion_pct'], alpha=0.6)
        ax.set_xlabel('Total Passes')
        ax.set_ylabel('Pass Completion %')
        ax.set_title('Pass Volume vs Completion Rate')
        st.pyplot(fig)

def show_pass_network(viz, pipeline, competition_id, season_id):
    st.header("4. Pass Network")
    
    # Get matches
    matches = pipeline.get_matches(competition_id, season_id)
    
    if not matches.empty:
        match_options = [(f"{row.home_team} vs {row.away_team}", row.match_id, 
                         row.home_team, row.away_team) 
                        for _, row in matches.head(10).iterrows()]
        
        selected_match = st.selectbox(
            "Select Match",
            match_options,
            format_func=lambda x: x[0]
        )
        
        team = st.selectbox("Select Team", [selected_match[2], selected_match[3]])
        
        if st.button("Generate Pass Network"):
            with st.spinner("Creating pass network..."):
                fig = viz.plot_pass_network(selected_match[1], team)
                if fig:
                    st.pyplot(fig)
                else:
                    st.warning("Could not generate pass network")

def show_player_comparison(viz, player_data):
    st.header("5. Player Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        player1 = st.selectbox("Player 1", player_data['player_name'].unique())
    with col2:
        player2 = st.selectbox("Player 2", player_data['player_name'].unique())
    
    if player1 != player2:
        player1_data = player_data[player_data['player_name'] == player1]
        player2_data = player_data[player_data['player_name'] == player2]
        
        # Comparison table
        st.subheader("Statistical Comparison")
        comparison_stats = [
            'minutes', 'passes_per90', 'progressive_passes_per90',
            'key_passes_per90', 'xG_per90', 'xA_per90', 'pass_completion_pct'
        ]
        
        comparison_df = pd.DataFrame({
            'Metric': comparison_stats,
            player1: [player1_data.iloc[0][stat] for stat in comparison_stats],
            player2: [player2_data.iloc[0][stat] for stat in comparison_stats]
        })
        
        st.dataframe(comparison_df)
        
        # Radar chart
        if st.button("Generate Radar Comparison"):
            fig = viz.plot_player_comparison_radar(
                player1_data, player2_data, player1, player2
            )
            st.plotly_chart(fig)

def show_similar_players(similarity, player_data):
    st.header("6. Similar Players")
    
    target_player = st.selectbox(
        "Find players similar to:",
        player_data['player_name'].unique()
    )
    
    k = st.slider("Number of similar players", 1, 10, 3)
    
    if st.button("Find Similar Players"):
        results = similarity.find_similar_players(target_player, k)
        
        if isinstance(results, str):
            st.error(results)
        else:
            st.subheader(f"Players most similar to {target_player}:")
            
            for i, player in enumerate(results, 1):
                with st.container():
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write(f"**{i}. {player['player_name']}**")
                    with col2:
                        st.write(f"Team: {player['team']}")
                    with col3:
                        st.write(f"Similarity: {player['similarity_score']:.3f}")

def show_wonderkids(feature_calc):
    st.header("7. Next Wonderkids")
    
    min_minutes = st.slider("Minimum Minutes", 100, 1000, 300)
    wonderkids = feature_calc.get_u20_candidates(min_minutes)
    
    if not wonderkids.empty:
        st.subheader("Potential Breakout Players")
        display_cols = ['player_name', 'team', 'minutes', 'creation_index', 
                       'xG_per90', 'xA_per90', 'composite_score']
        st.dataframe(wonderkids[display_cols])
    else:
        st.warning("No candidates found with current criteria")

def show_u20_talents(feature_calc):
    st.header("8. U20 Talents")
    st.info("Note: Actual age data not available in StatsBomb Open Data. Showing high-potential players with relatively low minutes.")
    
    show_wonderkids(feature_calc)  # Same logic for demo

def show_xg_xa_leaders(player_data):
    st.header("9. xG/xA Leaders")
    
    tab1, tab2 = st.tabs(["xG Leaders", "xA Leaders"])
    
    with tab1:
        st.subheader("Expected Goals (xG) Leaders")
        xg_leaders = player_data.nlargest(10, 'xG_per90')[
            ['player_name', 'team', 'minutes', 'xG_per90', 'goals']
        ]
        st.dataframe(xg_leaders)
    
    with tab2:
        st.subheader("Expected Assists (xA) Leaders")
        xa_leaders = player_data.nlargest(10, 'xA_per90')[
            ['player_name', 'team', 'minutes', 'xA_per90', 'key_passes_per90']
        ]
        st.dataframe(xa_leaders)

def show_chatbot(player_data):
    st.header("10. Football Analytics Chatbot")
    
    # Gemini API key input
    api_key = st.text_input("Enter your Gemini API Key", type="password")
    
    if api_key:
        if 'chatbot' not in st.session_state:
            st.session_state.chatbot = FootballChatbot(api_key, player_data)
        
        # Chat interface
        if 'messages' not in st.session_state:
            st.session_state.messages = []
        
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask about player stats..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = st.session_state.chatbot.generate_response(prompt)
                    st.write(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
    
    else:
        st.info("Please enter your Gemini API key to use the chatbot feature.")
        st.markdown("Get your API key from: https://makersuite.google.com/app/apikey")

if __name__ == "__main__":
    main()
