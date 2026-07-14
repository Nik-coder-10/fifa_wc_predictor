-- FIFA World Cup Predictor AI Database Schema
-- Drop tables if exists (in reverse dependency order)
DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS simulations;
DROP TABLE IF EXISTS rankings;
DROP TABLE IF EXISTS player_forms;
DROP TABLE IF EXISTS injuries;
DROP TABLE IF EXISTS substitutions;
DROP TABLE IF EXISTS events;
DROP TABLE IF EXISTS lineups;
DROP TABLE IF EXISTS matches;
DROP TABLE IF EXISTS tournaments;
DROP TABLE IF EXISTS players;
DROP TABLE IF EXISTS managers;
DROP TABLE IF EXISTS clubs;
DROP TABLE IF EXISTS stadiums;
DROP TABLE IF EXISTS countries;

-- Countries
CREATE TABLE countries (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    code CHAR(3) UNIQUE NOT NULL, -- FIFA code
    fifa_ranking INTEGER,
    continent VARCHAR(50),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Stadiums
CREATE TABLE stadiums (
    id SERIAL PRIMARY KEY,
    name VARCHAR(150) NOT NULL,
    city VARCHAR(100),
    country_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    capacity INTEGER,
    city_location GEOGRAPHY(Point, 4326), -- optional for future GIS
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Clubs
CREATE TABLE clubs (
    id SERIAL PRIMARY KEY,
    name VARCHAR(150) NOT NULL,
    country_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    founded_year INTEGER,
    stadium_id INTEGER REFERENCES stadiums(id) ON DELETE SET NULL,
    official_website VARCHAR(255),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Managers
CREATE TABLE managers (
    id SERIAL PRIMARY KEY,
    first_name VARCHAR(50) NOT NULL,
    last_name VARCHAR(50) NOT NULL,
    nationality_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    date_of_birth DATE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Players
CREATE TABLE players (
    id SERIAL PRIMARY KEY,
    first_name VARCHAR(50) NOT NULL,
    last_name VARCHAR(50) NOT NULL,
    date_of_birth DATE,
    nationality_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    position VARCHAR(20), -- e.g., GK, DEF, MID, FWD
    height_cm INTEGER,
    weight_kg INTEGER,
    current_club_id INTEGER REFERENCES clubs(id) ON DELETE SET NULL,
    preferred_foot VARCHAR(5), -- 'Left', 'Right', 'Both'
    jersey_number INTEGER,
    international_caps INTEGER,
    international_goals INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Tournaments
CREATE TABLE tournaments (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100) NOT NULL, -- e.g., 'FIFA World Cup'
    year INTEGER NOT NULL,
    host_country_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    start_date DATE,
    end_date DATE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(name, year)
);

-- Matches
CREATE TABLE matches (
    id SERIAL PRIMARY KEY,
    tournament_id INTEGER REFERENCES tournaments(id) ON DELETE CASCADE,
    stadium_id INTEGER REFERENCES stadiums(id) ON DELETE SET NULL,
    home_team_id INTEGER REFERENCES countries(id) ON DELETE SET NULL, -- assuming national teams
    away_team_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    match_date TIMESTAMP WITH TIME ZONE NOT NULL,
    home_score INTEGER,
    away_score INTEGER,
    stage VARCHAR(50), -- e.g., 'Group Stage', 'Round of 16', 'Quarter-Final', etc.
    status VARCHAR(20) DEFAULT 'scheduled', -- scheduled, live, finished, postponed
    referee VARCHAR(100),
    attendance INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Lineups
CREATE TABLE lineups (
    id SERIAL PRIMARY KEY,
    match_id INTEGER REFERENCES matches(id) ON DELETE CASCADE,
    team_id INTEGER REFERENCES countries(id) ON DELETE SET NULL, -- which national team
    player_id INTEGER REFERENCES players(id) ON DELETE SET NULL,
    position VARCHAR(20), -- positional role in this match
    is_starting BOOLEAN NOT NULL DEFAULT TRUE,
    jersey_number INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Events (goals, cards, etc.)
CREATE TABLE events (
    id SERIAL PRIMARY KEY,
    match_id INTEGER REFERENCES matches(id) ON DELETE CASCADE,
    team_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    player_id INTEGER REFERENCES players(id) ON DELETE SET NULL,
    type VARCHAR(20) NOT NULL, -- goal, yellow_card, red_card, penalty, own_goal, etc.
    minute INTEGER NOT NULL,
    extra_minute INTEGER DEFAULT 0, -- added time
    description TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Substitutions
CREATE TABLE substitutions (
    id SERIAL PRIMARY KEY,
    match_id INTEGER REFERENCES matches(id) ON DELETE CASCADE,
    team_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    player_off_id INTEGER REFERENCES players(id) ON DELETE SET NULL,
    player_on_id INTEGER REFERENCES players(id) ON DELETE SET NULL,
    minute INTEGER NOT NULL,
    extra_minute INTEGER DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Injuries
CREATE TABLE injuries (
    id SERIAL PRIMARY KEY,
    match_id INTEGER REFERENCES matches(id) ON DELETE SET NULL,
    player_id INTEGER REFERENCES players(id) ON DELETE SET NULL,
    injury_type VARCHAR(50), -- e.g., 'muscle', 'ligament', 'concussion'
    severity VARCHAR(20), -- 'minor', 'moderate', 'severe'
    minute INTEGER,
    recovery_days INTEGER,
    description TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Player Forms (performance per match)
CREATE TABLE player_forms (
    id SERIAL PRIMARY KEY,
    player_id INTEGER REFERENCES players(id) ON DELETE CASCADE,
    match_id INTEGER REFERENCES matches(id) ON DELETE SET NULL,
    rating DECIMAL(3,2), -- e.g., 7.50
    goals INTEGER DEFAULT 0,
    assists INTEGER DEFAULT 0,
    passes_completed INTEGER,
    passes_attempted INTEGER,
    tackles INTEGER,
    interceptions INTEGER,
    shots_on_target INTEGER,
    shots_off_target INTEGER,
    minutes_played INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Rankings (e.g., FIFA ranking per team per date)
CREATE TABLE rankings (
    id SERIAL PRIMARY KEY,
    team_id INTEGER REFERENCES countries(id) ON DELETE CASCADE,
    rank_position INTEGER NOT NULL,
    rank_points DECIMAL,
    rank_date DATE NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(team_id, rank_date)
);

-- Simulations (Monte Carlo or ML simulations of tournaments)
CREATE TABLE simulations (
    id SERIAL PRIMARY KEY,
    tournament_id INTEGER REFERENCES tournaments(id) ON DELETE SET NULL,
    simulation_date TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    winner_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    runner_up_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    third_place_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    fourth_place_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    results_json JSONB, -- detailed results per match
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Predictions (match predictions from models)
CREATE TABLE predictions (
    id SERIAL PRIMARY KEY,
    match_id INTEGER REFERENCES matches(id) ON DELETE CASCADE,
    predicted_home_score INTEGER,
    predicted_away_score INTEGER,
    predicted_winner_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    predicted_draw BOOLEAN GENERATED ALWAYS AS (predicted_home_score = predicted_away_score) STORED,
    confidence DECIMAL(3,2), -- 0.00 to 1.00
    model_version VARCHAR(50),
    prediction_date TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    actual_home_score INTEGER,
    actual_away_score INTEGER,
    actual_winner_id INTEGER REFERENCES countries(id) ON DELETE SET NULL,
    points_earned INTEGER DEFAULT 0 -- for scoring prediction accuracy
);

-- Indexes for performance
CREATE INDEX idx_matches_date ON matches(match_date);
CREATE INDEX idx_matches_teams ON matches(home_team_id, away_team_id);
CREATE INDEX idx_lineups_match ON lineups(match_id);
CREATE INDEX idx_lineups_player ON lineups(player_id);
CREATE INDEX idx_events_match ON events(match_id);
CREATE INDEX idx_events_player ON events(player_id);
CREATE INDEX idx_events_type ON events(type);
CREATE INDEX idx_substitutions_match ON substitutions(match_id);
CREATE INDEX idx_injuries_player ON injuries(player_id);
CREATE INDEX idx_player_forms_player ON player_forms(player_id);
CREATE INDEX idx_player_forms_match ON player_forms(match_id);
CREATE INDEX idx_rankings_team_date ON rankings(team_id, rank_date);
CREATE INDEX idx_simulations_tournament ON simulations(tournament_id);
CREATE INDEX idx_predictions_match ON predictions(match_id);
CREATE INDEX idx_predictions_winner ON predictions(predicted_winner_id);

-- Updated_at triggers (optional, but we can add later)
-- For simplicity, we omit triggers; application can set updated_at.

COMMENT ON TABLE countries IS 'National teams and countries';
COMMENT TABLE clubs IS 'Football clubs';
COMMENT TABLE stadiums IS 'Stadiums where matches are held';
COMMENT TABLE managers IS 'Team managers/coaches';
COMMENT TABLE players IS 'Players';
COMMENT TABLE tournaments IS 'Tournaments like World Cup, continental championships';
COMMENT TABLE matches IS 'Matches between national teams';
COMMENT TABLE lineups IS 'Starting XI and substitutes for each team in a match';
COMMENT TABLE events IS 'Match events: goals, cards, penalties, etc.';
COMMENT TABLE substitutions IS 'Player substitutions during a match';
COMMENT TABLE injuries IS 'Injuries occurring during matches';
COMMENT TABLE player_forms IS 'Player performance metrics per match';
COMMENT TABLE rankings IS 'Official rankings (e.g., FIFA) over time';
COMMENT TABLE simulations IS 'Monte Carlo or ML simulations of tournament outcomes';
COMMENT TABLE predictions IS 'Match predictions from ML models';