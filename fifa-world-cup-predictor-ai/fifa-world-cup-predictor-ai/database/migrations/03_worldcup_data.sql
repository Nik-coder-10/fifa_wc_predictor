-- World Cup detailed data tables
-- Adds tables for formations, penalties, extended match events, player ratings

DROP TABLE IF EXISTS training_data CASCADE;
DROP TABLE IF EXISTS player_ratings CASCADE;
DROP TABLE IF EXISTS penalties CASCADE;
DROP TABLE IF EXISTS formations CASCADE;
DROP TABLE IF EXISTS worldcup_matches_detail CASCADE;

-- Match detail with formations
CREATE TABLE worldcup_matches_detail (
    id SERIAL PRIMARY KEY,
    match_id INTEGER REFERENCES matches(id) ON DELETE CASCADE,
    tournament_year INTEGER NOT NULL,
    stage VARCHAR(50) NOT NULL,
    home_formation VARCHAR(10),
    away_formation VARCHAR(10),
    home_possession DECIMAL(5,2),
    away_possession DECIMAL(5,2),
    total_goals INTEGER DEFAULT 0,
    total_cards INTEGER DEFAULT 0,
    total_subs INTEGER DEFAULT 0,
    extra_time BOOLEAN DEFAULT FALSE,
    penalty_shootout BOOLEAN DEFAULT FALSE,
    home_penalty_score INTEGER,
    away_penalty_score INTEGER,
    attendance INTEGER,
    referee VARCHAR(100),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Formations per team per match
CREATE TABLE formations (
    id SERIAL PRIMARY KEY,
    match_id INTEGER REFERENCES matches(id) ON DELETE CASCADE,
    team_id INTEGER REFERENCES countries(id) ON DELETE CASCADE,
    formation VARCHAR(10) NOT NULL, -- e.g. 4-3-3, 4-4-2, 3-5-2
    tactic VARCHAR(50), -- e.g. Possession, Counter-attack, High Press
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Penalties (during match and shootouts)
CREATE TABLE penalties (
    id SERIAL PRIMARY KEY,
    match_id INTEGER REFERENCES matches(id) ON DELETE CASCADE,
    team_id INTEGER REFERENCES countries(id) ON DELETE CASCADE,
    player_id INTEGER REFERENCES players(id) ON DELETE SET NULL,
    minute INTEGER,
    is_shootout BOOLEAN DEFAULT FALSE,
    shootout_round INTEGER,
    scored BOOLEAN NOT NULL,
    goal_type VARCHAR(20), -- 'normal_play_penalty', 'shootout'
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Player ratings per match
CREATE TABLE player_ratings (
    id SERIAL PRIMARY KEY,
    match_id INTEGER REFERENCES matches(id) ON DELETE CASCADE,
    player_id INTEGER REFERENCES players(id) ON DELETE CASCADE,
    team_id INTEGER REFERENCES countries(id) ON DELETE CASCADE,
    rating DECIMAL(4,2),
    goals INTEGER DEFAULT 0,
    assists INTEGER DEFAULT 0,
    shots INTEGER DEFAULT 0,
    shots_on_target INTEGER DEFAULT 0,
    passes_completed INTEGER DEFAULT 0,
    passes_attempted INTEGER DEFAULT 0,
    tackles INTEGER DEFAULT 0,
    interceptions INTEGER DEFAULT 0,
    fouls_committed INTEGER DEFAULT 0,
    fouls_suffered INTEGER DEFAULT 0,
    yellow_card BOOLEAN DEFAULT FALSE,
    red_card BOOLEAN DEFAULT FALSE,
    minutes_played INTEGER DEFAULT 0,
    position VARCHAR(10),
    jersey_number INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(match_id, player_id)
);

-- Training datasets (ML-ready feature matrices)
CREATE TABLE training_data (
    id SERIAL PRIMARY KEY,
    dataset_name VARCHAR(100) NOT NULL,
    feature_set VARCHAR(50) NOT NULL, -- 'match_outcome', 'player_performance', 'tournament_prediction'
    tournament_year INTEGER,
    match_id INTEGER REFERENCES matches(id) ON DELETE SET NULL,
    features_json JSONB NOT NULL,
    label_json JSONB NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexes
CREATE INDEX idx_wc_detail_match ON worldcup_matches_detail(match_id);
CREATE INDEX idx_wc_detail_year ON worldcup_matches_detail(tournament_year);
CREATE INDEX idx_formations_match ON formations(match_id);
CREATE INDEX idx_formations_team ON formations(team_id);
CREATE INDEX idx_penalties_match ON penalties(match_id);
CREATE INDEX idx_penalties_shootout ON penalties(is_shootout);
CREATE INDEX idx_player_ratings_match ON player_ratings(match_id);
CREATE INDEX idx_player_ratings_player ON player_ratings(player_id);
CREATE INDEX idx_training_data_name ON training_data(dataset_name);
CREATE INDEX idx_training_data_feature ON training_data(feature_set);

COMMENT ON TABLE worldcup_matches_detail IS 'Extended match details including formations, possession, shootouts';
COMMENT ON TABLE formations IS 'Team formations per match';
COMMENT ON TABLE penalties IS 'Penalty events including shootouts';
COMMENT ON TABLE player_ratings IS 'Per-match player ratings and detailed stats';
COMMENT ON TABLE training_data IS 'ML-ready training datasets with feature/label pairs';
