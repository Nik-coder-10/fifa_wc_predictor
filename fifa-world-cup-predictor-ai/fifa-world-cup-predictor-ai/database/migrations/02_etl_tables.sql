-- ETL Pipeline Tables for FIFA World Cup Predictor AI
-- Adds tables for transfers, contracts, market values, youth players, team stats

-- Drop if exists (safe for dev re-runs)
DROP TABLE IF EXISTS youth_players CASCADE;
DROP TABLE IF EXISTS market_values CASCADE;
DROP TABLE IF EXISTS contracts CASCADE;
DROP TABLE IF EXISTS transfers CASCADE;
DROP TABLE IF EXISTS team_stats CASCADE;

-- Team Stats (aggregated per match per team)
CREATE TABLE team_stats (
    id SERIAL PRIMARY KEY,
    match_id INTEGER REFERENCES matches(id) ON DELETE CASCADE,
    team_id INTEGER REFERENCES countries(id) ON DELETE CASCADE,
    possession DECIMAL(5,2),
    shots INTEGER DEFAULT 0,
    shots_on_target INTEGER DEFAULT 0,
    passes INTEGER DEFAULT 0,
    pass_accuracy DECIMAL(5,2),
    fouls INTEGER DEFAULT 0,
    corners INTEGER DEFAULT 0,
    offsides INTEGER DEFAULT 0,
    xg DECIMAL(5,2),
    xg_assist DECIMAL(5,2),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(match_id, team_id)
);

-- Transfers
CREATE TABLE transfers (
    id SERIAL PRIMARY KEY,
    player_id INTEGER REFERENCES players(id) ON DELETE CASCADE,
    club_from_id INTEGER REFERENCES clubs(id) ON DELETE SET NULL,
    club_to_id INTEGER REFERENCES clubs(id) ON DELETE SET NULL,
    transfer_date DATE NOT NULL,
    transfer_fee_eur NUMERIC(14,2),
    transfer_type VARCHAR(30), -- 'permanent', 'loan', 'free_transfer', 'youth_promotion'
    contract_start DATE,
    contract_end DATE,
    wage_eur_per_year NUMERIC(12,2),
    source VARCHAR(50) DEFAULT 'transfermarkt',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Contracts
CREATE TABLE contracts (
    id SERIAL PRIMARY KEY,
    player_id INTEGER REFERENCES players(id) ON DELETE CASCADE,
    club_id INTEGER REFERENCES clubs(id) ON DELETE CASCADE,
    start_date DATE NOT NULL,
    end_date DATE,
    wage_eur_per_year NUMERIC(12,2),
    release_clause_eur NUMERIC(14,2),
    bonus_eur NUMERIC(12,2),
    source VARCHAR(50) DEFAULT 'transfermarkt',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(player_id, club_id, start_date)
);

-- Market Values (snapshots over time)
CREATE TABLE market_values (
    id SERIAL PRIMARY KEY,
    player_id INTEGER REFERENCES players(id) ON DELETE CASCADE,
    snapshot_date DATE NOT NULL,
    value_eur NUMERIC(14,2) NOT NULL,
    source VARCHAR(50) DEFAULT 'transfermarkt',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(player_id, snapshot_date)
);

-- Youth Players (academy / U-23 tracking)
CREATE TABLE youth_players (
    id SERIAL PRIMARY KEY,
    player_id INTEGER REFERENCES players(id) ON DELETE CASCADE,
    club_id INTEGER REFERENCES clubs(id) ON DELETE CASCADE,
    age INTEGER,
    position VARCHAR(20),
    potential_rating INTEGER CHECK (potential_rating >= 0 AND potential_rating <= 100),
    source VARCHAR(50),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(player_id, club_id)
);

-- Indexes
CREATE INDEX idx_team_stats_match ON team_stats(match_id);
CREATE INDEX idx_team_stats_team ON team_stats(team_id);
CREATE INDEX idx_transfers_player ON transfers(player_id);
CREATE INDEX idx_transfers_date ON transfers(transfer_date);
CREATE INDEX idx_contracts_player ON contracts(player_id);
CREATE INDEX idx_contracts_club ON contracts(club_id);
CREATE INDEX idx_market_values_player ON market_values(player_id);
CREATE INDEX idx_market_values_date ON market_values(snapshot_date);
CREATE INDEX idx_youth_players_club ON youth_players(club_id);

COMMENT ON TABLE team_stats IS 'Aggregated team statistics per match';
COMMENT ON TABLE transfers IS 'Player transfer events with fees';
COMMENT ON TABLE contracts IS 'Player contract details with wages';
COMMENT ON TABLE market_values IS 'Player market value snapshots over time';
COMMENT ON TABLE youth_players IS 'Youth academy and U-23 players with potential ratings';
