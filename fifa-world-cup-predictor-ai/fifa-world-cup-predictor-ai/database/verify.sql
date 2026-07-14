-- Verification script for FIFA World Cup Predictor AI schema
-- Run this against the database to ensure schema and seed data are correct.

\echo '=== Schema Verification ==='

-- Check tables exist
\dt

\echo '=== Row Counts ==='
SELECT 'countries' AS table_name, COUNT(*) AS cnt FROM countries UNION ALL
SELECT 'stadiums', COUNT(*) FROM stadiums UNION ALL
SELECT 'clubs', COUNT(*) FROM clubs UNION ALL
SELECT 'managers', COUNT(*) FROM managers UNION ALL
SELECT 'players', COUNT(*) FROM players UNION ALL
SELECT 'tournaments', COUNT(*) FROM tournaments UNION ALL
SELECT 'matches', COUNT(*) FROM matches UNION ALL
SELECT 'lineups', COUNT(*) FROM lineups UNION ALL
SELECT 'events', COUNT(*) FROM events UNION ALL
SELECT 'substitutions', COUNT(*) FROM substitutions UNION ALL
SELECT 'injuries', COUNT(*) FROM injuries UNION ALL
SELECT 'player_forms', COUNT(*) FROM player_forms UNION ALL
SELECT 'rankings', COUNT(*) FROM rankings UNION ALL
SELECT 'simulations', COUNT(*) FROM simulations UNION ALL
SELECT 'predictions', COUNT(*) FROM predictions;

\echo '=== Foreign Key Checks ==='

-- Check a few foreign key relationships
\echo 'Countries -> Stadiums'
SELECT COUNT(*) AS stadiums_with_country FROM stadiums WHERE country_id IS NOT NULL;

\echo 'Countries -> Clubs'
SELECT COUNT(*) AS clubs_with_country FROM clubs WHERE country_id IS NOT NULL;

\echo 'Countries -> Players'
SELECT COUNT(*) AS players_with_nationality FROM players WHERE nationality_id IS NOT NULL;

\echo 'Clubs -> Players'
SELECT COUNT(*) AS players_with_club FROM players WHERE current_club_id IS NOT NULL;

\echo 'Countries -> Matches (home/away)'
SELECT COUNT(*) AS matches_with_teams FROM matches WHERE home_team_id IS NOT NULL AND away_team_id IS NOT NULL;

\echo 'Stadiums -> Matches'
SELECT COUNT(*) AS matches_with_stadium FROM matches WHERE stadium_id IS NOT NULL;

\echo 'Tournaments -> Matches'
SELECT COUNT(*) AS matches_with_tournament FROM matches WHERE tournament_id IS NOT NULL;

\echo 'Matches -> Lineups'
SELECT COUNT(*) AS lineups_with_match FROM lineups WHERE match_id IS NOT NULL;

\echo 'Matches -> Events'
SELECT COUNT(*) AS events_with_match FROM events WHERE match_id IS NOT NULL;

\echo 'Matches -> Predictions'
SELECT COUNT(*) AS predictions_with_match FROM predictions WHERE match_id IS NOT NULL;

\echo 'Players -> Events'
SELECT COUNT(*) AS events_with_player FROM events WHERE player_id IS NOT NULL;

\echo 'Players -> Lineups'
SELECT COUNT(*) AS lineups_with_player FROM lineups WHERE player_id IS NOT NULL;

\echo 'Players -> Player_Forms'
SELECT COUNT(*) AS player_forms_with_player FROM player_forms WHERE player_id IS NOT NULL;

\echo 'Countries -> Predictions (predicted winner)'
SELECT COUNT(*) AS predictions_with_winner FROM predictions WHERE predicted_winner_id IS NOT NULL;

\echo '=== Sample Data Check ==='
SELECT 'Tournament' AS entity, name, year FROM tournaments;
SELECT 'Match' AS entity, m.id, t.name AS tournament, h.name AS home_team, a.name AS away_team, m.match_date
FROM matches m
JOIN tournaments t ON m.tournament_id = t.id
JOIN countries h ON m.home_team_id = h.id
JOIN countries a ON m.away_team_id = a.id
LIMIT 5;

\echo '=== Indexes ==='
SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' ORDER BY tablename, indexname;

\echo 'Verification complete.'