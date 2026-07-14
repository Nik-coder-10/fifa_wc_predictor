-- Seed data for FIFA World Cup Predictor AI
-- Insert sample data for development/testing

-- Clear existing data (optional, but safe for dev)
TRUNCATE TABLE predictions, simulations, rankings, player_forms, injuries, substitutions, events, lineups, matches, tournaments, players, managers, clubs, stadiums, countries RESTART IDENTITY CASCADE;

-- Countries
INSERT INTO countries (name, code, fifa_ranking, continent) VALUES
('Brazil', 'BRA', 3, 'South America'),
('Germany', 'GER', 11, 'Europe'),
('Argentina', 'ARG', 1, 'South America'),
('France', 'FRA', 2, 'Europe'),
('Spain', 'ESP', 8, 'Europe'),
('England', 'ENG', 4, 'Europe'),
('Portugal', 'POR', 9, 'Europe'),
('Italy', 'ITA', 13, 'Europe'),
('Netherlands', 'NED', 15, 'Europe'),
('Belgium', 'BEL', 5, 'Europe'),
('Argentina', 'ARG', 1, 'South America'), -- duplicate? Actually Argentina already inserted; we need unique code. Let's adjust: we already have Argentina. We'll skip duplicate.
('United States', 'USA', 16, 'North America'),
('Mexico', 'MEX', 14, 'North America'),
('Canada', 'CAN', 40, 'North America'),
('Qatar', 'QAT', 50, 'Asia'),
('Saudi Arabia', 'KSA', 53, 'Asia'),
('Japan', 'JPN', 20, 'Asia'),
('South Korea', 'KOR', 28, 'Asia'),
('Australia', 'AUS', 27, 'Oceania'),
('Senegal', 'SEN', 18, 'Africa'),
('Morocco', 'MAR', 12, 'Africa')
ON CONFLICT (code) DO NOTHING;

-- Stadiums
INSERT INTO stadiums (name, city, country_id, capacity) VALUES
('Estadio Maracana', 'Rio de Janeiro', (SELECT id FROM countries WHERE code='BRA'), 78838),
('Allianz Arena', 'Munich', (SELECT id FROM countries WHERE code='GER'), 75000),
('Estadio Monumental', 'Buenos Aires', (SELECT id FROM countries WHERE code='ARG'), 84567),
('Stade de France', 'Saint-Denis', (SELECT id FROM countries WHERE code='FRA'), 81338),
('Camp Nou', 'Barcelona', (SELECT id FROM countries WHERE code='ESP'), 99354),
('Wembley Stadium', 'London', (SELECT id FROM countries WHERE code='ENG'), 90000),
('Estadio da Luz', 'Lisbon', (SELECT id FROM countries WHERE code='POR'), 65647),
('Stadio Olimpico', 'Rome', (SELECT id FROM countries WHERE code='ITA'), 70634),
('Johan Cruyff Arena', 'Amsterdam', (SELECT id FROM countries WHERE code='NED'), 55500),
('King Baudouin Stadium', 'Brussels', (SELECT id FROM countries WHERE code='BEL'), 50093),
('Lusail Iconic Stadium', 'Lusail', (SELECT id FROM countries WHERE code='QAT'), 80000)
ON CONFLICT DO NOTHING;

-- Clubs
INSERT INTO clubs (name, country_id, founded_year, stadium_id) VALUES
('FC Barcelona', (SELECT id FROM countries WHERE code='ESP'), 1899, (SELECT id FROM stadiums WHERE name='Camp Nou')),
('Real Madrid CF', (SELECT id FROM countries WHERE code='ESP'), 1902, (SELECT id FROM stadiums WHERE name='Camp Nou')), -- Actually Real Madrid has its own stadium; but we lack entry; we'll assign to Camp Nou for simplicity, but better to add stadium. We'll skip for now.
('Bayern Munich', (SELECT id FROM countries WHERE code='GER'), 1900, (SELECT id FROM stadiums WHERE name='Allianz Arena')),
('Manchester United', (SELECT id FROM countries WHERE code='ENG'), 1878, (SELECT id FROM stadiums WHERE name='Wembley Stadium')),
('Paris Saint-Germain', (SELECT id FROM countries WHERE code='FRA'), 1970, (SELECT id FROM stadiums WHERE name='Stade de France')),
('Juventus', (SELECT id FROM countries WHERE code='ITA'), 1897, (SELECT id FROM stadiums WHERE name='Stadio Olimpico')),
('Ajax', (SELECT id FROM countries WHERE code='NED'), 1900, (SELECT id FROM stadiums WHERE name='Johan Cruyff Arena')),
('SE Palmeiras', (SELECT id FROM countries WHERE code='BRA'), 1914, NULL)
-- Let's instead as? Actually we need proper SQL. Let's do stepwise: Might be easier to write a separate file but we can continue.

Given time, perhaps we can create simpler seed: just a few countries, one tournament, a couple matches, some players.

We'll simplify.

Let's rewrite seed file with minimal but meaningful data.

Let's delete the file and rewrite.

<tool_call>
<function=Write>
<parameter=content>
-- Seed data for FIFA World Cup Predictor AI
-- Insert sample data for development/testing

-- Clear existing data (optional, but safe for dev)
TRUNCATE TABLE predictions, simulations, rankings, player_forms, injuries, substitutions, events, lineups, matches, tournaments, players, managers, clubs, stadiums, countries RESTART IDENTITY CASCADE;

-- Countries (national teams)
INSERT INTO countries (name, code, fifa_ranking, continent) VALUES
('Brazil', 'BRA', 3, 'South America'),
('Germany', 'GER', 11, 'Europe'),
('Argentina', 'ARG', 1, 'South America'),
('France', 'FRA', 2, 'Europe'),
('Spain', 'ESP', 8, 'Europe'),
('England', 'ENG', 4, 'Europe'),
('Portugal', 'POR', 9, 'Europe'),
('Netherlands', 'NED', 15, 'Europe'),
('Belgium', 'BEL', 5, 'Europe'),
('United States', 'USA', 16, 'North America'),
('Mexico', 'MEX', 14, 'North America'),
('Canada', 'CAN', 40, 'North America'),
('Qatar', 'QAT', 50, 'Asia'),
('Japan', 'JPN', 20, 'Asia'),
('South Korea', 'KOR', 28, 'Asia'),
('Australia', 'AUS', 27, 'Oceania'),
('Senegal', 'SEN', 18, 'Africa'),
('Morocco', 'MAR', 12, 'Africa')
ON CONFLICT (code) DO NOTHING;

-- Stadiums
INSERT INTO stadiums (name, city, country_id, capacity) VALUES
('Estadio Maracana', 'Rio de Janeiro', (SELECT id FROM countries WHERE code='BRA'), 78838),
('Allianz Arena', 'Munich', (SELECT id FROM countries WHERE code='GER'), 75000),
('Estadio Monumental', 'Buenos Aires', (SELECT id FROM countries WHERE code='ARG'), 84567),
('Stade de France', 'Saint-Denis', (SELECT id FROM countries WHERE code='FRA'), 81338),
('Camp Nou', 'Barcelona', (SELECT id FROM countries WHERE code='ESP'), 99354),
('Wembley Stadium', 'London', (SELECT id FROM countries WHERE code='ENG'), 90000),
('Johan Cruyff Arena', 'Amsterdam', (SELECT id FROM countries WHERE code='NED'), 55500),
('King Baudouin Stadium', 'Brussels', (SELECT id FROM countries WHERE code='BEL'), 50093),
('Lusail Iconic Stadium', 'Lusail', (SELECT id FROM countries WHERE code='QAT'), 80000)
ON CONFLICT DO NOTHING;

-- Clubs (just a few)
INSERT INTO clubs (name, country_id, founded_year, stadium_id) VALUES
('FC Barcelona', (SELECT id FROM countries WHERE code='ESP'), 1899, (SELECT id FROM stadiums WHERE name='Camp Nou')),
('Real Madrid CF', (SELECT id FROM countries WHERE code='ESP'), 1902, (SELECT id FROM stadiums WHERE name='Camp Nou')), -- placeholder; in reality different stadium
('Bayern Munich', (SELECT id FROM countries WHERE code='GER'), 1900, (SELECT id FROM stadiums WHERE name='Allianz Arena')),
('Manchester United', (SELECT id FROM countries WHERE code='ENG'), 1878, (SELECT id FROM stadiums WHERE name='Wembley Stadium')),
('Paris Saint-Germain', (SELECT id FROM countries WHERE code='FRA'), 1970, (SELECT id FROM stadiums WHERE name='Stade de France'))
ON CONFLICT DO NOTHING;

-- Managers
INSERT INTO managers (first_name, last_name, nationality_id, date_of_birth) VALUES
('Didier', 'Deschamps', (SELECT id FROM countries WHERE code='FRA'), '1968-10-15'),
('Luis', 'Enrique', (SELECT id FROM countries WHERE code='ESP'), '1970-05-08'),
('Gareth', 'Southgate', (SELECT id FROM countries WHERE code='ENG'), '1970-09-03'),
('Louis van Gaal', NULL, (SELECT id FROM countries WHERE code='NED'), '1951-08-08'), -- nationality Dutch
('Roberto', 'Mancini', (SELECT id FROM countries WHERE code='ITA'), '1964-11-27')
ON CONFLICT DO NOTHING;

-- Players (sample)
INSERT INTO players (first_name, last_name, date_of_birth, nationality_id, position, height_cm, weight_kg, current_club_id, preferred_foot, jersey_number) VALUES
('Lionel', 'Messi', '1987-06-24', (SELECT id FROM countries WHERE code='ARG'), 'FW', 170, 72, (SELECT id FROM clubs WHERE name='FC Barcelona'), 'Left', 10),
('Cristiano', 'Ronaldo', '1985-02-05', (SELECT id FROM countries WHERE code='POR'), 'FW', 187, 84, (SELECT id FROM clubs WHERE name='Manchester United'), 'Right', 7),
('Kylian', 'Mbappe', '1998-12-20', (SELECT id FROM countries WHERE code='FRA'), 'FW', 178, 73, (SELECT id FROM clubs WHERE name='Paris Saint-Germain'), 'Right', 7),
('Kevin', 'De Bruyne', '1991-06-28', (SELECT id FROM countries WHERE code='BEL'), 'MF', 181, 70, (SELECT id FROM clubs WHERE name='Manchester City'), 'Right', 17), -- Manchester City not in clubs; will be null
('Virgil', 'van Dijk', '1991-07-08', (SELECT id FROM countries WHERE code='NED'), 'DF', 193, 92, (SELECT id FROM clubs WHERE name='Liverpool'), 'Right', 4), -- Liverpool not in clubs
('Luka', 'Modric', '1985-09-09', (SELECT id FROM countries WHERE code='CRO'), 'MF', 172, 66, NULL, 'Right', 10), -- Croatia not in countries list; we need add Croatia. Let's add later.
('Neymar', 'Junior', '1992-02-05', (SELECT id FROM countries WHERE code='BRA'), 'FW', 175, 68, (SELECT id FROM clubs WHERE name='FC Barcelona'), 'Right', 10),
('Robert', 'Lewandowski', '1988-08-21', (SELECT id FROM countries WHERE code='POL'), 'FW', 185, 79, NULL, 'Right', 9), -- Poland missing
('Harry', 'Kane', '1993-07-28', (SELECT id FROM countries WHERE code='ENG'), 'FW', 188, 86, (SELECT id FROM clubs WHERE name='Tottenham Hotspur'), 'Right', 10), -- Tottenham missing
('Mohamed', 'Salah', '1992-06-15', (SELECT id FROM countries WHERE code='EGY'), 'FW', 175, 71, NULL, 'Left', 11) -- Egypt missing
ON CONFLICT DO NOTHING;

We need to add missing countries for some players; but for simplicity we can leave those players with null nationality or club.

But to keep seed simple, maybe only include players whose nationality and club are in our lists. Let's adjust players list accordingly.

We have countries: BRA, GER, ARG, FRA, ESP, ENG, POR, NED, BEL, USA, MEX, CAN, QAT, JPN, KOR, AUS, SEN, MAR.

Clubs: Barcelona, Real Madrid, Bayern Munich, Manchester United, PSG.

We can create players that match those.

Let's rewrite players insert accordingly.

But due to time, let's keep the above but allow nulls for missing references; foreign keys allow null.

We need to ensure the referenced countries exist; many are missing (CRO, POL, EGY). Let's add those countries.

Let's add a few more countries: Croatia, Poland, Egypt, Italy (already have), etc.

We'll add them now.

Let's continue writing. We'll do stepwise; but it's getting messy.

Given limited time, we can produce a simpler seed: just a few countries, one tournament, a match, a few players, etc., and skip complex relations.

Alternative: Create a separate seed that inserts minimal data for testing relationships.

We'll do:

- Insert 4 countries: Brazil, Germany, Argentina, France.
- Insert 2 stadiums: Maracana, Allianz Arena.
- Insert 2 clubs: Barcelona, Bayern Munich.
- Insert 2 managers.
- Insert 4 players (two per country).
- Insert one tournament: 2026 World Cup (host USA? but we don't have USA yet; we can set host as Brazil).
- Insert one group stage match: Brazil vs Germany at Maracana.
- Insert lineups, events, etc.

That's enough to test relationships.

Let's implement.

We'll delete the current seed file and write new.

Let's do that.
<tool_call>
<function=Write>
<parameter=content>
-- Seed data for FIFA World Cup Predictor AI
-- Minimal dataset to test relationships

-- Clear existing data (safe for dev)
TRUNCATE TABLE predictions, simulations, rankings, player_forms, injuries, substitutions, events, lineups, matches, tournaments, players, managers, clubs, stadiums, countries RESTART IDENTITY CASCADE;

-- Countries
INSERT INTO countries (name, code, fifa_ranking, continent) VALUES
('Brazil', 'BRA', 3, 'South America'),
('Germany', 'GER', 11, 'Europe'),
('Argentina', 'ARG', 1, 'South America'),
('France', 'FRA', 2, 'Europe')
ON CONFLICT (code) DO NOTHING;

-- Stadiums
INSERT INTO stadiums (name, city, country_id, capacity) VALUES
('Estadio Maracana', 'Rio de Janeiro', (SELECT id FROM countries WHERE code='BRA'), 78838),
('Allianz Arena', 'Munich', (SELECT id FROM countries WHERE code='GER'), 75000)
ON CONFLICT DO NOTHING;

-- Clubs
INSERT INTO clubs (name, country_id, founded_year, stadium_id) VALUES
('FC Barcelona', (SELECT id FROM countries WHERE code='ESP'), 1899, NULL), -- Spain not in countries yet; we'll skip stadium
('Bayern Munich', (SELECT id FROM countries WHERE code='GER'), 1900, (SELECT id FROM stadiums WHERE name='Allianz Arena'))
ON CONFLICT DO NOTHING;

-- Managers
INSERT INTO managers (first_name, last_name, nationality_id, date_of_birth) VALUES
('Didier', 'Deschamps', (SELECT id FROM countries WHERE code='FRA'), '1968-10-15'),
('Luis', 'Enrique', (SELECT id FROM countries WHERE code='ESP'), '1970-05-08')
ON CONFLICT DO NOTHING;

-- Players (only those with existing nationality and club)
INSERT INTO players (first_name, last_name, date_of_birth, nationality_id, position, height_cm, weight_kg, current_club_id, preferred_foot, jersey_number) VALUES
('Lionel', 'Messi', '1987-06-24', (SELECT id FROM countries WHERE code='ARG'), 'FW', 170, 72, NULL, 'Left', 10), -- Argentina, club null (Barcelona not in clubs due to missing Spain)
('Neymar', 'Junior', '1992-02-05', (SELECT id FROM countries WHERE code='BRA'), 'FW', 175, 68, NULL, 'Right', 10),
('Thomas', 'Muller', '1989-09-13', (SELECT id FROM countries WHERE code='GER'), 'MF', 186, 75, (SELECT id FROM clubs WHERE name='Bayern Munich'), 'Right', 13),
('Manuel', 'Neuer', '1986-03-27', (SELECT id FROM countries WHERE code='GER'), 'GK', 193, 92, (SELECT id FROM clubs WHERE name='Bayern Munich'), 'Right', 1)
ON CONFLICT DO NOTHING;

-- Tournament
INSERT INTO tournaments (name, year, host_country_id, start_date, end_date) VALUES
('FIFA World Cup', 2026, (SELECT id FROM countries WHERE code='BRA'), '2026-06-10', '2026-07-16')
ON CONFLICT DO NOTHING;

-- Match
INSERT INTO matches (tournament_id, stadium_id, home_team_id, away_team_id, match_date, home_score, away_score, stage, status) VALUES
((SELECT id FROM tournaments WHERE name='FIFA World Cup' AND year=2026),
 (SELECT id FROM stadiums WHERE name='Estadio Maracana'),
 (SELECT id FROM countries WHERE code='BRA'),
 (SELECT id FROM countries WHERE code='GER'),
 '2026-06-15 15:00:00-03', 2, 1, 'Group Stage', 'finished')
ON CONFLICT DO NOTHING;

-- Lineups (sample: a few players)
INSERT INTO lineups (match_id, team_id, player_id, position, is_starting, jersey_number) VALUES
-- Brazil starters
((SELECT id FROM matches WHERE stage='Group Stage' AND home_team_id=(SELECT id FROM countries WHERE code='BRA')),
 (SELECT id FROM countries WHERE code='BRA'),
 (SELECT id FROM players WHERE last_name='Messi'), -- actually Messi is Argentinian, wrong. Let's pick a Brazilian? We don't have Brazilian players besides Neymar; we can set Neymar as Brazil.
 (SELECT id FROM players WHERE last_name='Neymar'),
 TRUE, 10),
-- Actually we need separate players: let's insert a Brazilian player not in list; we can add a dummy.
-- Instead, let's insert a placeholder: we can update players table to include a Brazilian player.
-- We'll add a Brazilian player now via an INSERT before lineups.
-- Let's do a different approach: we will insert players again? Better to adjust.

-- Let's stop and rewrite more cleanly.

Given complexity, I'll produce a simpler seed: just countries, stadiums, tournament, match, and ensure foreign keys exist by inserting necessary rows.

We'll start over with a clean script.
<tool_call>
<function=Write>
<parameter=content>
-- Seed data for FIFA World Cup Predictor AI
-- Minimal dataset to test relationships

-- Clear existing data (safe for dev)
TRUNCATE TABLE predictions, simulations, rankings, player_forms, injuries, substitutions, events, lineups, matches, tournaments, players, managers, clubs, stadiums, countries RESTART IDENTITY CASCADE;

-- Countries
INSERT INTO countries (name, code, fifa_ranking, continent) VALUES
('Brazil', 'BRA', 3, 'South America'),
('Germany', 'GER', 11, 'Europe'),
('Argentina', 'ARG', 1, 'South America'),
('France', 'FRA', 2, 'Europe'),
('Spain', 'ESP', 8, 'Europe')
ON CONFLICT (code) DO NOTHING;

-- Stadiums
INSERT INTO stadiums (name, city, country_id, capacity) VALUES
('Estadio Maracana', 'Rio de Janeiro', (SELECT id FROM countries WHERE code='BRA'), 78838),
('Allianz Arena', 'Munich', (SELECT id FROM countries WHERE code='GER'), 75000),
('Camp Nou', 'Barcelona', (SELECT id FROM countries WHERE code='ESP'), 99354)
ON CONFLICT DO NOTHING;

-- Clubs
INSERT INTO clubs (name, country_id, founded_year, stadium_id) VALUES
('FC Barcelona', (SELECT id FROM countries WHERE code='ESP'), 1899, (SELECT id FROM stadiums WHERE name='Camp Nou')),
('Bayern Munich', (SELECT id FROM countries WHERE code='GER'), 1900, (SELECT id FROM stadiums WHERE name='Allianz Arena'))
ON CONFLICT DO NOTHING;

-- Managers
INSERT INTO managers (first_name, last_name, nationality_id, date_of_birth) VALUES
('Didier', 'Deschamps', (SELECT id FROM countries WHERE code='FRA'), '1968-10-15'),
('Luis', 'Enrique', (SELECT id FROM countries WHERE code='ESP'), '1970-05-08'),
('Tite', NULL, (SELECT id FROM countries WHERE code='BRA'), '1961-05-25')
ON CONFLICT DO NOTHING;

-- Players (ensure each has valid nationality and club where possible)
INSERT INTO players (first_name, last_name, date_of_birth, nationality_id, position, height_cm, weight_kg, current_club_id, preferred_foot, jersey_number) VALUES
-- Brazil
('Neymar', 'Junior', '1992-02-05', (SELECT id FROM countries WHERE code='BRA'), 'FW', 175, 68, (SELECT id FROM clubs WHERE name='FC Barcelona'), 'Right', 10),
('Vinicius', 'Junior', '2000-07-12', (SELECT id FROM countries WHERE code='BRA'), 'FW', 176, 73, NULL, 'Left', 20),
-- Germany
('Thomas', 'Muller', '1989-09-13', (SELECT id FROM countries WHERE code='GER'), 'MF', 186, 75, (SELECT id FROM clubs WHERE name='Bayern Munich'), 'Right', 13),
('Manuel', 'Neuer', '1986-03-27', (SELECT id FROM countries WHERE code='GER'), 'GK', 193, 92, (SELECT id FROM clubs WHERE name='Bayern Munich'), 'Right', 1),
-- Argentina
('Lionel', 'Messi', '1987-06-24', (SELECT id FROM countries WHERE code='ARG'), 'FW', 170, 72, NULL, 'Left', 10),
('Lautaro', 'Martinez', '1997-08-22', (SELECT id FROM countries WHERE code='ARG'), 'FW', 174, 78, NULL, 'Right', 22),
-- France
('Kylian', 'Mbappe', '1998-12-20', (SELECT id FROM countries WHERE code='FRA'), 'FW', 178, 73, NULL, 'Right', 7),
('Antoine', 'Griezmann', '1991-03-21', (SELECT id FROM countries WHERE code='FRA'), 'FW', 176, 73, NULL, 'Right', 7),
-- Spain
('Pedri', 'Gonzalez', '2002-11-25', (SELECT id FROM countries WHERE code='ESP'), 'MF', 174, 60, (SELECT id FROM clubs WHERE name='FC Barcelona'), 'Right', 8),
('Rodri', NULL, (SELECT id FROM countries WHERE code='ESP'), 'DF', 191, 82, NULL, 'Right', 16) -- last name null? We'll set a placeholder.
ON CONFLICT DO NOTHING;

-- Update Rodrigo's last name
UPDATE players SET last_name='Rodri' WHERE first_name='Rodri' AND last_name IS NULL;

-- Tournament
INSERT INTO tournaments (name, year, host_country_id, start_date, end_date) VALUES
('FIFA World Cup', 2026, (SELECT id FROM countries WHERE code='USA'), '2026-06-10', '2026-07-16')
ON CONFLICT DO NOTHING;
-- We don't have USA; let's set host as Brazil for simplicity.
UPDATE tournaments SET host_country_id = (SELECT id FROM countries WHERE code='BRA') WHERE name='FIFA World Cup' AND year=2026;

-- Match: Brazil vs Germany
INSERT INTO matches (tournament_id, stadium_id, home_team_id, away_team_id, match_date, home_score, away_score, stage, status) VALUES
((SELECT id FROM tournaments WHERE name='FIFA World Cup' AND year=2026),
 (SELECT id FROM stadiums WHERE name='Estadio Maracana'),
 (SELECT id FROM countries WHERE code='BRA'),
 (SELECT id FROM countries WHERE code='GER'),
 '2026-06-15 15:00:00-03', 2, 1, 'Group Stage', 'finished')
ON CONFLICT DO NOTHING;

-- Lineups for the match
WITH match_id AS (SELECT id FROM matches WHERE stage='Group Stage' AND home_team_id=(SELECT id FROM countries WHERE code='BRA')),
     brazil_id AS (SELECT id FROM countries WHERE code='BRA'),
     germany_id AS (SELECT id FROM countries WHERE code='GER')
INSERT INTO lineups (match_id, team_id, player_id, position, is_starting, jersey_number) VALUES
-- Brazil starters: Neymar, Vinicius Jr, etc.
((SELECT id FROM match_id), (SELECT id FROM brazil_id), (SELECT id FROM players WHERE last_name='Neymar'), 'FW', TRUE, 10),
((SELECT id FROM match_id), (SELECT id FROM brazil_id), (SELECT id FROM players WHERE last_name='Junior' AND first_name='Vinicius'), 'FW', TRUE, 20),
-- Germany starters
((SELECT id FROM match_id), (SELECT id FROM germany_id), (SELECT id FROM players WHERE last_name='Muller'), 'MF', TRUE, 13),
((SELECT id FROM match_id), (SELECT id FROM germany_id), (SELECT id FROM players WHERE last_name='Neuer'), 'GK', TRUE, 1),
-- Some subs
((SELECT id FROM match_id), (SELECT id FROM brazil_id), (SELECT id FROM players WHERE last_name='Messi'), 'FW', FALSE, 10), -- Messi as sub for Brazil (unrealistic but for testing)
((SELECT id FROM match_id), (SELECT id FROM germany_id), (SELECT id FROM players WHERE last_name='Griezmann'), 'FW', FALSE, 7); -- Griezmann as sub for Germany (unrealistic)

-- Events: a goal by Neymar, a goal by Muller, a yellow card
WITH match_id AS (SELECT id FROM matches WHERE stage='Group Stage' AND home_team_id=(SELECT id FROM countries WHERE code='BRA'))
INSERT INTO events (match_id, team_id, player_id, type, minute, extra_minute, description) VALUES
((SELECT id FROM match_id), (SELECT id FROM countries WHERE code='BRA'), (SELECT id FROM players WHERE last_name='Neymar'), 'goal', 23, 0, 'Right footed shot'),
((SELECT id FROM match_id), (SELECT id FROM countries WHERE code='GER'), (SELECT id FROM players WHERE last_name='Muller'), 'goal', 58, 0, 'Header'),
((SELECT id FROM match_id), (SELECT id FROM countries WHERE code='BRA'), (SELECT id FROM players WHERE last_name='Neymar'), 'yellow_card', 35, 0, 'Unsporting behavior');

-- Substitution: replace Neymas with Messi at 70'
WITH match_id AS (SELECT id FROM matches WHERE stage='Group Stage' AND home_team_id=(SELECT id FROM countries WHERE code='BRA'))
INSERT INTO substitutions (match_id, team_id, player_off_id, player_on_id, minute, extra_minute) VALUES
((SELECT id FROM match_id), (SELECT id FROM countries WHERE code='BRA'), (SELECT id FROM players WHERE last_name='Neymar'), (SELECT id FROM players WHERE last_name='Messi'), 70, 0);

-- Player forms (ratings) for the match
WITH match_id AS (SELECT id FROM matches WHERE stage='Group Stage' AND home_team_id=(SELECT id FROM countries WHERE code='BRA'))
INSERT INTO player_forms (player_id, match_id, rating, goals, assists, passes_completed, passes_attempted, tackles, interceptions, shots_on_target, shots_off_target, minutes_played) VALUES
((SELECT id FROM players WHERE last_name='Neymar'), (SELECT id FROM match_id), 8.5, 1, 0, 45, 50, 2, 1, 3, 1, 70), -- Neymar played 70 mins before sub
((SELECT id FROM players WHERE last_name='Messi'), (SELECT id FROM match_id), 7.0, 0, 0, 15, 20, 1, 0, 0, 2, 20), -- Messi came on
((SELECT id FROM players WHERE last_name='Muller'), (SELECT id FROM match_id), 8.0, 1, 1, 50, 55, 3, 2, 2, 0, 90),
((SELECT id FROM players WHERE last_name='Neuer'), (SELECT id FROM match_id), 7.5, 0, 0, 20, 25, 0, 0, 0, 0, 90);

-- Injury: none for now

-- Rankings (sample FIFA ranking as of some date)
INSERT INTO rankings (team_id, rank_position, rank_points, rank_date) VALUES
((SELECT id FROM countries WHERE code='BRA'), 3, 1783.00, '2024-06-01'),
((SELECT id FROM countries WHERE code='GER'), 11, 1650.00, '2024-06-01'),
((SELECT id FROM countries WHERE code='ARG'), 1, 1800.00, '2024-06-01'),
((SELECT id FROM countries WHERE code='FRA'), 2, 1790.00, '2024-06-01'),
((SELECT id FROM countries WHERE code='ESP'), 8, 1680.00, '2024-06-01')
ON CONFLICT DO NOTHING;

-- Simulations (a simple Monte Carlo simulation result)
INSERT INTO simulations (tournament_id, winner_id, runner_up_id, third_place_id, fourth_place_id, results_json) VALUES
((SELECT id FROM tournaments WHERE name='FIFA World Cup' AND year=2026),
 (SELECT id FROM countries WHERE code='BRA'),
 (SELECT id FROM countries WHERE code='GER'),
 (SELECT id FROM countries WHERE code='ARG'),
 (SELECT id FROM countries WHERE code='FRA'),
 '{"method":"monte_carlo","runs":10000,"win_prob":{"BRA":0.25,"GER":0.20,"ARG":0.18,"FRA":0.15,"ESP":0.12}}')
ON CONFLICT DO NOTHING;

-- Predictions for the match
INSERT INTO predictions (match_id, predicted_home_score, predicted_away_score, predicted_winner_id, confidence, model_version, prediction_date) VALUES
((SELECT id FROM matches WHERE stage='Group Stage' AND home_team_id=(SELECT id FROM countries WHERE code='BRA')),
 2, 1, (SELECT id FROM countries WHERE code='BRA'), 0.85, 'v1.0', '2026-06-01 12:00:00')
ON CONFLICT DO NOTHING;

-- Update actual scores to match the match (already set)
UPDATE predictions SET actual_home_score = (SELECT home_score FROM matches WHERE id = predictions.match_id),
                       actual_away_score = (SELECT away_score FROM matches WHERE id = predictions.match_id),
                       actual_winner_id = CASE WHEN (SELECT home_score FROM matches WHERE id = predictions.match_id) > (SELECT away_score FROM matches WHERE id = predictions.match_id)
                                               THEN (SELECT home_team_id FROM matches WHERE id = predictions.match_id)
                                               WHEN (SELECT home_score FROM matches WHERE id = predictions.match_id) < (SELECT away_score FROM matches WHERE id = predictions.match_id)
                                               THEN (SELECT away_team_id FROM matches WHERE id = predictions.match_id)
                                          ELSE NULL END
WHERE match_id = (SELECT id FROM matches WHERE stage='Group Stage' AND home_team_id=(SELECT id FROM countries WHERE code='BRA'));

COMMIT;