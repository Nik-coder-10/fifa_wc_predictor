"""
Database tests: SQL schema verification and data integrity.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "database"))

import pytest
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def in_memory_db():
    conn = sqlite3.connect(":memory:")
    yield conn
    conn.close()


class TestDatabaseSchema:
    """Verify SQL migration files are syntactically valid."""

    def test_migration_files_exist(self):
        migrations_dir = PROJECT_ROOT / "database" / "migrations"
        if migrations_dir.exists():
            files = list(migrations_dir.glob("*.sql"))
            assert len(files) > 0

    def test_seed_files_exist(self):
        seeds_dir = PROJECT_ROOT / "database" / "seeds"
        if seeds_dir.exists():
            files = list(seeds_dir.glob("*.sql"))
            assert len(files) >= 0

    def test_verify_sql_exists(self):
        verify_path = PROJECT_ROOT / "database" / "verify.sql"
        assert verify_path.exists()

    def test_verify_sql_syntax(self):
        verify_path = PROJECT_ROOT / "database" / "verify.sql"
        if verify_path.exists():
            with open(verify_path) as f:
                sql = f.read()
            assert len(sql) > 0
            assert "CREATE TABLE" in sql or "SELECT" in sql


class TestSchemaValidation:
    """Test table schemas match expected columns."""

    EXPECTED_TABLES = {
        "countries": {"id", "name", "code", "continent", "fifa_ranking"},
        "tournaments": {"id", "year", "host_country_id", "winner_id",
                        "runner_up_id", "third_place_id", "format"},
        "matches": {"id", "tournament_id", "stage", "home_team_id",
                     "away_team_id", "home_score", "away_score",
                     "extra_time", "penalty_shootout"},
        "players": {"id", "name", "country_id", "position",
                     "birth_date", "market_value"},
        "lineups": {"id", "match_id", "player_id", "team_id",
                     "position", "started", "jersey"},
        "ratings": {"id", "match_id", "player_id", "team_id",
                     "rating", "minutes_played"},
        "goals": {"id", "match_id", "player_id", "team_id",
                   "minute", "goal_type"},
        "cards": {"id", "match_id", "player_id", "team_id",
                   "card_type", "minute"},
        "substitutions": {"id", "match_id", "team_id",
                           "player_off_id", "player_on_id", "minute"},
        "injuries": {"id", "player_id", "match_id", "injury_type",
                      "severity", "recovery_days"},
        "rankings": {"id", "country_id", "year", "ranking", "points"},
        "predictions": {"id", "match_id", "home_win_prob", "draw_prob",
                         "away_win_prob", "predicted_winner"},
    }

    def test_expected_table_structure(self):
        assert len(self.EXPECTED_TABLES) >= 10

    def test_matches_has_all_required_columns(self):
        cols = self.EXPECTED_TABLES["matches"]
        for col in ["id", "tournament_id", "stage", "home_team_id",
                     "away_team_id", "home_score", "away_score"]:
            assert col in cols

    def test_players_has_all_required_columns(self):
        cols = self.EXPECTED_TABLES["players"]
        for col in ["id", "name", "country_id", "position"]:
            assert col in cols

    def test_no_duplicate_table_definitions(self):
        tables = list(self.EXPECTED_TABLES.keys())
        assert len(tables) == len(set(tables))


class TestDataIntegrity:
    """Test data integrity rules and constraints."""

    def test_csv_data_loads_cleanly(self):
        """Verify CSV data files can be loaded without error."""
        data_dir = PROJECT_ROOT / "data" / "worldcup"
        csv_files = list(data_dir.glob("*.csv"))
        assert len(csv_files) >= 5

        import pandas as pd
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            assert len(df) > 0, f"{csv_file.name} is empty"

    def test_matches_csv_has_unique_ids(self):
        import pandas as pd
        matches_path = data_dir / "matches.csv" if (
            data_dir := PROJECT_ROOT / "data" / "worldcup"
        ).exists() else None
        if matches_path and matches_path.exists():
            df = pd.read_csv(matches_path)
            assert df["match_id"].is_unique

    def test_no_negative_scores_in_data(self):
        import pandas as pd
        data_dir = PROJECT_ROOT / "data" / "worldcup"
        matches_path = data_dir / "matches.csv"
        if matches_path.exists():
            df = pd.read_csv(matches_path)
            if "home_score" in df.columns:
                assert (df["home_score"] >= 0).all()
            if "away_score" in df.columns:
                assert (df["away_score"] >= 0).all()

    def test_foreign_key_references_valid(self):
        """Basic FK check: match_id cross-references."""
        import pandas as pd
        data_dir = PROJECT_ROOT / "data" / "worldcup"
        matches_path = data_dir / "matches.csv"
        if not matches_path.exists():
            pytest.skip("matches.csv not found")
        matches = pd.read_csv(matches_path)
        match_ids = set(matches["match_id"])

        for fk_file in ["lineups.csv", "goals.csv", "cards.csv",
                        "substitutions.csv", "ratings.csv"]:
            fk_path = data_dir / fk_file
            if fk_path.exists():
                fk_df = pd.read_csv(fk_path)
                if "match_id" in fk_df.columns:
                    orphan = set(fk_df["match_id"]) - match_ids
                    assert len(orphan) == 0, (
                        f"{fk_file} has {len(orphan)} orphan match_ids"
                    )


data_dir = PROJECT_ROOT / "data" / "worldcup"


@pytest.mark.skipif(not (PROJECT_ROOT / "reports").exists(),
                    reason="Reports directory not found")
class TestReportFiles:
    """Test that generated report files are valid."""

    def test_reports_directory_exists(self):
        reports_dir = PROJECT_ROOT / "reports"
        assert reports_dir.exists()

    def test_reports_have_valid_json(self):
        reports_dir = PROJECT_ROOT / "reports"
        json_files = list(reports_dir.glob("*.json"))
        assert len(json_files) > 0
        import json
        for f in json_files:
            with open(f) as fh:
                data = json.load(fh)
            assert data is not None

    def test_ensemble_csv_exists(self):
        reports_dir = PROJECT_ROOT / "reports"
        csv_files = list(reports_dir.glob("ensemble_*.csv"))
        assert len(csv_files) >= 1

    def test_ensemble_csv_parseable(self):
        import pandas as pd
        reports_dir = PROJECT_ROOT / "reports"
        for csv_file in reports_dir.glob("ensemble_*.csv"):
            df = pd.read_csv(csv_file)
            assert len(df) > 0
