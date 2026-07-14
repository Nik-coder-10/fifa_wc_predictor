"""
Venue Engine for FIFA World Cup Predictor AI.
Computes per-match venue features:
  home_continent_advantage, temperature, humidity, travel_fatigue,
  altitude, stadium_size, crowd_capacity

Generates venue influence score per match.
Verifies all calculations.
"""
import pandas as pd
import numpy as np
import math
import json
from pathlib import Path
from datetime import datetime

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"

CONTINENTS = {
    "Argentina": "South America", "Australia": "Oceania", "Austria": "Europe",
    "Belgium": "Europe", "Bolivia": "South America", "Brazil": "South America",
    "Bulgaria": "Europe", "Cameroon": "Africa", "Canada": "North America",
    "Chile": "South America", "China": "Asia", "Colombia": "South America",
    "Costa Rica": "North America", "Croatia": "Europe", "Czech Republic": "Europe",
    "Czechoslovakia": "Europe", "Denmark": "Europe", "East Germany": "Europe",
    "Ecuador": "South America", "Egypt": "Africa", "El Salvador": "North America",
    "England": "Europe", "France": "Europe", "Germany": "Europe",
    "West Germany": "Europe", "Ghana": "Africa", "Greece": "Europe",
    "Honduras": "North America", "Hungary": "Europe", "Iceland": "Europe",
    "Iran": "Asia", "Iraq": "Asia", "Israel": "Asia", "Italy": "Europe",
    "Ivory Coast": "Africa", "Jamaica": "North America", "Japan": "Asia",
    "Kuwait": "Asia", "Mexico": "North America", "Morocco": "Africa",
    "Netherlands": "Europe", "New Zealand": "Oceania", "Nigeria": "Africa",
    "North Korea": "Asia", "Northern Ireland": "Europe", "Norway": "Europe",
    "Panama": "North America", "Paraguay": "South America", "Peru": "South America",
    "Poland": "Europe", "Portugal": "Europe", "Qatar": "Asia",
    "Republic of Ireland": "Europe", "Romania": "Europe", "Russia": "Europe",
    "Saudi Arabia": "Asia", "Scotland": "Europe", "Senegal": "Africa",
    "Serbia": "Europe", "Slovakia": "Europe", "Slovenia": "Europe",
    "South Africa": "Africa", "South Korea": "Asia", "Soviet Union": "Europe",
    "Spain": "Europe", "Sweden": "Europe", "Switzerland": "Europe",
    "Togo": "Africa", "Tunisia": "Africa", "Turkey": "Europe",
    "Ukraine": "Europe", "USA": "North America", "Uruguay": "South America",
    "Wales": "Europe", "Yugoslavia": "Europe", "Zaire": "Africa",
    "Cuba": "North America", "Haiti": "North America", "Indonesia": "Asia",
    "Serbia and Montenegro": "Europe", "Netherlands East Indies": "Asia",
}

CONTINENT_HOME = {
    "Europe": "Europe", "Asia": "Asia", "Africa": "Africa",
    "North America": "North America", "South America": "South America",
    "Oceania": "Oceania",
}

# Host continent per tournament year
HOST_CONTINENT = {
    1930: "South America", 1934: "Europe", 1938: "Europe",
    1950: "South America", 1954: "Europe", 1958: "Europe",
    1962: "South America", 1966: "Europe", 1970: "North America",
    1974: "Europe", 1978: "South America", 1982: "Europe",
    1986: "North America", 1990: "Europe", 1994: "North America",
    1998: "Europe", 2002: "Asia", 2006: "Europe",
    2010: "Africa", 2014: "South America", 2018: "Europe", 2022: "Asia",
}

# Approximate centroid coordinates (lat, lon) for travel distance calculation
COUNTRY_COORDS = {
    "Argentina": (-34.6, -58.4), "Australia": (-35.3, 149.1), "Austria": (48.2, 16.4),
    "Belgium": (50.9, 4.5), "Bolivia": (-16.5, -68.1), "Brazil": (-15.8, -47.9),
    "Bulgaria": (42.7, 23.3), "Cameroon": (3.8, 11.5), "Canada": (45.4, -75.7),
    "Chile": (-33.5, -70.7), "China": (39.9, 116.4), "Colombia": (4.7, -74.1),
    "Costa Rica": (9.9, -84.1), "Croatia": (45.8, 16.0), "Czech Republic": (50.1, 14.4),
    "Czechoslovakia": (50.1, 14.4), "Denmark": (55.7, 12.6), "East Germany": (52.5, 13.4),
    "Ecuador": (-0.2, -78.5), "Egypt": (30.0, 31.2), "El Salvador": (13.7, -89.2),
    "England": (51.5, -0.1), "France": (48.9, 2.3), "Germany": (52.5, 13.4),
    "West Germany": (52.5, 13.4), "Ghana": (5.6, -0.2), "Greece": (38.0, 23.7),
    "Honduras": (14.1, -87.2), "Hungary": (47.5, 19.0), "Iceland": (64.1, -21.9),
    "Iran": (35.7, 51.4), "Iraq": (33.3, 44.4), "Israel": (31.8, 35.2),
    "Italy": (41.9, 12.5), "Ivory Coast": (5.3, -4.0), "Jamaica": (18.0, -76.8),
    "Japan": (35.7, 139.7), "Kuwait": (29.3, 47.9), "Mexico": (19.4, -99.1),
    "Morocco": (34.0, -6.8), "Netherlands": (52.4, 4.9), "New Zealand": (-41.3, 174.8),
    "Nigeria": (6.5, 3.4), "North Korea": (39.0, 125.7), "Northern Ireland": (54.6, -5.9),
    "Norway": (59.9, 10.7), "Panama": (9.0, -79.5), "Paraguay": (-25.3, -57.6),
    "Peru": (-12.0, -77.0), "Poland": (52.2, 21.0), "Portugal": (38.7, -9.1),
    "Qatar": (25.3, 51.5), "Republic of Ireland": (53.3, -6.3), "Romania": (44.4, 26.1),
    "Russia": (55.8, 37.6), "Saudi Arabia": (24.7, 46.7), "Scotland": (55.9, -3.2),
    "Senegal": (14.7, -17.5), "Serbia": (44.8, 20.5), "Slovakia": (48.1, 17.1),
    "Slovenia": (46.1, 14.5), "South Africa": (-25.7, 28.2), "South Korea": (37.6, 127.0),
    "Soviet Union": (55.8, 37.6), "Spain": (40.4, -3.7), "Sweden": (59.3, 18.1),
    "Switzerland": (47.0, 7.5), "Togo": (6.1, 1.2), "Tunisia": (36.8, 10.2),
    "Turkey": (39.9, 32.9), "Ukraine": (50.5, 30.5), "USA": (38.9, -77.0),
    "Uruguay": (-34.9, -56.2), "Wales": (51.5, -3.2), "Yugoslavia": (44.8, 20.5),
    "Zaire": (-4.3, 15.3), "Cuba": (23.1, -82.4), "Haiti": (18.5, -72.3),
    "Indonesia": (-6.2, 106.8), "Serbia and Montenegro": (44.8, 20.5),
    "Netherlands East Indies": (-6.2, 106.8),
}

# Stadium data per tournament: list of (name, city, capacity, altitude_m, avg_temp_c, avg_humidity_pct)
TOURNAMENT_STADIUMS = {
    1930: [
        ("Estadio Centenario", "Montevideo", 68349, 43, 22, 65),
        ("Estadio Gran Parque Central", "Montevideo", 20000, 48, 22, 65),
        ("Estadio Pocitos", "Montevideo", 10000, 40, 22, 65),
    ],
    1934: [
        ("Stadio del Partito Nazionale Fascista", "Rome", 47300, 21, 24, 60),
        ("San Siro", "Milan", 55000, 122, 23, 58),
        ("Stadio Comunale", "Florence", 47290, 50, 22, 62),
        ("Stadio Littoriale", "Bologna", 38100, 54, 23, 61),
    ],
    1938: [
        ("Stade Olympique de Colombes", "Paris", 60000, 28, 20, 68),
        ("Parc des Princes", "Paris", 45000, 32, 20, 68),
        ("Stade Velodrome", "Marseille", 35000, 35, 22, 65),
        ("Stade de la Meinau", "Strasbourg", 29000, 140, 19, 72),
    ],
    1950: [
        ("Estadio do Maracanã", "Rio de Janeiro", 200000, 8, 25, 75),
        ("Estadio do Pacaembu", "Sao Paulo", 71000, 760, 22, 70),
        ("Estadio Vila Capanema", "Curitiba", 15000, 934, 18, 78),
        ("Estadio dos Eucaliptos", "Porto Alegre", 20000, 10, 22, 72),
        ("Estadio Ilha do Retiro", "Recife", 25000, 4, 27, 76),
    ],
    1954: [
        ("Wankdorf Stadion", "Bern", 42000, 540, 17, 74),
        ("St. Jakob Stadium", "Basel", 42000, 260, 18, 72),
        ("Stade Olympique de la Pontaise", "Lausanne", 50000, 373, 18, 70),
        ("Stade des Charmilles", "Geneva", 35000, 373, 19, 68),
    ],
    1958: [
        ("Rasunda Stadium", "Stockholm", 50000, 25, 16, 70),
        ("Ullevi Stadium", "Gothenburg", 54000, 12, 15, 72),
        ("Malmo Stadium", "Malmo", 26000, 10, 15, 72),
        ("Olympia Stadium", "Helsingborg", 16000, 10, 15, 74),
    ],
    1962: [
        ("Estadio Nacional", "Santiago", 66800, 570, 15, 65),
        ("Estadio Sausalito", "Vina del Mar", 18000, 2, 16, 72),
        ("Estadio Braden", "Rancagua", 15000, 508, 14, 66),
        ("Estadio Carlos Dittborn", "Arica", 15000, 55, 19, 68),
    ],
    1966: [
        ("Wembley Stadium", "London", 90000, 24, 16, 72),
        ("Old Trafford", "Manchester", 58000, 40, 15, 74),
        ("Hillsborough Stadium", "Sheffield", 42000, 75, 14, 75),
        ("Villa Park", "Birmingham", 42000, 105, 14, 74),
        ("Goodison Park", "Liverpool", 40000, 25, 15, 74),
    ],
    1970: [
        ("Estadio Azteca", "Mexico City", 115000, 2200, 18, 55),
        ("Estadio Jalisco", "Guadalajara", 56000, 1566, 21, 50),
        ("Estadio Cuauhtemoc", "Puebla", 45000, 2175, 17, 58),
        ("Estadio Leon", "Leon", 32000, 1815, 19, 55),
        ("Estadio Luis Dosal", "Toluca", 27000, 2675, 14, 60),
    ],
    1974: [
        ("Olympiastadion", "Munich", 77000, 519, 18, 68),
        ("Olympiastadion Berlin", "West Berlin", 86000, 34, 19, 65),
        ("Volksparkstadion", "Hamburg", 61000, 24, 17, 72),
        ("Waldstadion", "Frankfurt", 62000, 100, 19, 66),
        ("Westfalenstadion", "Dortmund", 53000, 75, 18, 70),
    ],
    1978: [
        ("Estadio Monumental", "Buenos Aires", 76000, 12, 23, 65),
        ("Estadio Jose Amalfitani", "Buenos Aires", 49500, 15, 23, 65),
        ("Estadio Gigante de Arroyito", "Rosario", 41000, 24, 22, 68),
        ("Estadio Mario Alberto Kempes", "Cordoba", 57000, 440, 18, 62),
        ("Estadio Ciudad de Mendoza", "Mendoza", 28000, 750, 17, 60),
    ],
    1982: [
        ("Camp Nou", "Barcelona", 99354, 48, 22, 68),
        ("Santiago Bernabeu", "Madrid", 90000, 667, 22, 55),
        ("Estadio Vicente Calderon", "Madrid", 65000, 667, 22, 55),
        ("Estadio Mestalla", "Valencia", 55000, 15, 22, 65),
        ("Estadio Ramon Sanchez Pizjuan", "Seville", 70000, 12, 25, 60),
        ("Estadio Jose Rico Perez", "Alicante", 38000, 12, 23, 64),
        ("Estadio El Molinon", "Gijon", 42000, 9, 18, 72),
        ("Estadio La Romareda", "Zaragoza", 38000, 220, 21, 60),
    ],
    1986: [
        ("Estadio Azteca", "Mexico City", 115000, 2200, 18, 55),
        ("Estadio Jalisco", "Guadalajara", 56000, 1566, 21, 50),
        ("Estadio Cuauhtemoc", "Puebla", 46000, 2175, 17, 58),
        ("Estadio Universitario", "Monterrey", 44000, 540, 23, 60),
        ("Estadio La Corregidora", "Queretaro", 38000, 1820, 19, 55),
        ("Estadio Neza 86", "Nezahualcoyotl", 30000, 2250, 17, 56),
    ],
    1990: [
        ("Stadio Olimpico", "Rome", 86000, 21, 24, 60),
        ("San Siro", "Milan", 85000, 122, 23, 58),
        ("Stadio San Paolo", "Naples", 72000, 17, 26, 65),
        ("Stadio delle Alpi", "Turin", 67000, 240, 22, 62),
        ("Stadio Comunale", "Florence", 47290, 50, 22, 62),
        ("Stadio Renato Dall'Ara", "Bologna", 38100, 54, 23, 61),
        ("Stadio Friuli", "Udine", 38000, 120, 21, 64),
        ("Stadio Sant'Elia", "Cagliari", 40000, 7, 25, 62),
    ],
    1994: [
        ("Rose Bowl", "Pasadena", 94000, 171, 22, 60),
        ("Stanford Stadium", "Stanford", 86500, 22, 18, 65),
        ("Pontiac Silverdome", "Detroit", 80300, 183, 22, 68),
        ("Cotton Bowl", "Dallas", 72000, 141, 28, 55),
        ("Soldier Field", "Chicago", 66600, 180, 23, 65),
        ("RFK Stadium", "Washington DC", 56000, 15, 27, 62),
        ("Giants Stadium", "East Rutherford", 76000, 2, 25, 65),
        ("Citrus Bowl", "Orlando", 70000, 25, 28, 72),
    ],
    1998: [
        ("Stade de France", "Paris", 80000, 35, 20, 68),
        ("Stade Velodrome", "Marseille", 60000, 35, 22, 65),
        ("Parc des Princes", "Paris", 48000, 32, 20, 68),
        ("Stade Gerland", "Lyon", 44000, 175, 19, 70),
        ("Stade de la Beaujoire", "Nantes", 38000, 10, 18, 72),
        ("Stade Felix Bollaert", "Lens", 41000, 45, 17, 74),
        ("Stade de Toulouse", "Toulouse", 37000, 144, 20, 65),
        ("Stade de la Mosson", "Montpellier", 33800, 25, 22, 63),
        ("Stade de Bordeaux", "Bordeaux", 35000, 10, 19, 70),
        ("Stade Geoffroy-Guichard", "Saint-Etienne", 36000, 490, 17, 68),
    ],
    2002: [
        ("Seoul World Cup Stadium", "Seoul", 66704, 85, 17, 65),
        ("Daegu World Cup Stadium", "Daegu", 66622, 35, 18, 62),
        ("Jeju World Cup Stadium", "Seogwipo", 35657, 15, 18, 70),
        ("Daejeon World Cup Stadium", "Daejeon", 41000, 78, 17, 65),
        ("International Stadium Yokohama", "Yokohama", 72327, 6, 22, 68),
        ("Saitama Stadium", "Saitama", 63700, 8, 21, 66),
        ("Shizuoka Stadium", "Shizuoka", 50300, 35, 21, 68),
        ("Osaka Nagai Stadium", "Osaka", 50000, 8, 22, 65),
        ("Sapporo Dome", "Sapporo", 42000, 15, 18, 70),
        ("Niigata Stadium", "Niigata", 42300, 12, 22, 68),
    ],
    2006: [
        ("Olympiastadion", "Berlin", 74000, 34, 19, 65),
        ("Allianz Arena", "Munich", 66000, 519, 18, 68),
        ("Westfalenstadion", "Dortmund", 67000, 75, 18, 70),
        ("MHPArena", "Stuttgart", 53200, 255, 18, 68),
        ("Volksparkstadion", "Hamburg", 51000, 24, 17, 72),
        ("Commerzbank-Arena", "Frankfurt", 50000, 100, 19, 66),
        ("Veltins-Arena", "Gelsenkirchen", 54000, 55, 18, 70),
        ("AWD-Arena", "Hanover", 44000, 55, 18, 70),
        ("Zentralstadion", "Leipzig", 44000, 130, 18, 68),
        ("FIFA WM-Stadion Koln", "Cologne", 46000, 55, 18, 70),
        ("Fritz-Walter-Stadion", "Kaiserslautern", 48000, 245, 18, 72),
    ],
    2010: [
        ("Soccer City", "Johannesburg", 94700, 1753, 16, 55),
        ("Cape Town Stadium", "Cape Town", 55000, 5, 18, 72),
        ("Moses Mabhida Stadium", "Durban", 54000, 10, 22, 70),
        ("Ellis Park Stadium", "Johannesburg", 62000, 1748, 16, 55),
        ("Loftus Versfeld Stadium", "Pretoria", 51762, 1350, 18, 58),
        ("Nelson Mandela Bay Stadium", "Port Elizabeth", 46000, 10, 18, 72),
        ("Free State Stadium", "Bloemfontein", 46000, 1395, 16, 58),
        ("Peter Mokaba Stadium", "Polokwane", 46000, 1262, 18, 55),
        ("Mbombela Stadium", "Nelspruit", 43500, 660, 19, 60),
        ("Royal Bafokeng Stadium", "Rustenburg", 42000, 1150, 18, 55),
    ],
    2014: [
        ("Estadio do Maracanã", "Rio de Janeiro", 78838, 8, 25, 75),
        ("Estadio Nacional", "Brasilia", 70000, 1160, 22, 58),
        ("Arena Corinthians", "Sao Paulo", 68000, 760, 22, 70),
        ("Castelao", "Fortaleza", 64000, 16, 27, 74),
        ("Mineirao", "Belo Horizonte", 62000, 852, 22, 65),
        ("Arena da Baixada", "Curitiba", 43000, 934, 18, 78),
        ("Arena Pernambuco", "Recife", 46154, 4, 27, 76),
        ("Arena Fonte Nova", "Salvador", 52000, 8, 27, 75),
        ("Arena do Gremio", "Porto Alegre", 55000, 10, 22, 72),
        ("Arena Amazonia", "Manaus", 44000, 50, 28, 80),
        ("Arena Pantanal", "Cuiaba", 44000, 165, 26, 72),
        ("Estadio das Dunas", "Natal", 32000, 20, 27, 74),
    ],
    2018: [
        ("Luzhniki Stadium", "Moscow", 81000, 151, 18, 68),
        ("Krestovsky Stadium", "Saint Petersburg", 68000, 6, 17, 72),
        ("Fisht Olympic Stadium", "Sochi", 48000, 6, 23, 74),
        ("Kazan Arena", "Kazan", 45000, 55, 19, 65),
        ("Spartak Stadium", "Moscow", 45000, 151, 18, 68),
        ("Nizhny Novgorod Stadium", "Nizhny Novgorod", 45000, 157, 18, 72),
        ("Samara Arena", "Samara", 45000, 125, 18, 68),
        ("Volgograd Arena", "Volgograd", 45000, 35, 22, 60),
        ("Rostov Arena", "Rostov-on-Don", 45000, 10, 22, 64),
        ("Central Stadium", "Yekaterinburg", 35696, 270, 16, 70),
        ("Mordovia Arena", "Saransk", 44442, 145, 17, 70),
        ("Kaliningrad Stadium", "Kaliningrad", 35212, 5, 17, 74),
    ],
    2022: [
        ("Lusail Iconic Stadium", "Lusail", 88866, 5, 30, 55),
        ("Al Bayt Stadium", "Al Khor", 68895, 5, 29, 56),
        ("Stadium 974", "Doha", 44089, 5, 31, 54),
        ("Al Thumama Stadium", "Doha", 44132, 5, 31, 54),
        ("Education City Stadium", "Al Rayyan", 45350, 10, 30, 55),
        ("Ahmed bin Ali Stadium", "Al Rayyan", 45032, 10, 30, 55),
        ("Khalifa International Stadium", "Al Rayyan", 45857, 10, 30, 55),
        ("Al Janoub Stadium", "Al Wakrah", 45310, 5, 31, 56),
    ],
}

# For tournaments without specific data, derive from host country and climate
# Fill in using reasonable defaults
def _get_stadiums(year: int):
    if year in TOURNAMENT_STADIUMS:
        return TOURNAMENT_STADIUMS[year]
    if year in HOST_CONTINENT:
        cont = HOST_CONTINENT[year]
        if cont == "Europe":
            d = [("National Stadium", "Capital City", 50000, 100, 18, 68)]
        elif cont == "South America":
            d = [("National Stadium", "Capital City", 50000, 500, 22, 65)]
        elif cont == "North America":
            d = [("National Stadium", "Capital City", 60000, 500, 22, 55)]
        elif cont == "Asia":
            d = [("National Stadium", "Capital City", 50000, 50, 25, 60)]
        elif cont == "Africa":
            d = [("National Stadium", "Capital City", 50000, 1000, 20, 55)]
        else:
            d = [("National Stadium", "Capital City", 50000, 100, 20, 60)]
        TOURNAMENT_STADIUMS[year] = d
        return d
    return [("Generic Stadium", "Host City", 50000, 100, 20, 60)]


def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _load_matches() -> pd.DataFrame:
    path = DATA_DIR / "matches.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def compute_venue_features(data_dir: str = None) -> pd.DataFrame:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    print("[VENUE] Loading match data...")
    matches = _load_matches()
    if matches.empty:
        print("[VENUE] No match data found!")
        return pd.DataFrame()

    rows = []
    for _, match in matches.iterrows():
        year = int(match["tournament_year"])
        home_team = match["home_team"]
        away_team = match["away_team"]
        match_id = int(match["match_id"])
        stage = str(match["stage"])

        host_continent = HOST_CONTINENT.get(year, "Europe")
        home_continent = CONTINENTS.get(home_team, "Europe")
        away_continent = CONTINENTS.get(away_team, "Europe")

        stadiums = _get_stadiums(year)
        capacity_bucket = {"Group Stage": 0, "Round of 16": 1, "Quarter-Final": 2,
                           "Semi-Final": 3, "Third Place": 3, "Final": 4}
        idx = min(capacity_bucket.get(stage, 0), len(stadiums) - 1)
        s = stadiums[idx]

        stadium_name, city, capacity, altitude, temp, humidity = s

        home_coords = COUNTRY_COORDS.get(home_team, (0, 0))
        away_coords = COUNTRY_COORDS.get(away_team, (0, 0))
        venue_coords = COUNTRY_COORDS.get(match.get("host_country", ""), (0, 0))
        if venue_coords == (0, 0):
            host_map = {1930: "Uruguay", 1934: "Italy", 1938: "France",
                        1950: "Brazil", 1954: "Switzerland", 1958: "Sweden",
                        1962: "Chile", 1966: "England", 1970: "Mexico",
                        1974: "West Germany", 1978: "Argentina", 1982: "Spain",
                        1986: "Mexico", 1990: "Italy", 1994: "USA",
                        1998: "France", 2002: "South Korea", 2006: "Germany",
                        2010: "South Africa", 2014: "Brazil", 2018: "Russia",
                        2022: "Qatar"}
            host_name = host_map.get(year, "France")
            venue_coords = COUNTRY_COORDS.get(host_name, (48.9, 2.3))

        home_dist = _haversine_km(home_coords[0], home_coords[1], venue_coords[0], venue_coords[1])
        away_dist = _haversine_km(away_coords[0], away_coords[1], venue_coords[0], venue_coords[1])

        home_cont_adv = 1.0 if home_continent == host_continent else 0.0
        away_cont_adv = 1.0 if away_continent == host_continent else 0.0
        home_continent_advantage = home_cont_adv - away_cont_adv

        temperature = temp
        humidity_val = humidity

        travel_fatigue_home = round(home_dist / 10000, 4)
        travel_fatigue_away = round(away_dist / 10000, 4)
        travel_fatigue = round(travel_fatigue_away - travel_fatigue_home, 4)

        altitude_val = altitude

        max_capacity = max(s[2] for s in stadiums)
        stadium_size = round(capacity / 10000, 2)
        crowd_capacity = round(capacity / max_capacity, 4) if max_capacity > 0 else 1.0

        rows.append({
            "match_id": match_id,
            "tournament_year": year,
            "stage": stage,
            "home_team": home_team,
            "away_team": away_team,
            "stadium": stadium_name,
            "city": city,
            "home_continent": home_continent,
            "away_continent": away_continent,
            "host_continent": host_continent,
            "home_continent_advantage": home_continent_advantage,
            "temperature": temperature,
            "humidity": humidity_val,
            "home_travel_km": round(home_dist, 0),
            "away_travel_km": round(away_dist, 0),
            "travel_fatigue": travel_fatigue,
            "altitude": altitude_val,
            "stadium_capacity": capacity,
            "stadium_size": stadium_size,
            "crowd_capacity": crowd_capacity,
        })

    result = pd.DataFrame(rows)
    path = DATA_DIR / "venue_features.csv"
    result.to_csv(path, index=False)
    print(f"[VENUE] Saved {len(result)} rows -> {path}")
    return result


def compute_venue_influence_score(df: pd.DataFrame = None) -> pd.DataFrame:
    if df is None:
        path = DATA_DIR / "venue_features.csv"
        if path.exists():
            df = pd.read_csv(path)
        else:
            df = compute_venue_features()

    print("[VENUE] Computing venue influence score...")

    temp_deviation = (df["temperature"] - 20).abs()
    temp_norm = 1 - (temp_deviation / temp_deviation.max()).clip(0, 1) if temp_deviation.max() > 0 else 1.0

    humidity_deviation = (df["humidity"] - 55).abs()
    humidity_norm = 1 - (humidity_deviation / humidity_deviation.max()).clip(0, 1) if humidity_deviation.max() > 0 else 1.0

    travel_norm = 1 - df["travel_fatigue"].clip(-1, 1).abs()
    travel_norm = (travel_norm - travel_norm.min()) / (travel_norm.max() - travel_norm.min() + 1e-9)

    altitude_impact = (df["altitude"] / 2500).clip(0, 1)

    stadium_norm = (df["stadium_size"] - df["stadium_size"].min()) / \
                   (df["stadium_size"].max() - df["stadium_size"].min() + 1e-9)

    crowd_norm = df["crowd_capacity"]

    # Weights: continent advantage is largest factor, then altitude, then travel
    w_continent = 0.30
    w_temp = 0.12
    w_humidity = 0.08
    w_travel = 0.15
    w_altitude = 0.15
    w_stadium = 0.10
    w_crowd = 0.10

    df["venue_influence_score"] = (
        w_continent * (df["home_continent_advantage"] + 1) / 2 +
        w_temp * temp_norm +
        w_humidity * humidity_norm +
        w_travel * travel_norm +
        w_altitude * (1 - altitude_impact) +
        w_stadium * stadium_norm +
        w_crowd * crowd_norm
    ).round(4)

    path = DATA_DIR / "venue_features.csv"
    df.to_csv(path, index=False)
    print(f"[VENUE] Venue influence score computed for {len(df)} matches")
    return df


def generate_venue_report(df: pd.DataFrame = None, output_dir: str = None) -> dict:
    if df is None:
        path = DATA_DIR / "venue_features.csv"
        if path.exists():
            df = pd.read_csv(path)

    report = {
        "report_time": datetime.now().isoformat(),
        "total_matches": len(df),
        "tournaments_covered": sorted(df["tournament_year"].unique().tolist()) if not df.empty else [],
        "total_stadiums_used": df["stadium"].nunique() if not df.empty else 0,
        "feature_summary": {},
        "venue_influence_distribution": {},
    }

    if df.empty:
        return report

    feature_cols = ["home_continent_advantage", "temperature", "humidity",
                    "travel_fatigue", "altitude", "stadium_size", "crowd_capacity",
                    "venue_influence_score"]
    for col in feature_cols:
        if col in df.columns:
            report["feature_summary"][col] = {
                "mean": round(float(df[col].mean()), 4),
                "std": round(float(df[col].std()), 4),
                "min": round(float(df[col].min()), 4),
                "max": round(float(df[col].max()), 4),
                "null_count": int(df[col].isna().sum()),
            }

    if "venue_influence_score" in df.columns:
        bins = [0, 0.3, 0.45, 0.55, 0.65, 0.8, 1.0]
        labels = ["Very Low", "Low", "Below Avg", "Average", "High", "Very High"]
        df["influence_category"] = pd.cut(df["venue_influence_score"], bins=bins, labels=labels)
        dist = df["influence_category"].value_counts().to_dict()
        report["venue_influence_distribution"] = {str(k): int(v) for k, v in dist.items()}

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        filepath = out_path / f"venue_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"[VENUE] Report written to {filepath}")

    return report


def verify_calculations(df: pd.DataFrame = None) -> dict:
    if df is None:
        path = DATA_DIR / "venue_features.csv"
        if path.exists():
            df = pd.read_csv(path)

    print("[VERIFY] Validating venue calculations...")
    checks = {"passed": [], "failed": [], "null_check": {}}

    if df.empty:
        checks["failed"].append("No data to verify")
        return checks

    # 1. Null check
    null_counts = df.isna().sum()
    null_cols = {c: int(null_counts[c]) for c in null_counts.index if null_counts[c] > 0}
    if null_cols:
        checks["null_check"] = null_cols
        checks["failed"].append(f"Null values found: {null_cols}")
    else:
        checks["passed"].append("No null values in any column")

    # 2. Continent advantage range
    if "home_continent_advantage" in df.columns:
        v = df["home_continent_advantage"]
        if v.between(-1, 1).all():
            checks["passed"].append("home_continent_advantage in [-1, 1]")
        else:
            checks["failed"].append("home_continent_advantage out of range")

    # 3. Temperature range
    if "temperature" in df.columns:
        v = df["temperature"]
        if v.between(-10, 50).all():
            checks["passed"].append("temperature in [-10, 50]")
        else:
            checks["failed"].append("temperature out of range")

    # 4. Humidity range
    if "humidity" in df.columns:
        v = df["humidity"]
        if v.between(0, 100).all():
            checks["passed"].append("humidity in [0, 100]")
        else:
            checks["failed"].append("humidity out of range")

    # 5. Travel fatigue range
    if "travel_fatigue" in df.columns:
        v = df["travel_fatigue"]
        if v.between(-2, 2).all():
            checks["passed"].append("travel_fatigue in [-2, 2]")
        else:
            checks["failed"].append(f"travel_fatigue range: [{v.min()}, {v.max()}]")

    # 6. Altitude >= 0
    if "altitude" in df.columns:
        if (df["altitude"] >= 0).all():
            checks["passed"].append("altitude >= 0")
        else:
            checks["failed"].append("negative altitude found")

    # 7. Stadium size positive
    if "stadium_size" in df.columns:
        if (df["stadium_size"] > 0).all():
            checks["passed"].append("stadium_size > 0")
        else:
            checks["failed"].append("zero or negative stadium_size")

    # 8. Crowd capacity in [0, 1]
    if "crowd_capacity" in df.columns:
        v = df["crowd_capacity"]
        if v.between(0, 1).all():
            checks["passed"].append("crowd_capacity in [0, 1]")
        else:
            checks["failed"].append(f"crowd_capacity range: [{v.min()}, {v.max()}]")

    # 9. Venue influence score in [0, 1]
    if "venue_influence_score" in df.columns:
        v = df["venue_influence_score"]
        if v.between(0, 1).all():
            checks["passed"].append("venue_influence_score in [0, 1]")
        else:
            checks["failed"].append(f"venue_influence_score range: [{v.min()}, {v.max()}]")

    # 10. Verify tournament coverage
    expected_years = {1930, 1934, 1938, 1950, 1954, 1958, 1962, 1966, 1970, 1974,
                      1978, 1982, 1986, 1990, 1994, 1998, 2002, 2006, 2010, 2014, 2018, 2022}
    actual_years = set(df["tournament_year"].unique())
    missing = expected_years - actual_years
    if not missing:
        checks["passed"].append("All 22 tournaments covered")
    else:
        checks["failed"].append(f"Missing tournaments: {missing}")

    print(f"[VERIFY] Passed: {len(checks['passed'])} checks | Failed: {len(checks['failed'])} checks")
    for p in checks["passed"]:
        print(f"  [PASS] {p}")
    for f in checks["failed"]:
        print(f"  [FAIL] {f}")

    return checks


def print_venue_report(report: dict):
    print("\n" + "=" * 70)
    print("  VENUE ENGINE REPORT")
    print("=" * 70)
    print(f"  Total matches:       {report.get('total_matches', 0)}")
    print(f"  Tournaments:         {len(report.get('tournaments_covered', []))}")
    print(f"  Stadiums used:       {report.get('total_stadiums_used', 0)}")
    print("-" * 70)
    print(f"  Feature Summary:")
    for col, stats in report.get("feature_summary", {}).items():
        print(f"  {col:32s} mean={stats['mean']:<8.4f} min={stats['min']:<8.2f} max={stats['max']:<8.2f} nulls={stats['null_count']}")
    print("-" * 70)
    print(f"  Venue Influence Distribution:")
    for cat, cnt in report.get("venue_influence_distribution", {}).items():
        print(f"  {cat:15s}: {cnt:>5d} matches")
    print("=" * 70)


if __name__ == "__main__":
    df = compute_venue_features()
    df = compute_venue_influence_score(df)
    report = generate_venue_report(df, output_dir="reports")
    print_venue_report(report)
    verify_calculations(df)
