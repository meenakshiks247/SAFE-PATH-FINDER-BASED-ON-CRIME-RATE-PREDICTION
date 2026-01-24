from flask import Flask, request, jsonify, render_template, send_file
import requests
import math
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
import geopandas as gpd
import folium
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Any
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
import time
import os
import sqlite3
from functools import lru_cache
import backoff
from requests.exceptions import RequestException
from geopy.exc import GeocoderTimedOut, GeocoderUnavailable

matplotlib.use('agg')

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

# Configuration
GRAPHHOPPER_API_KEY = "7b36cf15-d5ae-4ca4-95c5-44e8448d9677"
GRAPHHOPPER_URL = "https://graphhopper.com/api/1/route"
CRIME_DATA_PATH = "districtwise_crime_rates.csv"

@dataclass
class Location:
    latitude: float
    longitude: float

@dataclass
class CrimeLocation:
    lat: float
    lon: float
    crime_type: str
    severity: int

class SafePathRecommender:
    def __init__(self, crime_data_path: str):
        # Initialize Nominatim with proper user agent and timeout
        self.geolocator = Nominatim(
            user_agent="crime_prediction_app/1.0 (jeevamariyatomy26@gmail.com)",
            timeout=15
        )
        
        # Initialize rate limiter
        self.geocode = RateLimiter(
            self._geocode_with_retry,
            min_delay_seconds=1.5,
            max_retries=3,
            error_wait_seconds=10
        )
        
        # Initialize geocoding cache
        self._init_geocoding_cache()

        # Load crime data
        self.crime_locations = self._load_and_geocode_crime_data(crime_data_path)

    def _init_geocoding_cache(self) -> None:
        """Initialize SQLite cache for geocoding results with error handling"""
        self.cache_db = "geocoding_cache.db"
        try:
            with sqlite3.connect(self.cache_db) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS geocoding_cache (
                        query TEXT PRIMARY KEY,
                        lat REAL,
                        lon REAL,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                """)
        except sqlite3.Error as e:
            print(f"Error initializing geocoding cache: {str(e)}")
            raise

    @backoff.on_exception(backoff.expo,
                         (GeocoderTimedOut, GeocoderUnavailable, RequestException),
                         max_tries=4,
                         max_time=30)
    def _geocode_with_retry(self, query: str) -> Optional[Location]:
        """Geocode with retry logic and cache checking"""
        # First check cache
        cached = self._get_cached_geocode(query)
        if cached is not None:
            return cached
        
        try:
            location = self.geolocator.geocode(query, exactly_one=True, timeout=15)
            if location:
                self._cache_geocode(query, location.latitude, location.longitude)
                return Location(latitude=location.latitude, longitude=location.longitude)
            return None
        except Exception as e:
            print(f"Geocoding failed for {query}: {str(e)}")
            raise

    def _get_cached_geocode(self, query: str) -> Optional[Location]:
        """Retrieve cached geocoding result"""
        try:
            with sqlite3.connect(self.cache_db) as conn:
                cursor = conn.execute(
                    "SELECT lat, lon FROM geocoding_cache WHERE query = ?",
                    (query,))
                result = cursor.fetchone()
                if result:
                    return Location(latitude=result[0], longitude=result[1])
            return None
        except sqlite3.Error as e:
            print(f"Error accessing geocoding cache: {str(e)}")
            return None

    def _cache_geocode(self, query: str, lat: float, lon: float) -> None:
        """Cache a geocoding result"""
        try:
            with sqlite3.connect(self.cache_db) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO geocoding_cache (query, lat, lon) VALUES (?, ?, ?)",
                    (query, lat, lon)
                )
        except sqlite3.Error as e:
            print(f"Error caching geocode result: {str(e)}")

    def _calculate_severity(self, total_crimes: float, crime_rate: float) -> int:
        """Calculate severity score from crime statistics"""
        try:
            # Normalize and combine metrics
            normalized_total = (total_crimes - 0) / (5000 - 0)  # Assuming max 5000 crimes
            normalized_rate = (crime_rate - 0) / (100 - 0)    # Assuming max 100 crime rate
            
            combined_score = (normalized_total * 0.6 + normalized_rate * 0.4) * 5
            return min(max(round(combined_score), 1), 5)  # Ensure 1-5 range
        except Exception as e:
            print(f"Error calculating severity: {str(e)}")
            return 3  # Default medium severity


    def _load_and_geocode_crime_data(self, data_path: str) -> List[CrimeLocation]:
        """Load crime data, check cache, and geocode only missing locations."""
        print("Loading crime data with optimized geocoding...")
        crime_locations = []

        try:
            # Read CSV with header row and skip bad lines
            crime_df = pd.read_csv(
                data_path,
                names=['STATE', 'DISTRICT', 'TOTAL_IPC_CRIMES', 'CRIME_RATE'],
                header=0,  # Skip the first row which contains headers
                dtype={
                    'STATE': str,
                    'DISTRICT': str,
                    'TOTAL_IPC_CRIMES': 'float64',
                    'CRIME_RATE': 'float64'
                },
                on_bad_lines='skip'
            )

            # Data cleaning - remove rows with 'TOTAL' in DISTRICT
            crime_df = crime_df[
                (crime_df['DISTRICT'].str.upper() != 'TOTAL') &
                (crime_df['TOTAL_IPC_CRIMES'].notna()) &
                (crime_df['CRIME_RATE'].notna())
            ].copy()

            # Convert numeric columns
            crime_df['TOTAL_IPC_CRIMES'] = pd.to_numeric(
                crime_df['TOTAL_IPC_CRIMES'], 
                errors='coerce'
            )
            crime_df['CRIME_RATE'] = pd.to_numeric(
                crime_df['CRIME_RATE'], 
                errors='coerce'
            )
            
            # Drop any rows that couldn't be converted
            crime_df = crime_df.dropna()

            # Process each row
            for _, row in crime_df.iterrows():
                state = row['STATE']
                district = row['DISTRICT']
                query = f"{district}, {state}, India"

                # Check cache first
                cached_location = self._get_cached_geocode(query)
                if cached_location:
                    crime_locations.append(
                        CrimeLocation(
                            lat=cached_location.latitude,
                            lon=cached_location.longitude,
                            crime_type=f"{district}, {state}",
                            severity=self._calculate_severity(
                                row['TOTAL_IPC_CRIMES'],
                                row['CRIME_RATE']
                            )
                        )
                    )
                    continue

                # Geocode if not in cache
                try:
                    location = self.geocode(query)
                    if location:
                        crime_locations.append(
                            CrimeLocation(
                                lat=location.latitude,
                                lon=location.longitude,
                                crime_type=f"{district}, {state}",
                                severity=self._calculate_severity(
                                    row['TOTAL_IPC_CRIMES'],
                                    row['CRIME_RATE']
                                )
                            )
                        )
                    else:
                        print(f"Warning: Could not geocode {query}")
                except Exception as e:
                    print(f"Geocoding failed for {query}: {str(e)}")

        except Exception as e:
            print(f"Error loading crime data: {str(e)}")
            raise

        print(f"Geocoding complete. Found {len(crime_locations)} crime locations.")
        return crime_locations

    def _calculate_severity(self, total_crimes: int, crime_rate: float) -> int:
        """Calculate severity score (1-5) using both metrics"""
        # Normalize values (adjust these thresholds based on your data distribution)
        crimes_norm = min(1, total_crimes / 50000)  # 50,000 as max expected crimes
        rate_norm = min(1, crime_rate / 0.05)       # 0.05 as max expected crime rate
        
        # Weighted average (adjust weights as needed)
        severity = (0.6 * crimes_norm + 0.4 * rate_norm) * 5
        return max(1, min(5, round(severity)))
    
    def get_route_from_graphhopper(self, start: Tuple[float, float], end: Tuple[float, float]) -> Dict:
        """Get route from GraphHopper API"""
        params = {
            'point': [f"{start[0]},{start[1]}", f"{end[0]},{end[1]}"],
            'vehicle': 'foot',
            'key': GRAPHHOPPER_API_KEY,
            'instructions': 'false',
            'points_encoded': 'false',
            'algorithm': 'alternative_route',
            'alternative_route.max_paths': 3
        }
        
        try:
            response = requests.get(GRAPHHOPPER_URL, params=params, timeout=15)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"GraphHopper API error: {str(e)}")
            raise
    
    def calculate_route_safety(self, route_points: List[Tuple[float, float]]) -> float:
        """Calculate safety score for a route (0-1 where 1 is safest)"""
        if not self.crime_locations:
            return 1.0
        
        total_risk = 0.0
        for point in route_points:
            for crime in self.crime_locations:
                distance = self._haversine_distance(point[0], point[1], crime.lat, crime.lon)
                if distance < 0.2:  # 200 meters proximity
                    risk = (crime.severity / 5) * (1 - (distance / 0.2))
                    total_risk += risk
        
        max_possible_risk = len(route_points) * len(self.crime_locations) * 0.2
        safety_score = 1 - (total_risk / max_possible_risk if max_possible_risk > 0 else 0)
        return max(0, min(1, safety_score))
    
    def _haversine_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate distance between two points in kilometers"""
        R = 6371  # Earth radius in km
        dLat = math.radians(lat2 - lat1)
        dLon = math.radians(lon2 - lon1)
        a = (math.sin(dLat / 2) * math.sin(dLat / 2) +
            math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
            math.sin(dLon / 2) * math.sin(dLon / 2))
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return R * c
    
    def find_safest_route(self, start: Tuple[float, float], end: Tuple[float, float]) -> Dict:
        """Get and evaluate multiple routes from GraphHopper"""
        route_data = self.get_route_from_graphhopper(start, end)
        
        if 'paths' not in route_data or not route_data['paths']:
            raise ValueError("No routes found")
        
        scored_routes = []
        for path in route_data['paths']:
            points = [(point[1], point[0]) for point in path['points']['coordinates']]
            safety_score = self.calculate_route_safety(points)
            scored_routes.append({
                'path': path,
                'safety_score': safety_score,
                'original_distance': path['distance'],
                'original_time': path['time'],
            })
        
        # Sort by safety score (descending) then by distance (ascending)
        scored_routes.sort(key=lambda x: (-x['safety_score'], x['original_distance']))
        safest = scored_routes[0]
        
        return {
            'coordinates': safest['path']['points']['coordinates'],
            'distance': safest['path']['distance'],
            'time': safest['path']['time'],
            'safety_score': safest['safety_score'],
            'crime_avoided': len([loc for loc in self.crime_locations 
                                 if any(self._haversine_distance(p[1], p[0], loc.lat, loc.lon) < 0.2 
                                 for p in safest['path']['points']['coordinates'])]),
            'waypoints': self._simplify_route(safest['path']['points']['coordinates'])
        }
    
    def _simplify_route(self, coordinates: List[List[float]], max_points: int = 100) -> List[List[float]]:
        """Simplify route to reduce number of points"""
        if len(coordinates) <= max_points:
            return coordinates
        
        # Simple downsampling
        step = len(coordinates) // max_points
        return [coordinates[i] for i in range(0, len(coordinates), step)]

# Initialize your existing crime prediction data
df = pd.read_csv("01_District_wise_crimes_committed_IPC_2001_2012.csv")
zero_columns = ['CUSTODIAL RAPE','PREPARATION AND ASSEMBLY FOR DACOITY','COUNTERFIETING',
                'DOWRY DEATHS','INSULT TO MODESTY OF WOMEN','IMPORTATION OF GIRLS FROM FOREIGN COUNTRIES']
df = df.drop(zero_columns, axis=1)
state_ut1 = df['STATE/UT'].unique()
crimes_list1 = df.columns[3:33]

# Initialize the safe path recommender
try:
    recommender = SafePathRecommender(CRIME_DATA_PATH)
    print("Safe path recommender initialized successfully")
except Exception as e:
    print(f"Failed to initialize SafePathRecommender: {str(e)}")
    recommender = None

# [Keep all your existing Flask routes and functions exactly as they were]
@app.route('/predict_page', methods=['GET','POST'])
def predict_page():
    return render_template('predict_main.html', state_ut=state_ut1, crimes_list=crimes_list1, predictions={}, comp="", total_accuracy="")

@app.route('/accuracy', methods=['GET','POST'])
def accuracy():
    return render_template('accuracy.html', state_ut=state_ut1, crimes_list=crimes_list1, predictions={}, comp="", total_accuracy="")

@app.route('/why', methods=['GET','POST'])
def why():
    return render_template('why.html')

@app.route('/safe_path', methods=['GET'])
def safe_path_page():
    return render_template('safe_path.html')
def home():
    return render_template('index.html')

@app.route('/analysis', methods=['GET','POST'])
def analysis():
    return render_template('analysis.html')

@app.route('/service', methods=['GET','POST'])
def service():
    return render_template('service.html', state='KERALA')


@app.route('/api/safe_path', methods=['POST'])
def get_safe_path():
    if not recommender:
        return jsonify({'status': 'error', 'message': 'Path recommendation service unavailable'}), 503
    
    data = request.get_json()
    try:
        start = (float(data['start']['lat']), float(data['start']['lng']))
        end = (float(data['end']['lat']), float(data['end']['lng']))
        
        route = recommender.find_safest_route(start, end)
        
        return jsonify({
            'status': 'success',
            'route': {
                'start': {'lat': start[0], 'lng': start[1]},
                'end': {'lat': end[0], 'lng': end[1]},
                'path': {
                    'coordinates': route['coordinates'],
                    'distance': route['distance'],
                    'time': route['time'],
                },
                'safety_score': route['safety_score'],
                'crime_avoided': route['crime_avoided'],
                'waypoints': route['waypoints']
            }
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400


# Your existing prediction functions
def train_model(target_crime):
    X = df[['STATE/UT', 'DISTRICT', 'YEAR']]    
    y = df[target_crime]

    y = y.apply(pd.to_numeric, errors='coerce')    #convert to numeric

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat_district', OneHotEncoder(handle_unknown='ignore'), ['DISTRICT']),
            ('cat_state', OneHotEncoder(handle_unknown='ignore'), ['STATE/UT'])
        ],
        remainder='passthrough'
    )

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    return model

def rf_train_model(target_crime):
    X = df[['STATE/UT', 'DISTRICT', 'YEAR']]    
    y = df[target_crime]

    y = y.apply(pd.to_numeric, errors='coerce')  

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat_district', OneHotEncoder(handle_unknown='ignore'), ['DISTRICT']),
            ('cat_state', OneHotEncoder(handle_unknown='ignore'), ['STATE/UT'])
        ],
        remainder='passthrough'
    )

    random_forest_model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=20, max_depth=None, min_samples_split=2, n_jobs=-1, random_state=42))  
    ])

    random_forest_model.fit(X_train, y_train)

    random_forest_predictions = random_forest_model.predict(X_test)

    random_forest_mse = mean_squared_error(y_test, random_forest_predictions)
    r_squared_rf = r2_score(y_test, random_forest_predictions)
    print(r_squared_rf)
    return random_forest_model

def compare(state, district, year, crime_type):
    df2 = pd.read_csv("01_District_wise_crimes_committed_IPC_2019.csv")
    zero_columns1 = ['CUSTODIAL RAPE','PREPARATION AND ASSEMBLY FOR DACOITY','COUNTERFIETING',
                    'DOWRY DEATHS','INSULT TO MODESTY OF WOMEN','IMPORTATION OF GIRLS FROM FOREIGN COUNTRIES']
    df2 = df2.drop(zero_columns1, axis=1)
    data_to_compare = df2[(df2['STATE/UT'] == state) & (df2['DISTRICT'] == district) & (df2['YEAR'] == year)]
    actual_crime_rate = data_to_compare[crime_type].values[0]
    return actual_crime_rate

@app.route('/predict_crime', methods=['GET','POST'])
def predict_crime():
    model_typo = request.form['model']
    crime_type = request.form['crime_type']
    state_ut = request.form['selected_state_ut']
    district = request.form['districts']
    year = int(request.form['YEAR'])

    input_data = pd.DataFrame({
        "STATE/UT": [state_ut],
        'DISTRICT': [district], 
         'YEAR': [year]
     })

    if model_typo == "A":
        if crime_type == "ALL":
            predictions = {}

            for target_crime in df.columns[3:33]: 
                model = rf_train_model(target_crime)
                prediction = abs(int(model.predict(input_data)[0]))
                predictions[target_crime] = prediction
                
            return render_template('predict_main.html', state_ut=state_ut1, crimes_list=crimes_list1, 
                                predictions=predictions, district=district)
        else:
            model = rf_train_model(crime_type)
            prediction = abs(int(model.predict(input_data)[0]))
            return render_template('predict_single.html', prediction=prediction, crime_type=crime_type,
                                state_ut=state_ut1, crimes_list=crimes_list1, district=district)
    else:
        if crime_type == "ALL":
            predictions = {}

            for target_crime in df.columns[3:33]: 
                model = train_model(target_crime)
                prediction = abs(int(model.predict(input_data)[0]))
                predictions[target_crime] = prediction
                
            return render_template('predict_main.html', state_ut=state_ut1, crimes_list=crimes_list1, 
                                predictions=predictions, district=district)
        else:
            model = train_model(crime_type)
            prediction = abs(int(model.predict(input_data)[0]))
            return render_template('predict_single.html', prediction=prediction, crime_type=crime_type,
                                state_ut=state_ut1, crimes_list=crimes_list1, district=district)

@app.route('/accuracy_test', methods=['GET','POST'])
def accuracy_test():
    crime_type = request.form['crime_type']
    state_ut = request.form['selected_state_ut']
    district = request.form['districts']
    year = int(request.form['YEAR'])

    input_data = pd.DataFrame({
        "STATE/UT": [state_ut],
        'DISTRICT': [district], 
         'YEAR': [year]
     })

    if crime_type == "ALL":
        predictions = {}
        comp = {}
        total_accuracy = 0
        for target_crime in df.columns[3:33]: 
            model = rf_train_model(target_crime)
            prediction = int(model.predict(input_data)[0])
            predictions[target_crime] = prediction
            com = compare(state_ut, district, 2019, target_crime)
            difference = abs(prediction - com)

            if com == 0 and prediction == 0:
                percentage_difference = 100
            elif prediction == 0:
                percentage_difference = int(abs(100 - (difference/com+1)))
            elif com == 0:
                percentage_difference = int(abs(100 - (difference/prediction+1)))
            elif prediction > com:
                percentage_difference = int(abs(100 - (difference/prediction)*100))
            else:
                percentage_difference = int(abs(100 - (difference/com)*100))
            
            total_accuracy = total_accuracy + percentage_difference
            percentage_difference = str(percentage_difference)+'%'
            comp[target_crime] = {'actual_rate': com, 'difference': percentage_difference}
        total_accuracy = str(int(total_accuracy/24))+'%'    
        return render_template('accuracy.html', state_ut=state_ut1, crimes_list=crimes_list1, 
                             predictions=predictions, comp=comp, total_accuracy=total_accuracy, 
                             dist_name=district)

# Your existing visualization functions
@app.route('/crime_choropleth')
def crime_choropleth():
    file_path = 'static/modified_india_state.geojson'
    india_states_gdf = gpd.read_file(file_path)

    statewise_crime_rates = df.groupby('STATE/UT')['TOTAL IPC CRIMES'].sum().reset_index()
    statewise_crime_rates['CRIME_RATE'] = statewise_crime_rates['TOTAL IPC CRIMES'] / statewise_crime_rates['TOTAL IPC CRIMES'].max()
    
    merged_data = india_states_gdf.merge(statewise_crime_rates, how='left', left_on='NAME_1', right_on='STATE/UT')
  
    m = folium.Map(location=[20.5937, 78.9629], zoom_start=5)

    folium.Choropleth(
        geo_data=india_states_gdf,
        name='choropleth',
        data=merged_data,
        columns=['STATE/UT', 'CRIME_RATE'],
        key_on='feature.properties.NAME_1',
        fill_color='YlOrRd',
        fill_opacity=0.7,
        line_opacity=0.2,
        legend_name='Crime Rate'
    ).add_to(m)

    folium.LayerControl().add_to(m)

    m.save('templates/crime_choropleth.html')
    return render_template('crime_choropleth.html')

@app.route('/district_wise_total_ipc_crimes', methods=['GET','POST'])
def district_wise_total_ipc_crimes():
    state = request.args.get('district')
    state_data = df[df['STATE/UT'] == state]

    districtwise_crimes = state_data[state_data['DISTRICT'] != 'TOTAL'].groupby('DISTRICT')['TOTAL IPC CRIMES'].sum().reset_index()

    plt.figure(figsize=(20, 6))
    plt.bar(districtwise_crimes['DISTRICT'], districtwise_crimes['TOTAL IPC CRIMES'], color='skyblue')
    plt.xlabel('District')
    plt.ylabel('Total IPC Crimes')
    plt.title(f'Total IPC Crimes in {state} - District Wise')
    plt.xticks(rotation=90)
    plt.ticklabel_format(axis='y', style='plain')
    plt.tight_layout()
    plt.savefig(f'static/images/{state}_crime_rate.png')
    plt.close()
    return send_file(f'static/images/{state}_crime_rate.png')

@app.route('/total_crimes_in_all_states', methods=['GET','POST'])
def total_crimes_in_all_states():
    statewise_cirmes = df[~df['STATE/UT'].isin(['D & N HAWELI','DAMAN & DIU','LAKSHADWEEP','SIKKIM'])].groupby('STATE/UT')['TOTAL IPC CRIMES'].sum().reset_index()
    plt.figure(figsize=(10, 6))
    plt.bar(statewise_cirmes['STATE/UT'], statewise_cirmes['TOTAL IPC CRIMES'], color='skyblue')
    plt.xlabel('State/UT')
    plt.ylabel('Total IPC Crimes')
    plt.title('Total IPC Crimes in Each State/UT')
    plt.xticks(rotation=75)
    plt.ticklabel_format(axis='y', style='plain')
    plt.tight_layout()
    plt.savefig('static/images/crime_rates_across_states.png')
    plt.close()
    return send_file('static/images/crime_rates_across_states.png')

@app.route('/all_state_year_wise_crimes', methods=['GET','POST'])
def all_state_year_wise_crimes():
    all_state_yearwise_crimes = df.groupby(['STATE/UT', 'YEAR'])['TOTAL IPC CRIMES'].sum().reset_index()
    plt.figure(figsize=(12, 8))

    for state in all_state_yearwise_crimes['STATE/UT'].unique():
        state_data = all_state_yearwise_crimes[all_state_yearwise_crimes['STATE/UT'] == state]
        plt.plot(state_data['YEAR'], state_data['TOTAL IPC CRIMES'], label=state)

    plt.xlabel('Year')
    plt.ylabel('Total IPC Crimes')
    plt.title('Total IPC Crimes for Each State Over the Years')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f'static/images/all_state_yearwise_crimes.png')
    return send_file(f'static/images/all_state_yearwise_crimes.png')

@app.route('/state_year_wise_crimes', methods=['GET','POST'])
def state_year_wise_crimes():
    state = request.args.get('district')
    state_data = df[df['STATE/UT'] == state]

    state_yearwise_crimes = state_data.groupby('YEAR')['TOTAL IPC CRIMES'].sum().reset_index()

    plt.figure(figsize=(12, 8))
    plt.plot(state_yearwise_crimes['YEAR'], state_yearwise_crimes['TOTAL IPC CRIMES'], marker='o', color='skyblue', linestyle='-')
    plt.xlabel('Year')
    plt.ylabel('Total IPC Crimes')
    plt.title(f'Total IPC Crimes for {state} Over the Years')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'static/images/{state}_yearwise_crimes.png')
    return send_file(f'static/images/{state}_yearwise_crimes.png')

@app.route('/year_wise_crime_rates', methods=['GET','POST'])
def year_wise_crime_rates():
    year_to_compare = int(request.args.get('year'))
    data_for_year = df[df['YEAR'] == year_to_compare]
    state_crime_rates = data_for_year.groupby('STATE/UT')['TOTAL IPC CRIMES'].sum().sort_values()

    plt.figure(figsize=(18, 8))
    state_crime_rates.plot(kind='bar')
    plt.title(f'Crime Rates Across State in {year_to_compare}')
    plt.xlabel('State')
    plt.ylabel('Total Crime Rate')
    plt.xticks(rotation=45)
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig(f'static/images/{year_to_compare}_crime_rates.png')
    return send_file(f'static/images/{year_to_compare}_crime_rates.png')

@app.route('/correlation_heat_map', methods=['GET','POST'])
def correlation_heat_map():
    plt.figure(figsize=(14, 14))
    correlation_matrix = df.iloc[:, 3:28].corr()
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', linewidths=.8, cmap='coolwarm')
    plt.title('Correlation Heatmap of Crime Types')
    plt.tight_layout()
    plt.savefig(f'static/images/correlation_heatmap.png')
    return send_file(f'static/images/correlation_heatmap.png')

if __name__ == '__main__':
    app.run(debug=True)