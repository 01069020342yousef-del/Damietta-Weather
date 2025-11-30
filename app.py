from flask import Flask, render_template, request
import pandas as pd
import joblib
import requests
from datetime import datetime, date

app = Flask(__name__)

# --- Load Model ---
try:
    model = joblib.load("weather_random_forest_balanced.pkl")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

conditions_map = {
    0: {"label": "Clear / Sunny", "icon": "☀️", "css_class": "sunny"},
    1: {"label": "Partially Cloudy", "icon": "⛅", "css_class": "cloudy"},
    2: {"label": "Rain & Cloudy", "icon": "🌦️", "css_class": "stormy"},

    3: {"label": "Rainy", "icon": "🌧️", "css_class": "rainy"}
}

def get_weather_from_api(target_date=None):
    # تحديث الإحداثيات حسب الصورة التي أرسلتها
    lat = 31.42780
    lon = 31.81120
    
    if target_date is None:
        # --- Live ---
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat, "longitude": lon,
            "current": "cloud_cover,relative_humidity_2m,wind_direction_10m,shortwave_radiation,precipitation",
            "timezone": "auto"
        }
    else:
        # --- Date Specific ---
        if target_date < date.today():
            url = "https://archive-api.open-meteo.com/v1/archive"
        else:
            url = "https://api.open-meteo.com/v1/forecast"
            
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": target_date.strftime("%Y-%m-%d"),
            "end_date": target_date.strftime("%Y-%m-%d"),
            "hourly": "cloud_cover,relative_humidity_2m,wind_direction_10m,shortwave_radiation,precipitation",
            "timezone": "auto"
        }

    try:
        response = requests.get(url, params=params).json()
        
        if target_date is None:
            current = response.get('current', {})
            cloud_cover = current.get('cloud_cover', 0)
            humidity = current.get('relative_humidity_2m', 0)
            wind_dir = current.get('wind_direction_10m', 0)
            solar_rad = current.get('shortwave_radiation', 0)
            precip_val = current.get('precipitation', 0)
            mode = "LIVE (Current Moment)"
        else:
            hourly = response.get('hourly', {})
            idx = 12  # نأخذ قراءة الساعة 12 ظهراً
            
            if not hourly or 'cloud_cover' not in hourly:
                return None, None

            cloud_cover = hourly['cloud_cover'][idx]
            humidity = hourly['relative_humidity_2m'][idx]
            wind_dir = hourly['wind_direction_10m'][idx]
            solar_rad = hourly['shortwave_radiation'][idx]
            precip_val = hourly['precipitation'][idx]
            mode = f"HISTORY/FORECAST (12:00 PM on {target_date})"

        precip_cover = 100.0 if precip_val > 0 else 0.0

        data = {
            'cloudcover': cloud_cover,
            'precipcover': precip_cover,
            'humidity': humidity,
            'solarradiation': solar_rad,
            'winddir': wind_dir
        }
        
        # ---------------------------------------------------------
        # هذا الجزء سيطبع الأرقام لك في التيرمينال لترآها بعينك
        print("\n" + "="*40)
        print(f"📡 MODE: {mode}")
        print(f"📍 Coordinates: {lat}, {lon}")
        print("📊 DATA SENT TO MODEL:")
        print(f"   - Cloud Cover: {data['cloudcover']}%")
        print(f"   - Humidity:    {data['humidity']}%")
        print(f"   - Solar Rad:   {data['solarradiation']} W/m²")
        print(f"   - Wind Dir:    {data['winddir']}°")
        print(f"   - Precip (Raw): {precip_val} mm")
        print(f"   -> Precip Cover (Calc): {data['precipcover']}%")
        print("="*40 + "\n")
        # ---------------------------------------------------------

        return pd.DataFrame([data]), data

    except Exception as e:
        print(f"API Error: {e}")
        return None, None

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction_result = None
    features_data = None
    date_display = "Live Today"
    
    target_date = None

    if request.method == 'POST':
        user_date_str = request.form.get('date')
        if user_date_str:
            target_date = datetime.strptime(user_date_str, '%Y-%m-%d').date()
            date_display = user_date_str

    input_df, features_data = get_weather_from_api(target_date)

    if model and input_df is not None:
        required_features = ['cloudcover', 'precipcover', 'humidity', 'solarradiation', 'winddir']
        input_df = input_df[required_features]
        pred_idx = model.predict(input_df)[0]
        prediction_result = conditions_map.get(pred_idx)
    else:
        if request.method == 'POST':
            date_display = "Data Unavailable"

    if features_data is None:
        features_data = {'cloudcover': 0, 'precipcover': 0, 'humidity': 0, 'solarradiation': 0, 'winddir': 0}

    return render_template('index.Jinja', prediction=prediction_result, features=features_data, date=date_display)

if __name__ == '__main__':
    app.run(debug=True)