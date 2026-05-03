# Smart Energy Analytics

Electricity usage is often inefficient because users cannot easily monitor patterns, predict future usage, or understand when appliances should be used. This project builds a complete ML-based energy analytics system that forecasts electricity consumption, detects abnormal usage, estimates cost and carbon impact, and recommends optimized appliance schedules.

The project now uses a **React frontend + Python API** architecture so it looks and behaves more like a real analytics product instead of a basic notebook-style dashboard.

## Novelty Features

- Personalized energy-saving recommendations based on the user's own consumption pattern.
- Energy Waste Score that combines peak-hour usage, anomalies, and idle-load behavior.
- What-if simulation to estimate savings from behavior changes.
- Appliance priority-based scheduling for flexible appliances such as washing machines and dishwashers.
- Anomaly explanation layer that gives likely reasons for unusual consumption.
- Cost and carbon-footprint forecasting.
- Explainable model output using feature importance.

## Project Structure

```text
.
|-- api.py
|-- requirements.txt
|-- frontend/
|   |-- src/
|   |-- dist/
|-- data/
|   |-- sample_energy_data.csv
|-- models/
|-- src/
|   |-- config.py
|   |-- data_generator.py
|   |-- dashboard_service.py
|   |-- features.py
|   |-- modeling.py
|   |-- optimizer.py
|   |-- recommendations.py
|   |-- train.py
|   |-- utils.py
|-- scripts/
|   |-- generate_sample_data.py
|   |-- train_models.py
|-- run_api.bat
|-- run_frontend.bat
```

## How To Run

1. Create a virtual environment:

```bash
python -m venv .venv
```

2. Activate it:

```bash
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Generate sample data:

```bash
python scripts/generate_sample_data.py
```

5. Train models:

```bash
python scripts/train_models.py
```

6. Install frontend dependencies:

```bash
cd frontend
npm install
cd ..
```

7. Build the React frontend:

```bash
cd frontend
npm run build
cd ..
```

8. Start the API server:

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

9. Open the dashboard:

```text
http://127.0.0.1:8000
```

Quick launch on Windows:

- `run_api.bat` starts the Python API
- `run_frontend.bat` starts the React dev environment

## UI Highlights

- Dense product-style dashboard built in React.
- Operational summary band with key KPIs.
- Forecast and recent-usage charts.
- Anomaly feed with severity styling.
- Appliance optimizer panel with custom scheduling.
- Scenario lab for what-if savings simulation.
- Explainability panel for model metrics and top forecast drivers.

## Dataset

The project includes a synthetic smart-meter data generator. This is useful for demonstration when a real smart-meter dataset is not available. You can replace `data/sample_energy_data.csv` with a real dataset if it has at least:

- `timestamp`
- `consumption_kwh`

Optional useful columns:

- `temperature_c`
- `appliance_ac`
- `appliance_washing_machine`
- `appliance_dishwasher`
- `appliance_water_heater`
- `appliance_fridge`

## ML Approach

### Forecasting

The forecasting model predicts hourly electricity consumption using:

- hour of day
- day of week
- month
- weekend flag
- lag consumption values
- rolling averages
- temperature
- appliance usage indicators

The default model is `RandomForestRegressor`, with a simple baseline also reported.

### Anomaly Detection

The anomaly detection model uses `IsolationForest` to identify unusual electricity usage patterns.

### Optimization

The optimizer identifies low-load hours and suggests better time slots for flexible appliances. It also estimates savings using a configurable peak and off-peak tariff.

## System Architecture

```text
CSV / Smart-meter data
        |
        v
Python ML pipeline
  - forecasting
  - anomaly detection
  - optimization
  - cost/carbon estimation
        |
        v
FastAPI service
        |
        v
React analytics dashboard
```

## Report-Ready Novelty Statement

Unlike traditional electricity forecasting systems that only predict future consumption, this system combines forecasting, anomaly detection, personalized recommendations, energy waste scoring, appliance scheduling, cost estimation, carbon footprint estimation, and what-if simulation. The project is both predictive and prescriptive: it forecasts usage and recommends specific actions to reduce electricity waste and cost.
