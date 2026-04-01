from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, validator
import pandas as pd
import joblib
import numpy as np
from datetime import datetime, timedelta
import random
import logging
import os
import json
from typing import Dict, List, Optional, Any
from pathlib import Path
import uvicorn
from contextlib import asynccontextmanager
import hashlib
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('transformer_api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Configuration
MODEL_PATH = "../transformer_fault_random_forest.pkl"
SCALER_PATH = "../transformer_scaler.pkl"
DATA_PATH = "../huge_synthetic_transformer_data.csv"
CACHE_TTL = 300  # Cache time-to-live in seconds
MAX_PREDICTIONS_PER_MINUTE = 60

# Fault mapping with enhanced metadata
FAULT_LABELS = {
    0: {"name": "Normal", "code": "NORM-001"},
    1: {"name": "Overheating", "code": "OVER-001"},
    2: {"name": "Winding Fault", "code": "WIND-001"},
    3: {"name": "Insulation Degradation", "code": "INS-001"},
    4: {"name": "Core Fault", "code": "CORE-001"},
    5: {"name": "Partial Discharge", "code": "PD-001"}
}

# Fault severity levels with numeric scores
FAULT_SEVERITY = {
    "Normal": {"level": "low", "score": 1, "color": "#10B981"},
    "Overheating": {"level": "medium", "score": 2, "color": "#F59E0B"},
    "Winding Fault": {"level": "high", "score": 3, "color": "#EF4444"},
    "Insulation Degradation": {"level": "medium", "score": 2, "color": "#F59E0B"},
    "Core Fault": {"level": "high", "score": 3, "color": "#EF4444"},
    "Partial Discharge": {"level": "critical", "score": 4, "color": "#DC2626"}
}

# Detailed fault descriptions with technical details
FAULT_DESCRIPTIONS = {
    "Normal": "Transformer is operating within normal parameters. All readings are within acceptable ranges.",
    "Overheating": "Temperature exceeds normal range. Check cooling system efficiency, oil levels, and ambient temperature. Monitor load conditions.",
    "Winding Fault": "Abnormal current or vibration detected in windings. Perform winding resistance test and check for short circuits.",
    "Insulation Degradation": "Insulation quality deteriorating. Schedule insulation resistance test (IR) and dissolved gas analysis (DGA).",
    "Core Fault": "Core issues detected. Immediate inspection recommended. Check for core grounding and lamination shorts.",
    "Partial Discharge": "CRITICAL: Partial discharge activity detected. Immediate shutdown recommended. Contact maintenance team urgently."
}

# Recommended actions with priorities
FAULT_ACTIONS = {
    "Normal": {
        "action": "Continue monitoring",
        "priority": "low",
        "timeline": "Routine",
        "steps": [
            "Log normal operating conditions",
            "Continue scheduled maintenance",
            "Monitor trend changes"
        ]
    },
    "Overheating": {
        "action": "Reduce load and check cooling system",
        "priority": "medium",
        "timeline": "24-48 hours",
        "steps": [
            "Reduce transformer load by 20%",
            "Inspect cooling fans and radiators",
            "Check oil level and quality",
            "Verify ambient temperature sensors"
        ]
    },
    "Winding Fault": {
        "action": "Perform winding resistance test",
        "priority": "high",
        "timeline": "12-24 hours",
        "steps": [
            "Schedule winding resistance test",
            "Check for short circuits",
            "Inspect tap changers",
            "Perform frequency response analysis"
        ]
    },
    "Insulation Degradation": {
        "action": "Schedule insulation testing",
        "priority": "medium",
        "timeline": "1-2 weeks",
        "steps": [
            "Perform insulation resistance test",
            "Conduct dissolved gas analysis",
            "Check moisture content",
            "Plan for maintenance"
        ]
    },
    "Core Fault": {
        "action": "Immediate inspection required",
        "priority": "high",
        "timeline": "24 hours",
        "steps": [
            "Isolate transformer for inspection",
            "Perform core ground test",
            "Check for core bolt insulation",
            "Analyze for hot spots"
        ]
    },
    "Partial Discharge": {
        "action": "EMERGENCY: Isolate transformer",
        "priority": "critical",
        "timeline": "Immediate",
        "steps": [
            "IMMEDIATELY isolate from grid",
            "Contact emergency maintenance team",
            "Perform PD location tests",
            "Prepare for major overhaul"
        ]
    }
}

# Sensor thresholds for anomaly detection
SENSOR_THRESHOLDS = {
    "Temperature_C": {"min": 20, "max": 105, "warning": 85, "critical": 95},
    "Vibration_g": {"min": 0, "max": 2.5, "warning": 1.2, "critical": 1.8},
    "OilPressure_psi": {"min": 30, "max": 70, "warning": 45, "critical": 35},
    "Load_pct": {"min": 0, "max": 120, "warning": 90, "critical": 105},
    "THD_Current_pct": {"min": 0, "max": 8, "warning": 5, "critical": 6.5},
    "InsulationResistance_MOhm": {"min": 100, "max": 10000, "warning": 200, "critical": 150}
}

# Pydantic models with validation
class PredictionRequest(BaseModel):
    features: Dict[str, float] = Field(..., description="Sensor readings for prediction")
    
    @validator('features')
    def validate_features(cls, v):
        """Validate feature values"""
        for key, value in v.items():
            if key in SENSOR_THRESHOLDS:
                thresholds = SENSOR_THRESHOLDS[key]
                if value < thresholds['min'] or value > thresholds['max']:
                    logger.warning(f"Feature {key} value {value} outside normal range")
        return v

class PredictionResponse(BaseModel):
    prediction: str
    fault_code: str
    confidence: float
    probabilities: Dict[str, float]
    timestamp: str
    severity: str
    severity_score: int
    severity_color: str
    description: str
    recommended_action: Dict[str, Any]
    sensor_anomalies: List[Dict[str, Any]]
    feature_importance: List[Dict[str, Any]]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    data_loaded: bool
    features_count: int
    model_accuracy: Optional[float]
    uptime_seconds: float
    timestamp: str
    cache_size: int
    total_predictions: int

class BatchPredictionRequest(BaseModel):
    samples: List[Dict[str, float]] = Field(..., description="List of feature sets for batch prediction")

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_time_ms: float
    average_confidence: float

# Initialize FastAPI with lifespan context
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting up Transformer Fault Detection API...")
    await startup_event()
    yield
    # Shutdown
    logger.info("Shutting down...")
    await shutdown_event()

app = FastAPI(
    title="Transformer Fault Detection API",
    description="Real-time transformer fault detection and monitoring system using machine learning",
    version="2.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan
)

# Get paths
BASE_DIR = Path(__file__).parent
PROJECT_ROOT = BASE_DIR.parent
TEMPLATES_DIR = PROJECT_ROOT / "frontend" / "templates"
STATIC_DIR = PROJECT_ROOT / "frontend" / "static"

# Create directories if they don't exist
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
(STATIC_DIR / "css").mkdir(exist_ok=True)
(STATIC_DIR / "js").mkdir(exist_ok=True)

# Mount static files
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    logger.info(f"Static files mounted from {STATIC_DIR}")

# Setup templates
if TEMPLATES_DIR.exists():
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    logger.info(f"Templates loaded from {TEMPLATES_DIR}")
else:
    templates = Jinja2Templates(directory=str(BASE_DIR))
    logger.warning(f"Templates directory not found, using {BASE_DIR}")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
model = None
scaler = None
data = None
feature_names = None
startup_time = None
prediction_cache = {}
prediction_counter = 0
rate_limit_tracker = {}

async def startup_event():
    """Load models and data on startup"""
    global model, scaler, data, feature_names, startup_time
    
    startup_time = time.time()
    
    try:
        # Check if files exist
        model_path = BASE_DIR / MODEL_PATH
        scaler_path = BASE_DIR / SCALER_PATH
        data_path = BASE_DIR / DATA_PATH
        
        if not model_path.exists():
            logger.error(f"Model file not found: {model_path}")
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        if not scaler_path.exists():
            logger.error(f"Scaler file not found: {scaler_path}")
            raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
        
        if not data_path.exists():
            logger.error(f"Data file not found: {data_path}")
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        # Load model and scaler
        logger.info("Loading model and scaler...")
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        data = pd.read_csv(data_path)
        
        # Store feature names
        if "FaultClass" in data.columns:
            feature_names = [col for col in data.columns if col != "FaultClass"]
        else:
            feature_names = data.columns.tolist()
        
        # Calculate model accuracy if possible
        if "FaultClass" in data.columns and hasattr(model, 'score'):
            X_test = data[feature_names].sample(n=1000)
            y_test = data.loc[X_test.index, "FaultClass"]
            X_scaled = scaler.transform(X_test)
            model_accuracy = model.score(X_scaled, y_test)
            logger.info(f"Model accuracy on sample: {model_accuracy:.2%}")
        
        logger.info(f"✅ Model loaded successfully")
        logger.info(f"✅ Scaler loaded successfully")
        logger.info(f"✅ Data loaded: {len(data):,} samples, {len(feature_names)} features")
        logger.info(f"📊 Features: {', '.join(feature_names[:5])}...")
        
    except Exception as e:
        logger.error(f"❌ Failed to load models/data: {str(e)}")
        raise

async def shutdown_event():
    """Cleanup on shutdown"""
    global prediction_cache
    logger.info("Cleaning up resources...")
    prediction_cache.clear()
    logger.info("Shutdown complete")

# Helper functions
def detect_sensor_anomalies(features: Dict[str, float]) -> List[Dict[str, Any]]:
    """Detect anomalies in sensor readings"""
    anomalies = []
    for sensor, value in features.items():
        if sensor in SENSOR_THRESHOLDS:
            thresholds = SENSOR_THRESHOLDS[sensor]
            if value > thresholds['critical']:
                anomalies.append({
                    "sensor": sensor,
                    "value": value,
                    "status": "critical",
                    "message": f"Critical: {value} exceeds critical threshold {thresholds['critical']}"
                })
            elif value > thresholds['warning']:
                anomalies.append({
                    "sensor": sensor,
                    "value": value,
                    "status": "warning",
                    "message": f"Warning: {value} exceeds warning threshold {thresholds['warning']}"
                })
            elif value < thresholds['min']:
                anomalies.append({
                    "sensor": sensor,
                    "value": value,
                    "status": "warning",
                    "message": f"Warning: {value} below minimum threshold {thresholds['min']}"
                })
    return anomalies

def get_feature_importance(features: Dict[str, float], prediction: int) -> List[Dict[str, Any]]:
    """Get feature importance for the prediction"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_imp = list(zip(feature_names, importances))
        sorted_imp = sorted(feature_imp, key=lambda x: x[1], reverse=True)[:10]
        
        # Add actual values
        result = []
        for name, importance in sorted_imp:
            result.append({
                "feature": name,
                "importance": round(float(importance) * 100, 2),
                "value": features.get(name, 0)
            })
        return result
    return []

def check_rate_limit(client_ip: str) -> bool:
    """Check if client has exceeded rate limit"""
    current_time = time.time()
    if client_ip in rate_limit_tracker:
        timestamps = rate_limit_tracker[client_ip]
        # Filter timestamps from last minute
        recent = [t for t in timestamps if current_time - t < 60]
        if len(recent) >= MAX_PREDICTIONS_PER_MINUTE:
            return False
        recent.append(current_time)
        rate_limit_tracker[client_ip] = recent
    else:
        rate_limit_tracker[client_ip] = [current_time]
    return True

# HTML Routes
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Dashboard page"""
    return templates.TemplateResponse("dashboard.html", {"request": request})

@app.get("/predict", response_class=HTMLResponse)
async def predict_page(request: Request):
    """Prediction page"""
    return templates.TemplateResponse("prediction.html", {
        "request": request,
        "features": feature_names if feature_names else [],
        "thresholds": SENSOR_THRESHOLDS
    })

# API Routes
@app.get("/api/random-sample")
async def random_sample(client_ip: str = "127.0.0.1"):
    """Get a random sample with fault prediction"""
    global model, scaler, data, prediction_counter
    
    if model is None or scaler is None or data is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded properly"
        )
    
    # Check rate limit
    if not check_rate_limit(client_ip):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Maximum {MAX_PREDICTIONS_PER_MINUTE} predictions per minute."
        )
    
    try:
        # Pick random row
        row = data.sample(1).iloc[0].copy()
        
        # Add small random noise for realism
        for col in row.index:
            if col != "FaultClass" and pd.api.types.is_numeric_dtype(row[col]):
                noise = random.uniform(0.98, 1.02)
                row[col] *= noise
        
        # Prepare features for prediction
        features = row.drop("FaultClass").values.reshape(1, -1)
        features_scaled = scaler.transform(features)
        
        # Predict fault
        pred = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0]
        confidence = round(float(proba[pred]) * 100, 1)
        prediction_label = FAULT_LABELS.get(pred, {}).get("name", "Unknown")
        fault_code = FAULT_LABELS.get(pred, {}).get("code", "UNK-001")
        
        # Get feature dictionary
        features_dict = row.drop("FaultClass").to_dict()
        
        # Detect anomalies
        anomalies = detect_sensor_anomalies(features_dict)
        
        # Get feature importance
        feature_importance = get_feature_importance(features_dict, pred)
        
        # Increment prediction counter
        prediction_counter += 1
        
        return {
            "features": features_dict,
            "actual_class": FAULT_LABELS.get(row["FaultClass"], {}).get("name", "Unknown"),
            "prediction": prediction_label,
            "fault_code": fault_code,
            "severity": FAULT_SEVERITY.get(prediction_label, {}).get("level", "unknown"),
            "severity_score": FAULT_SEVERITY.get(prediction_label, {}).get("score", 0),
            "severity_color": FAULT_SEVERITY.get(prediction_label, {}).get("color", "#6B7280"),
            "description": FAULT_DESCRIPTIONS.get(prediction_label, "No description available"),
            "recommended_action": FAULT_ACTIONS.get(prediction_label, {"action": "Contact maintenance team"}),
            "probability": confidence,
            "all_probabilities": {
                FAULT_LABELS[i]["name"]: round(float(prob) * 100, 1)
                for i, prob in enumerate(proba) if i in FAULT_LABELS
            },
            "feature_importance": feature_importance,
            "sensor_anomalies": anomalies,
            "timestamp": datetime.now().isoformat(),
            "prediction_id": hashlib.md5(f"{datetime.now()}{random.random()}".encode()).hexdigest()[:8]
        }
        
    except Exception as e:
        logger.error(f"Error in random_sample: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing sample: {str(e)}"
        )

@app.post("/api/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, client_ip: str = "127.0.0.1"):
    """Predict fault from provided features"""
    global model, scaler, feature_names, prediction_counter
    
    if model is None or scaler is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded"
        )
    
    # Check rate limit
    if not check_rate_limit(client_ip):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Maximum {MAX_PREDICTIONS_PER_MINUTE} predictions per minute."
        )
    
    # Check cache
    cache_key = hashlib.md5(json.dumps(request.features, sort_keys=True).encode()).hexdigest()
    if cache_key in prediction_cache:
        cache_time, cached_result = prediction_cache[cache_key]
        if time.time() - cache_time < CACHE_TTL:
            logger.info(f"Cache hit for prediction {cache_key}")
            return cached_result
    
    try:
        # Validate features
        missing_features = set(feature_names) - set(request.features.keys())
        if missing_features:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Missing features: {missing_features}"
            )
        
        # Convert to array in correct order
        features_array = np.array([request.features[feature] for feature in feature_names]).reshape(1, -1)
        
        # Scale and predict
        features_scaled = scaler.transform(features_array)
        pred = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0]
        confidence = round(float(proba[pred]) * 100, 1)
        prediction_label = FAULT_LABELS.get(pred, {}).get("name", "Unknown")
        fault_code = FAULT_LABELS.get(pred, {}).get("code", "UNK-001")
        
        # Detect anomalies
        anomalies = detect_sensor_anomalies(request.features)
        
        # Get feature importance
        feature_importance = get_feature_importance(request.features, pred)
        
        # Increment prediction counter
        prediction_counter += 1
        
        response = PredictionResponse(
            prediction=prediction_label,
            fault_code=fault_code,
            confidence=confidence,
            probabilities={
                FAULT_LABELS[i]["name"]: round(float(prob) * 100, 1)
                for i, prob in enumerate(proba) if i in FAULT_LABELS
            },
            timestamp=datetime.now().isoformat(),
            severity=FAULT_SEVERITY.get(prediction_label, {}).get("level", "unknown"),
            severity_score=FAULT_SEVERITY.get(prediction_label, {}).get("score", 0),
            severity_color=FAULT_SEVERITY.get(prediction_label, {}).get("color", "#6B7280"),
            description=FAULT_DESCRIPTIONS.get(prediction_label, "No description available"),
            recommended_action=FAULT_ACTIONS.get(prediction_label, {"action": "Contact maintenance team"}),
            sensor_anomalies=anomalies,
            feature_importance=feature_importance
        )
        
        # Cache the result
        prediction_cache[cache_key] = (time.time(), response)
        
        # Clean old cache entries
        if len(prediction_cache) > 100:
            current_time = time.time()
            prediction_cache = {k: v for k, v in prediction_cache.items() if current_time - v[0] < CACHE_TTL}
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )

@app.post("/api/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest, client_ip: str = "127.0.0.1"):
    """Batch prediction for multiple samples"""
    start_time = time.time()
    predictions = []
    total_confidence = 0
    
    for sample in request.samples[:50]:  # Limit batch size
        try:
            pred_request = PredictionRequest(features=sample)
            prediction = await predict(pred_request, client_ip)
            predictions.append(prediction)
            total_confidence += prediction.confidence
        except Exception as e:
            logger.error(f"Batch prediction error for sample: {e}")
            continue
    
    avg_confidence = total_confidence / len(predictions) if predictions else 0
    
    return BatchPredictionResponse(
        predictions=predictions,
        total_time_ms=(time.time() - start_time) * 1000,
        average_confidence=avg_confidence
    )

@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    global prediction_counter, startup_time
    
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "data_loaded": data is not None,
        "features_count": len(feature_names) if feature_names else 0,
        "model_accuracy": getattr(model, 'score', lambda: None)() if model else None,
        "uptime_seconds": time.time() - startup_time if startup_time else 0,
        "timestamp": datetime.now().isoformat(),
        "cache_size": len(prediction_cache),
        "total_predictions": prediction_counter
    }

@app.get("/api/features")
async def get_features():
    """Get list of expected features with thresholds"""
    return {
        "features": feature_names if feature_names else [],
        "count": len(feature_names) if feature_names else 0,
        "thresholds": SENSOR_THRESHOLDS
    }

@app.get("/api/statistics")
async def get_statistics():
    """Get basic statistics about the dataset"""
    if data is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    try:
        fault_counts = data["FaultClass"].value_counts().to_dict()
        fault_distribution = {
            FAULT_LABELS.get(k, {}).get("name", "Unknown"): int(v)
            for k, v in fault_counts.items()
        }
        
        # Calculate basic stats for numeric columns
        numeric_stats = {}
        for col in feature_names[:10]:  # Limit to first 10 features
            if col in data.columns:
                numeric_stats[col] = {
                    "mean": float(data[col].mean()),
                    "std": float(data[col].std()),
                    "min": float(data[col].min()),
                    "max": float(data[col].max())
                }
        
        return {
            "total_samples": len(data),
            "fault_distribution": fault_distribution,
            "features": list(data.columns),
            "feature_count": len(data.columns),
            "numeric_statistics": numeric_stats,
            "data_quality": {
                "missing_values": int(data.isnull().sum().sum()),
                "duplicates": int(data.duplicated().sum())
            }
        }
    except Exception as e:
        logger.error(f"Error getting statistics: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/alerts/{severity}")
async def get_alerts(severity: str = "all"):
    """Get recent alerts by severity"""
    # This would typically fetch from a database
    # For now, return simulated alerts
    alerts = []
    if severity in ["critical", "high", "all"]:
        alerts.append({
            "id": "ALT-001",
            "severity": "critical",
            "message": "Partial discharge detected in Unit 3",
            "timestamp": datetime.now().isoformat(),
            "resolved": False
        })
    if severity in ["high", "all"]:
        alerts.append({
            "id": "ALT-002",
            "severity": "high",
            "message": "Core fault detected in Unit 1",
            "timestamp": (datetime.now() - timedelta(hours=2)).isoformat(),
            "resolved": True
        })
    return {"alerts": alerts, "count": len(alerts)}

@app.get("/api/trends/{feature}")
async def get_trends(feature: str, hours: int = 24):
    """Get historical trends for a specific feature"""
    if feature not in feature_names:
        raise HTTPException(status_code=404, detail=f"Feature {feature} not found")
    
    # Simulate historical data
    timestamps = [(datetime.now() - timedelta(hours=i)).isoformat() for i in range(hours, 0, -1)]
    values = [random.uniform(50, 150) for _ in range(hours)]
    
    return {
        "feature": feature,
        "timestamps": timestamps,
        "values": values,
        "unit": SENSOR_THRESHOLDS.get(feature, {}).get("unit", "unknown")
    }

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
        access_log=True
    )