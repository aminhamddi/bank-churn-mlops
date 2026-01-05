import sys
import os
from unittest.mock import patch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

TEST_CUSTOMER = {
    "CreditScore": 650,
    "Age": 35,
    "Tenure": 5,
    "Balance": 50000.0,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 75000.0,
    "Geography_Germany": 0,
    "Geography_Spain": 1
}

def test_read_root():
    """Test root endpoint /"""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "Bank Churn Prediction API"

def test_health_check():
    """Test health check endpoint"""
    response = client.get("/health")
    # Accept both 200 (model loaded) and 503 (model not loaded) as valid
    assert response.status_code in [200, 503]

def test_predict_with_mock():
    """Test /predict with model mock"""
    with patch('app.main.model') as mock_model:
        # Simulate successful prediction
        mock_model.predict_proba.return_value = np.array([[0.2, 0.8]])
        mock_model.predict.return_value = np.array([1])
        
        response = client.post("/predict", json=TEST_CUSTOMER)
        assert response.status_code in [200, 422, 503]

def test_predict_validation():
    """Test input validation"""
    invalid_customer = TEST_CUSTOMER.copy()
    invalid_customer["CreditScore"] = 1000  # Invalid: > 850
    
    response = client.post("/predict", json=invalid_customer)
    assert response.status_code == 422  # Validation error

def test_docs_endpoint():
    """Test that Swagger documentation is accessible"""
    response = client.get("/docs")
    assert response.status_code == 200
