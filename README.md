# Bank Churn Prediction API - MLOps Workshop

Complete MLOps project for deploying a Bank Churn Prediction API on Azure.

## 🎯 Project Overview

This project demonstrates a full MLOps pipeline including:
- Machine Learning model training (Random Forest)
- FastAPI REST API
- Docker containerization
- Azure deployment (Container Apps)
- CI/CD with GitHub Actions
- Monitoring with Application Insights
- Data drift detection

## 📁 Project Structure

```
bank-churn-mlops/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── models.py            # Pydantic models
│   └── drift_detect.py      # Drift detection logic
├── model/
│   └── churn_model.pkl      # Trained model
├── data/
│   └── bank_churn.csv       # Training dataset
├── tests/
│   └── test_api.py          # Unit tests
├── .github/
│   └── workflows/
│       └── ci-cd.yml        # CI/CD pipeline
├── Dockerfile               # Container definition
├── .dockerignore
├── requirements.txt         # Python dependencies
├── train_model.py          # Model training script
├── generate_data.py        # Dataset generation
├── drift_data_gen.py       # Production data with drift
└── README.md
```

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Docker Desktop
- Azure CLI
- Git
- Azure account with Azure for Students ($100 credit)

### Local Setup

1. **Clone and setup**
```bash
git clone https://github.com/yourusername/bank-churn-mlops.git
cd bank-churn-mlops
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. **Generate data and train model**
```bash
mkdir -p data model
python generate_data.py
python train_model.py
```

3. **Run API locally**
```bash
uvicorn app.main:app --reload --port 8000
# Visit http://localhost:8000/docs for Swagger UI
```

4. **Run tests**
```bash
pytest tests/ -v --cov=app
```

### Docker Deployment

```bash
# Build image
docker build -t bank-churn-api:v1 .

# Run container
docker run -d -p 8000:8000 --name churn-api bank-churn-api:v1

# Test
curl http://localhost:8000/health
```

### Azure Deployment

See the workshop documentation for complete Azure deployment steps including:
- Azure Container Registry setup
- Container Apps deployment
- Application Insights configuration
- GitHub Actions CI/CD setup

## 📊 API Endpoints

### Main Endpoints
- `GET /` - API information
- `GET /health` - Health check
- `POST /predict` - Single prediction
- `POST /predict/batch` - Batch predictions
- `POST /drift/check` - Check for data drift

### Example Request
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

## 🔧 Configuration

### GitHub Secrets Required
- `AZURE_CREDENTIALS` - Service principal credentials (JSON with 4 fields)
- `ACR_USERNAME` - Azure Container Registry username
- `ACR_PASSWORD` - Azure Container Registry password

### Environment Variables
- `MODEL_PATH` - Path to trained model (default: "model/churn_model.pkl")
- `APPLICATIONINSIGHTS_CONNECTION_STRING` - Application Insights connection

## 📈 Model Performance

Expected metrics:
- Accuracy: > 0.75
- Precision: > 0.70
- Recall: > 0.65
- F1 Score: > 0.70
- ROC AUC: > 0.80

## 🛠️ Development

### Adding New Features
1. Create feature branch
2. Implement changes
3. Add tests
4. Run `pytest tests/ -v`
5. Create pull request

### Monitoring
- View logs in Azure Portal
- Check Application Insights for metrics
- Monitor drift detection reports

## 🧹 Cleanup

To avoid Azure costs:
```bash
az group delete --name rg-mlops-bank-churn --yes --no-wait
```

## 📚 Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Azure Container Apps](https://learn.microsoft.com/azure/container-apps/)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Workshop Full Documentation](https://nevermind78.github.io/mlops-workshop-docs/)

## 🤝 Contributing

This is a workshop project. Feel free to fork and experiment!

## 📄 License

Educational project for MLOps workshop purposes.

---

**Workshop Version**: 1.0  
**Last Updated**: November 2025
