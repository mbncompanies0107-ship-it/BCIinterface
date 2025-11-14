# Neuro-Symbolic Emotion Classifier

A production-ready system that transforms raw EEG signals into explainable emotional insights through a modular microservice architecture. Combines deep neural networks for feature extraction with symbolic reasoning for interpretability, specifically designed for mental health applications.

## System Architecture

```
Raw EEG → Preprocessing Service → Neural Feature Extractor → Symbolic Reasoning Engine → API Gateway → Frontend Dashboard
```

## Services Overview

- **EEG Acquisition Service**: Ingest raw EEG data from various devices
- **Signal Preprocessing Service**: Clean and prepare EEG signals with filtering and artifact removal
- **Neural Feature Extractor**: CNN-LSTM model for emotion classification and embeddings
- **Symbolic Reasoning Engine**: Knowledge graph with rule-based explainable reasoning
- **API Gateway**: Unified interface with authentication and service orchestration
- **Frontend Dashboard**: Real-time visualization and monitoring interface

## Technology Stack

- **Neural Networks**: PyTorch with TorchServe
- **API Layer**: FastAPI
- **Frontend**: Next.js with TypeScript
- **Streaming**: Apache Kafka
- **Databases**: PostgreSQL, Neo4j, Redis
- **Infrastructure**: Docker, Kubernetes

## Quick Start

1. **Clone and Setup**
   ```bash
   git clone <repository>
   cd BCIinterface
   ```

2. **Build All Services**
   ```bash
   docker-compose build
   ```

3. **Launch Infrastructure**
   ```bash
   docker-compose up -d postgres neo4j redis kafka
   ```

4. **Start Services**
   ```bash
   docker-compose up -d
   ```

5. **Access Dashboard**
   - Frontend: http://localhost:3000
   - API Gateway: http://localhost:8000
   - API Docs: http://localhost:8000/docs

## Development

Each service is independently deployable and can be developed in isolation:

```bash
# Start individual service
cd services/<service_name>
python -m uvicorn main:app --reload --port <port>

# Run tests
pytest tests/

# Type checking
mypy .
```

## Documentation

- [API Documentation](docs/api.md)
- [Model Architecture](docs/models.md)
- [Deployment Guide](docs/deployment.md)
- [Development Guide](docs/development.md)

## License

MIT License - see LICENSE file for details.