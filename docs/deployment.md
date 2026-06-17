# Deployment Instructions

## Local development

1. Create a Python 3 virtual environment.
2. Install dependencies from `requirements.txt`.
3. Install and start Ollama on your machine.
4. Pull the local embedding and generation models.
5. Launch the Streamlit app and upload documents. RAGLens indexes uploads automatically.

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
streamlit run app.py
```

The default local configuration is:

```bash
MODEL_PROVIDER=local
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL_ID=nomic-embed-text
OLLAMA_GENERATION_MODEL_ID=llama3.1:8b
```

## Fully local deployment options

- Run Streamlit directly on a laptop or workstation.
- Run Streamlit on an internal server and expose port `8501` only to your network.
- Run the app in Docker while Ollama runs on the host machine.
- Run both Streamlit and Ollama on the same offline machine after models are pulled.

For a completely offline environment, install dependencies and pull Ollama models while online, then copy the virtual environment/package cache and Ollama model data to the offline machine according to your internal process.

## Optional AWS prerequisites

Use these only if `MODEL_PROVIDER=bedrock`:

- Bedrock access approved for embedding and generation models
- IAM policy permitting `bedrock:InvokeModel`
- Network egress to Bedrock runtime endpoints
- Secure storage for enterprise documents
- Environment-variable or secrets-manager based configuration

## Container deployment

Example Dockerfile:

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:

```bash
docker build -t raglens .
docker run -p 8501:8501 --env-file .env raglens
```

If Ollama is running on the host, set `OLLAMA_BASE_URL` to the host address reachable from the container.

## ECS / Fargate

This is optional and not required for local-only usage.

1. Build and push the container image to ECR.
2. Create a task execution role with Bedrock permissions.
3. Configure CPU and memory based on ingestion load and expected concurrency.
4. Mount persistent storage if you want the FAISS index to survive task replacement.
5. Route secrets through AWS Secrets Manager or SSM Parameter Store.

## Production recommendations

- Store source documents on durable internal storage with scheduled ingestion
- Move metadata and evaluation artifacts into durable object storage
- Replace local FAISS with a shared vector layer if dataset size or multi-writer concurrency grows
- Add CI checks that run evaluation before deployment
- Send logs and metrics to your internal observability stack
