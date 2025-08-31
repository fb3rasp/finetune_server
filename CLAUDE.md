# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a comprehensive LLM fine-tuning system supporting multi-dataset training with custom system prompts. The system supports Llama, Gemma, and Qwen models using LoRA (Low-Rank Adaptation) techniques. It includes both local training capabilities and network-accessible MCP (Model Context Protocol) server for remote management via Claude Code.

## Key Files and Architecture

### Core Training Scripts
- `finetune_unified.py` - Original unified training script supporting Llama, Gemma, and Qwen models
- `finetune_multi.py` - **Enhanced multi-dataset training script** with job configuration system
- `finetune-llama.py` - Legacy single-model training with HuggingFace authentication
- `finetune.py` - Legacy basic training with quantization fallback

### Multi-Dataset System
- `job_config_manager.py` - **Job configuration management** with validation and templates
- `dataset_merger.py` - **Multi-dataset merging** with validation, weighting, and statistics
- `prompt_adapter.py` - **Model-specific prompt formatting** and system prompt integration
- `example_usage.py` - Complete demonstration of multi-dataset workflow

### Network Interface (MCP Server)
- `mcp_server.py` - **Stdio-based MCP server** for Claude Code integration
- `mcp_server_http.py` - **HTTP/SSE MCP server** for network access with authentication
- `start_mcp_server.py` - **Server management system** with daemon mode and monitoring
- `mcp_config.yaml` - MCP server configuration (authentication, SSL, CORS)

### Data Management
- `_data/` - Training datasets directory (supports multiple JSONL files per job)
- `_jobs/` - Job configurations and outputs
  - `{job_id}/job_config.yaml` - Job configuration
  - `{job_id}/merged_dataset.jsonl` - Merged multi-dataset training data
  - `{job_id}/formatted_dataset.jsonl` - Model-specific formatted training data
  - `{job_id}/final/` - Trained model adapter
- `_jobs/templates/` - Reusable job templates (security_expert.yaml, policy_chatbot.yaml)

### Model Export and Testing
- `chat.py` - Interactive chat interface for testing trained models
- `export_to_ollama.py` - **Enhanced Ollama export** with system prompt integration
- Legacy files moved to `_trash/` directory

## Common Development Commands

### Environment Setup
```bash
# Install core dependencies
pip install -r requirements.txt

# Install additional MCP server dependencies
pip install fastapi uvicorn python-multipart pyyaml psutil
```

### Multi-Dataset Training Workflow
```bash
# 1. Create example datasets and job configuration
python example_usage.py

# 2. Validate and prepare job
python finetune_multi.py --job-id security-expert-demo --prepare-only

# 3. Start training
python finetune_multi.py --job-id security-expert-demo

# 4. Test trained model
python finetune_multi.py --job-id security-expert-demo --test-only

# 5. Export to Ollama with system prompt
python export_to_ollama.py --model-path _jobs/security-expert-demo/final --model-name security-expert --job-id security-expert-demo
```

### MCP Server Operation
```bash
# Start MCP server with auto-generated configuration
python start_mcp_server.py start --daemon

# Check server status
python start_mcp_server.py status

# View server logs
python start_mcp_server.py logs

# Stop server
python start_mcp_server.py stop
```

### Network Setup for Remote Access
```bash
# On training server: Start HTTP MCP server
python start_mcp_server.py start --daemon

# On client laptop: Setup Claude Code connection
./setup_claude_client.sh
```

### Legacy Single-Dataset Training
```bash
python finetune_unified.py --model-name meta-llama/Llama-3.2-1B-Instruct --model-type llama
python chat.py  # Interactive chat with trained model
```

## Technical Architecture

### Supported Models
- **Llama 3.2-1B-Instruct**: `meta-llama/Llama-3.2-1B-Instruct`
- **Gemma 3-1B-IT**: `google/gemma-3-1b-it`  
- **Qwen 2.5-1.5B-Instruct**: `Qwen/Qwen2.5-1.5B-Instruct`

### Multi-Dataset Training System
- **Job-based Configuration**: YAML-based job definitions with validation
- **Dataset Merging**: Combine multiple topic-specific datasets with weighting
- **System Prompt Integration**: Custom system prompts embedded in training data
- **Model-Specific Formatting**: Automatic prompt adaptation for Llama/Gemma/Qwen formats
- **Validation & Statistics**: Comprehensive dataset validation and preview capabilities

### Fine-tuning Method
- **LoRA (Low-Rank Adaptation)** via PEFT with model-specific configurations:
  - Llama: rank=16, alpha=32, batch_size=4
  - Gemma: rank=32, alpha=16, batch_size=2  
  - Qwen: rank=64, alpha=32, batch_size=4
- **4-bit QLoRA** using BitsAndBytesConfig with automatic fallback
- **Framework**: HuggingFace Transformers + TRL (SFTTrainer)

### Network Interface (MCP Server)
- **HTTP/REST API**: FastAPI-based server with authentication
- **Server-Sent Events**: Real-time job status updates
- **Authentication**: API key and basic auth support
- **CORS & SSL**: Cross-origin support with HTTPS capability
- **Claude Code Integration**: Native MCP protocol support

### Data Format Evolution
The system supports multiple data formats with automatic conversion:

**Multi-Dataset Job Configuration**:
```yaml
job_id: "security-expert-v1"
model_name: "cybersecurity-assistant"
model_type: "llama"
system_prompt: "You are an expert cybersecurity consultant..."
datasets:
  - file: "digital_security.jsonl"
    topic: "digital_security"
    weight: 1.0
  - file: "network_security.jsonl" 
    topic: "network_security"
    weight: 1.2
```

**Model-Specific Training Format** (automatically generated):
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are an expert cybersecurity consultant...<|eot_id|><|start_header_id|>user<|end_header_id|>

What are password best practices?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

Here are the key password best practices...<|eot_id|>
```

## Dependencies

### Core Training Dependencies
Key packages from requirements.txt:
- torch>=2.1.0 (with CUDA support)
- transformers==4.41.2
- peft==0.10.0 (LoRA implementation)
- trl==0.8.6 (SFTTrainer)
- bitsandbytes>=0.41.0 (quantization)
- accelerate==0.30.1 (distributed training)
- datasets>=2.0.0 (dataset loading)

### Multi-Dataset System Dependencies
- pyyaml>=6.0 (job configuration)
- pydantic>=2.0 (data validation)

### MCP Server Dependencies  
- fastapi>=0.104.0 (HTTP API)
- uvicorn>=0.24.0 (ASGI server)
- python-multipart>=0.0.6 (file uploads)
- psutil>=5.9.0 (process management)

## Authentication and Configuration

### HuggingFace Authentication
- `HUGGINGFACE_TOKEN` in `.env` file for model downloads
- Required for Llama and Gemma models
- Optional for Qwen models (publicly available)

### MCP Server Configuration
- `mcp_config.yaml` - Server settings, authentication, SSL
- Auto-generated secure credentials on first run
- API key and basic authentication support
- HTTPS/SSL certificate configuration

### Environment Configuration
- `config.env` - Training parameters and model defaults
- `.env` - Sensitive credentials (HuggingFace token)
- Job-specific configurations in `_jobs/{job_id}/job_config.yaml`

## Claude Code Integration

The MCP server enables Claude Code to manage the entire fine-tuning workflow:

### Available MCP Tools
- `upload_dataset` - Upload training datasets with metadata
- `list_datasets` - View uploaded datasets  
- `create_training_job` - Define multi-dataset training jobs
- `validate_job_config` - Validate job configurations
- `preview_merged_dataset` - Preview merged training data
- `start_training` - Execute training jobs
- `test_model` - Test trained models
- `list_trained_models` - View completed models
- `delete_job` - Clean up jobs and files

### Usage from Claude Code
Once MCP server is configured, use natural language:
```
"Create a training job called 'security-expert-v1' using llama model with system prompt 'You are a cybersecurity expert' and datasets digital_security.jsonl, network_security.jsonl"

"Start training for job security-expert-v1"

"Test the security-expert-v1 model with question: What are password best practices?"
```

## Migration from Legacy System

### From Single-Dataset to Multi-Dataset
1. **Convert data**: Place JSONL files in `_data/` directory
2. **Create job config**: Use `job_config_manager.py` or templates
3. **Use new training script**: `finetune_multi.py` instead of legacy scripts

### From Local to Network Access
1. **Install MCP dependencies**: `pip install fastapi uvicorn python-multipart pyyaml psutil`
2. **Start MCP server**: `python start_mcp_server.py start --daemon`
3. **Configure Claude Code**: Use `setup_claude_client.sh` on client laptop

### Legacy Files Location
Older implementations moved to `_trash/` directory:
- Original policy data processing scripts
- Single-model training scripts  
- Validation utilities

The system maintains backward compatibility while providing enhanced multi-dataset and network capabilities.