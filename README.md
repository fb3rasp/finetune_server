
# Multi-Dataset Fine-Tuning System

A comprehensive system for fine-tuning language models using multiple datasets with custom system prompts. Supports Llama, Gemma, and Qwen models with network-accessible MCP server for remote management via Claude Code.

## 🚀 Quick Start

### Option 1: MCP Server (Recommended for Network Access)

**On Training Server:**
```bash
# 1. Install dependencies
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart pyyaml psutil

# 2. Start MCP server (auto-generates secure config)
python start_mcp_server.py start --daemon

# 3. Check status and get credentials
python start_mcp_server.py status
```

**On Claude Code Laptop:**
```bash
# 1. Setup client connection
./setup_claude_client.sh
# Enter server IP and credentials from above

# 2. Use in Claude Code with natural language:
"Create a training job using the finetune server with multiple security datasets"
"Start training for my job and monitor progress"
"Test the trained model with a security question"
```

### Option 2: Local Training

```bash
# 1. Create example job and datasets
python example_usage.py

# 2. Train multi-dataset model
python finetune_multi.py --job-id security-expert-demo

# 3. Test trained model
python finetune_multi.py --job-id security-expert-demo --test-only

# 4. Export to Ollama
python export_to_ollama.py --model-path _jobs/security-expert-demo/final --model-name security-expert --job-id security-expert-demo
```

## 📋 Features

### Multi-Dataset Training
- **Combine multiple topic-specific datasets** into single training jobs
- **Dataset weighting** for balanced training across topics
- **Automatic validation** and statistics for all datasets
- **Job templates** for reusable configurations

### Model Support
- **Llama 3.2-1B-Instruct** with optimized LoRA settings
- **Gemma 3-1B-IT** with model-specific configurations
- **Qwen 2.5-1.5B-Instruct** with appropriate prompt templates

### Custom System Prompts
- **Embedded system prompts** integrated into training data
- **Model-specific formatting** (Llama/Gemma/Qwen chat templates)
- **Automatic prompt adaptation** for different model architectures

### Network Access (MCP Server)
- **HTTP/REST API** with authentication and SSL support
- **Claude Code integration** via Model Context Protocol
- **Real-time monitoring** with Server-Sent Events
- **15+ MCP tools** for complete workflow management

## 🏗️ Architecture

```
┌─────────────────────────────────────┐    ┌──────────────────────────────┐
│         Training Server             │    │       Client Laptop          │
│  ┌─────────────────────────────┐    │    │  ┌─────────────────────────┐ │
│  │    Multi-Dataset System     │    │    │  │      Claude Code        │ │
│  │  • Job Config Manager      │    │    │  │   • Natural Language   │ │
│  │  • Dataset Merger          │    │    │  │   • MCP Client          │ │
│  │  • Prompt Adapter          │◄───┼────┼─►│   • Real-time Updates   │ │
│  │  • Training Scripts        │    │    │  │   • All Workflow Ops   │ │
│  └─────────────────────────────┘    │    │  └─────────────────────────┘ │
│  ┌─────────────────────────────┐    │    └──────────────────────────────┘
│  │       MCP Server            │    │
│  │  • HTTP/SSE API            │    │    ┌──────────────────────────────┐
│  │  • Authentication          │    │    │       Other Clients          │
│  │  • Real-time Updates       │◄───┼────┤  • n8n Workflows            │
│  │  • 15+ Tools               │    │    │  • Custom Applications      │
│  └─────────────────────────────┘    │    │  • API Integration          │
└─────────────────────────────────────┘    └──────────────────────────────┘
```

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)
- 16GB+ RAM
- HuggingFace account (for model downloads)

### Environment Setup

```bash
# 1. Clone repository
git clone <repository-url>
cd fineTune_backup

# 2. Create virtual environment
conda create -n finetune-system python=3.10
conda activate finetune-system

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Install MCP server dependencies (for network access)
pip install fastapi uvicorn python-multipart pyyaml psutil

# 5. Set up authentication
echo "HUGGINGFACE_TOKEN=your_hf_token_here" > .env

# 6. Enable argument autocompletion (optional but recommended)
./setup_autocompletion.sh
```

### 🎯 Python Argument Autocompletion

**Quick Setup:**
```bash
# Automated setup
./setup_autocompletion.sh

# Restart terminal or reload shell config
source ~/.bashrc  # or ~/.zshrc
```

**What you get:**
- ✅ **`--model-p`** + TAB → **`--model-path`**
- ✅ **`--model`** + TAB → Shows available options (`--model-path`, `--model-name`, `--model-type`)
- ✅ **Smart file completion** for datasets, metadata files, and model paths
- ✅ **Model type completion** (llama, gemma, qwen)
- ✅ **Job ID completion** from existing jobs

**Examples:**
```bash
# File path completion
python qa_to_training_prompts.py --input _data/<TAB>
# Shows: _data/nzism_training_data.json, _data/digital_security.jsonl, etc.

# Model type completion  
python qa_to_training_prompts.py --model-type <TAB>
# Shows: llama, gemma, qwen

# System prompt file completion
python export_to_ollama.py --system-prompt-file _data/<TAB>
# Shows: _data/nzism_metadata.json, _data/security_metadata.json, etc.

# Job ID completion
python export_to_ollama.py --job-id <TAB>
# Shows: security-expert-demo, nzism-specialist-v1, etc.
```

**Manual Setup (if needed):**
```bash
pip install argcomplete
activate-global-python-argcomplete --user
echo 'eval "$(register-python-argcomplete python)"' >> ~/.bashrc
source ~/.bashrc
```

## 🎯 Usage Examples

### Converting Q&A Data to Training Format

Before training, convert your Q&A datasets to model-specific training prompts using `qa_to_training_prompts.py`:

**Basic Usage:**
```bash
# Convert with custom system prompt
python qa_to_training_prompts.py \
  --input questions.jsonl \
  --output training.json \
  --model-type llama \
  --system-prompt "You are a helpful security advisor."

# Convert with JSON metadata file
python qa_to_training_prompts.py \
  --input nzism_data.json \
  --output nzism-training.json \
  --model-type qwen \
  --system-prompt-file _data/nzism_metadata.json \
  --verbose
```

**JSON Metadata Format:**
```json
{
  "system-prompt": "You are a specialized security advisor with deep expertise in the New Zealand Information Security Manual (NZISM) April 2025 version. Your role is to provide authoritative guidance on NZISM controls, compliance, and implementation.",
  "document-summary": "The NZISM is the New Zealand Government's manual that provides essential security controls and processes...",
  "source_file": "_incoming/NZISM-Document-April-2025.pdf"
}
```

**Supported Input Formats:**
- **Q&A with Instruction/Response**: `### Instruction:\nQuestion\n### Response:\nAnswer`
- **Question/Answer format**: `Question: ...\nAnswer: ...`
- **User/Assistant format**: `User: ...\nAssistant: ...`
- **Auto-detection**: Works with both `.json` and `.jsonl` files regardless of extension

**Model-Specific Output:**

*Llama Format:*
```xml
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a security advisor...<|eot_id|><|start_header_id|>user<|end_header_id|>

What are password best practices?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

Use strong, unique passwords...<|eot_id|>
```

*Gemma Format:*
```xml
<start_of_turn>user
You are a security advisor...

What are password best practices?<end_of_turn>
<start_of_turn>model
Use strong, unique passwords...<end_of_turn>
```

*Qwen Format:*
```xml
<|im_start|>system
You are a security advisor...<|im_end|>
<|im_start|>user
What are password best practices?<|im_end|>
<|im_start|>assistant
Use strong, unique passwords...<|im_end|>
```

**Complete Conversion Example:**
```bash
# 1. Prepare your Q&A data (JSON or JSONL)
# 2. Create system prompt metadata
echo '{
  "system-prompt": "You are an expert in cybersecurity best practices.",
  "document-summary": "Comprehensive cybersecurity guidance and best practices."
}' > _data/security_metadata.json

# 3. Convert for each model type
python qa_to_training_prompts.py \
  --input _data/security_qa.jsonl \
  --output security-training.json \
  --model-type llama \
  --system-prompt-file _data/security_metadata.json \
  --verbose

# Output: security-training-llama.json (model name auto-appended)
```

### Creating Multi-Dataset Training Jobs

**Job Configuration (YAML):**
```yaml
job_id: "cybersecurity-expert-v1"
model_name: "cybersecurity-assistant-llama"
model_type: "llama"
system_prompt: "You are an expert cybersecurity consultant with deep knowledge of digital security, network security, and website security."

datasets:
  - file: "digital_security.jsonl"
    topic: "digital_security"
    weight: 1.0
  - file: "network_security.jsonl"
    topic: "network_security" 
    weight: 1.0
  - file: "website_security.jsonl"
    topic: "website_security"
    weight: 1.2  # Higher weight for emphasis

training_config:
  num_epochs: 3
  learning_rate: 2e-4
  per_device_train_batch_size: 2
```

**Via Python API:**
```python
from job_config_manager import JobConfigManager

job_manager = JobConfigManager()
job_data = {
    "job_id": "security-expert-v1",
    "model_name": "security-assistant",
    "model_type": "llama", 
    "system_prompt": "You are a cybersecurity expert...",
    "datasets": [
        {"file": "digital_security.jsonl", "topic": "digital_security", "weight": 1.0},
        {"file": "network_security.jsonl", "topic": "network_security", "weight": 1.2}
    ]
}

job_config = job_manager.create_job_config(job_data)
job_manager.save_job_config(job_config)
```

**Via Claude Code (with MCP server):**
```
Create a cybersecurity training job with ID 'security-expert-v1' using:
- Model type: llama  
- System prompt: "You are an expert cybersecurity consultant"
- Datasets: digital_security.jsonl (weight 1.0), network_security.jsonl (weight 1.2)
- Training: 3 epochs with learning rate 2e-4
```

### Training with finetune_unified.py

For single-dataset training with converted Q&A data:

**Basic Training:**
```bash
# Train Llama model with converted data
python finetune_unified.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --model-type llama \
  --dataset-path security-training-llama.json \
  --system-prompt "You are a cybersecurity expert." \
  --num-epochs 3 \
  --learning-rate 2e-4

# Train Gemma model
python finetune_unified.py \
  --model-name google/gemma-3-1b-it \
  --model-type gemma \
  --dataset-path security-training-gemma.json \
  --num-epochs 2 \
  --learning-rate 1e-4

# Train Qwen model  
python finetune_unified.py \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --model-type qwen \
  --dataset-path security-training-qwen.json \
  --num-epochs 3 \
  --learning-rate 3e-4
```

**Model-Specific Parameters:**
```bash
# Llama (recommended settings)
python finetune_unified.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --model-type llama \
  --dataset-path nzism-training-llama.json \
  --lora-r 16 \
  --lora-alpha 32 \
  --per-device-train-batch-size 4 \
  --num-epochs 3

# Gemma (memory-optimized settings)
python finetune_unified.py \
  --model-name google/gemma-3-1b-it \
  --model-type gemma \
  --dataset-path nzism-training-gemma.json \
  --lora-r 32 \
  --lora-alpha 16 \
  --per-device-train-batch-size 2 \
  --num-epochs 2

# Qwen (performance-optimized settings)
python finetune_unified.py \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --model-type qwen \
  --dataset-path nzism-training-qwen.json \
  --lora-r 64 \
  --lora-alpha 32 \
  --per-device-train-batch-size 4 \
  --num-epochs 3
```

**Advanced Training Options:**
```bash
# With validation and custom output directory
python finetune_unified.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --model-type llama \
  --dataset-path security-training-llama.json \
  --output-dir ./models/security-llama-v1 \
  --validation-split 0.1 \
  --save-steps 500 \
  --eval-steps 500 \
  --logging-steps 100 \
  --warmup-steps 100 \
  --max-length 2048 \
  --verbose

# Resume from checkpoint
python finetune_unified.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --model-type llama \
  --dataset-path security-training-llama.json \
  --resume-from-checkpoint ./models/security-llama-v1/checkpoint-1000
```

### Multi-Dataset Training and Testing

**Local Multi-Dataset Training:**
```bash
# Validate and prepare datasets
python finetune_multi.py --job-id security-expert-v1 --prepare-only

# Start training
python finetune_multi.py --job-id security-expert-v1

# Test trained model  
python finetune_multi.py --job-id security-expert-v1 --test-only --test-question "What are the best practices for password security?"
```

**Via Claude Code:**
```
Start training for job security-expert-v1
```

```  
Monitor the training progress for security-expert-v1
```

```
Test the security-expert-v1 model with question: "How do I secure my Wi-Fi network?"
```

### Model Export to Ollama

The export system automatically creates Ollama-compatible models with embedded system prompts.

**Basic Export (with system prompt integration):**
```bash
# Export from finetune_unified.py output
python export_to_ollama.py \
  --model-path ./fine_tuned_model \
  --model-name security-advisor-llama \
  --system-prompt "You are a cybersecurity expert with deep knowledge of security best practices."

# Export from multi-dataset job
python export_to_ollama.py \
  --model-path _jobs/security-expert-v1/final \
  --model-name security-expert \
  --job-id security-expert-v1

# Export with custom metadata
python export_to_ollama.py \
  --model-path ./models/nzism-specialist \
  --model-name nzism-advisor \
  --system-prompt-file _data/nzism_metadata.json \
  --description "NZISM specialist for New Zealand government security compliance"
```

**Advanced Export Options:**
```bash
# Export with custom Modelfile template
python export_to_ollama.py \
  --model-path ./fine_tuned_model \
  --model-name custom-model \
  --template-file custom_template.txt \
  --system-prompt "Custom system prompt" \
  --model-parameters "temperature 0.7 top_p 0.9 top_k 40"

# Export with specific Ollama installation
python export_to_ollama.py \
  --model-path ./fine_tuned_model \
  --model-name my-model \
  --ollama-path "/custom/path/to/ollama" \
  --verbose
```

**What the Export Creates:**

1. **Modelfile** with embedded system prompt:
```dockerfile
FROM ./ggml-model-q4_0.gguf

TEMPLATE """{{ if .System }}<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{{ .System }}<|eot_id|>{{ end }}{{ if .Prompt }}<|start_header_id|>user<|end_header_id|>

{{ .Prompt }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>

"""

SYSTEM """You are a cybersecurity expert with deep knowledge of security best practices."""

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER repeat_penalty 1.1
```

2. **GGUF conversion** (quantized model file)
3. **Ollama model registration**

**Using the Exported Model:**

```bash
# List available models
ollama list

# Run interactive chat
ollama run security-advisor-llama

# API usage
curl -X POST http://localhost:11434/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "model": "security-advisor-llama",
    "prompt": "What are the best practices for password security?",
    "stream": false
  }'

# Python API usage
import requests

response = requests.post('http://localhost:11434/api/generate', json={
    'model': 'nzism-advisor',
    'prompt': 'What are baseline controls in NZISM?',
    'stream': False
})
print(response.json()['response'])
```

**Model Testing after Export:**
```bash
# Test the exported model
python -c "
import subprocess
import json

# Test via Ollama API
result = subprocess.run([
    'curl', '-s', '-X', 'POST', 'http://localhost:11434/api/generate',
    '-H', 'Content-Type: application/json',
    '-d', json.dumps({
        'model': 'security-advisor-llama',
        'prompt': 'What is two-factor authentication?',
        'stream': False
    })
], capture_output=True, text=True)

response = json.loads(result.stdout)
print('Model Response:', response['response'])
"
```

**Troubleshooting Export Issues:**

```bash
# Check Ollama is running
ollama --version
systemctl status ollama  # On Linux

# Check model conversion
ls -la *.gguf

# Test model loading
ollama show security-advisor-llama

# Remove and re-create model if needed
ollama rm security-advisor-llama
python export_to_ollama.py --model-path ./fine_tuned_model --model-name security-advisor-llama --force
```

**Via Claude Code:**
```
Export the security-expert-v1 model to Ollama format with the embedded system prompt
```

**Complete End-to-End Example:**
```bash
# 1. Convert Q&A data
python qa_to_training_prompts.py \
  --input cybersec_qa.jsonl \
  --output training.json \
  --model-type llama \
  --system-prompt-file metadata.json

# 2. Train model
python finetune_unified.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --model-type llama \
  --dataset-path training-llama.json \
  --num-epochs 3

# 3. Export to Ollama
python export_to_ollama.py \
  --model-path ./fine_tuned_model \
  --model-name cybersec-advisor \
  --system-prompt-file metadata.json

# 4. Test in Ollama
ollama run cybersec-advisor
# Ask: "What are the main types of cyber threats?"
```

## 🌐 MCP Server Setup

The MCP (Model Context Protocol) server enables network access and Claude Code integration.

### Server Setup (Training Machine)

```bash
# 1. Start server with auto-generated secure configuration
python start_mcp_server.py start --daemon

# 2. Check status and get credentials
python start_mcp_server.py status
# Note down the API key and server URL

# 3. View configuration
cat mcp_config.yaml
```

### Client Setup (Claude Code Laptop)

**Automated Setup:**
```bash
# Copy setup script to client laptop
scp setup_claude_client.sh user@client-laptop:~/

# Run setup on client
./setup_claude_client.sh
# Follow prompts to enter server IP and credentials
```

**Manual Setup:**
```bash
# Add MCP server to Claude Code
claude mcp add finetune-server \
  --url "http://TRAINING_SERVER_IP:8080" \
  --header "X-API-Key=your-api-key-here" \
  --scope project

# Verify connection
claude mcp list
```

### MCP Server Management

```bash
# Server operations
python start_mcp_server.py start          # Start in foreground
python start_mcp_server.py start --daemon # Start as background service
python start_mcp_server.py stop           # Stop server
python start_mcp_server.py restart        # Restart server
python start_mcp_server.py status         # Show status and metrics
python start_mcp_server.py logs           # View recent logs

# Configuration management
python start_mcp_server.py config         # Show current configuration
python mcp_server_http.py --create-config # Generate new secure config
```

## 🔧 Available MCP Tools

When connected via Claude Code, you have access to:

| Tool | Description | Example Usage |
|------|-------------|---------------|
| `upload_dataset` | Upload training datasets | "Upload this cybersecurity Q&A dataset" |
| `list_datasets` | View all datasets | "Show me all available datasets" |
| `create_training_job` | Create job configurations | "Create a job for multi-domain training" |
| `validate_job_config` | Validate configurations | "Check if this job config is valid" |
| `preview_merged_dataset` | Preview merged data | "Show me a sample of the merged training data" |
| `start_training` | Execute training | "Start training for security-expert-v1" |
| `test_model` | Test trained models | "Test the model with a security question" |
| `list_trained_models` | View completed models | "Show me all trained models" |
| `delete_job` | Clean up jobs | "Delete the test-job and its files" |
| `list_templates` | Show job templates | "What job templates are available?" |
| `get_template` | Get template configs | "Show me the security_expert template" |

## 📊 Monitoring & Logging

### Server Monitoring
```bash
# Real-time status
python start_mcp_server.py status

# View logs  
python start_mcp_server.py logs --lines 100

# API documentation
# Open http://server-ip:8080/docs in browser
```

### Training Monitoring
```bash
# Job status
python -c "from job_config_manager import JobConfigManager; print(JobConfigManager().get_job_info('your-job-id'))"

# Training logs
cat _jobs/your-job-id/training_log.txt

# Model testing
python finetune_multi.py --job-id your-job-id --test-only
```

### Via Claude Code
```
Show me the status of all training jobs
```

```
Get detailed information about job security-expert-v1
```

```
List all trained models and their completion status
```

## 🔒 Security & Production

### Authentication
- **API Key authentication** (recommended for production)
- **Basic authentication** (username/password)
- **Automatic secure credential generation**

### SSL/HTTPS Setup
```bash
# Generate self-signed certificate (development)
openssl req -x509 -newkey rsa:4096 -keyout server-key.pem -out server-cert.pem -days 365 -nodes

# Update mcp_config.yaml
ssl_cert: "server-cert.pem"  
ssl_key: "server-key.pem"
```

### Firewall Configuration
```bash
# Ubuntu/Debian
sudo ufw allow 8080/tcp

# CentOS/RHEL
sudo firewall-cmd --permanent --add-port=8080/tcp
sudo firewall-cmd --reload
```

### Production Deployment
```bash
# Systemd service
sudo cp scripts/mcp-finetune.service /etc/systemd/system/
sudo systemctl enable mcp-finetune
sudo systemctl start mcp-finetune

# Docker deployment
docker build -t finetune-mcp .
docker run -d -p 8080:8080 -v $(pwd)/_data:/app/_data finetune-mcp
```

## 📋 Quick Reference

### Complete Workflow Commands

**1. Data Conversion & Training:**
```bash
# Convert Q&A to training format
python qa_to_training_prompts.py -i data.jsonl -o training.json -m llama -f metadata.json

# Train with finetune_unified.py
python finetune_unified.py --model-name meta-llama/Llama-3.2-1B-Instruct --model-type llama --dataset-path training-llama.json

# Export to Ollama
python export_to_ollama.py --model-path ./fine_tuned_model --model-name my-advisor --system-prompt-file metadata.json
```

**2. Multi-Dataset Workflow:**
```bash
# Create and run job
python finetune_multi.py --job-id security-v1
python export_to_ollama.py --model-path _jobs/security-v1/final --model-name security-expert --job-id security-v1
```

**3. Network/MCP Server:**
```bash
# Server setup
python start_mcp_server.py start --daemon
python start_mcp_server.py status

# Client setup  
./setup_claude_client.sh
```

### Supported Models & Settings

| Model | HuggingFace ID | LoRA Rank | LoRA Alpha | Batch Size | Epochs |
|-------|----------------|-----------|------------|------------|---------|
| **Llama 3.2-1B** | `meta-llama/Llama-3.2-1B-Instruct` | 16 | 32 | 4 | 3 |
| **Gemma 3-1B** | `google/gemma-3-1b-it` | 32 | 16 | 2 | 2 |  
| **Qwen 2.5-1.5B** | `Qwen/Qwen2.5-1.5B-Instruct` | 64 | 32 | 4 | 3 |

### Key File Locations

```
📁 Project Structure
├── qa_to_training_prompts.py    # Q&A → Training data converter
├── finetune_unified.py          # Single-dataset training  
├── finetune_multi.py           # Multi-dataset training
├── export_to_ollama.py         # Ollama model export
├── _data/                      # Input datasets & metadata
├── _jobs/                      # Multi-dataset job configs
└── fine_tuned_model/          # Training output (unified)
```

### Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| **CUDA out of memory** | Reduce `--per-device-train-batch-size` to 1-2 |
| **HuggingFace auth error** | Set `HUGGINGFACE_TOKEN` in `.env` file |
| **Ollama export fails** | Ensure Ollama is running: `ollama --version` |
| **MCP server won't start** | Check port 8080: `netstat -tlnp \| grep :8080` |
| **Model quality poor** | Increase epochs, check system prompt quality |

## 📚 Documentation

- **[MCP_SERVER_SETUP.md](MCP_SERVER_SETUP.md)** - Comprehensive server setup guide
- **[CLAUDE_CODE_CLIENT.md](CLAUDE_CODE_CLIENT.md)** - Client connection instructions  
- **[README_MULTI_DATASET.md](README_MULTI_DATASET.md)** - Detailed multi-dataset system documentation
- **[CLAUDE.md](CLAUDE.md)** - Development guide for Claude Code

## 🔧 Troubleshooting

### Common Issues

**Server won't start:**
```bash
# Check port availability
netstat -tlnp | grep :8080

# Check dependencies
python -c "import fastapi, uvicorn; print('MCP dependencies OK')"

# View detailed logs
python start_mcp_server.py logs
```

**Claude Code connection issues:**
```bash
# Test server connectivity
curl http://server-ip:8080/health

# Verify MCP configuration
claude mcp list

# Re-add server
claude mcp remove finetune-server
claude mcp add finetune-server --url "http://server-ip:8080" --header "X-API-Key=key"
```

**Training issues:**
```bash
# Check GPU availability
nvidia-smi

# Validate job configuration
python -c "from job_config_manager import JobConfigManager; print(JobConfigManager().validate_job_config(...))"

# Test with smaller dataset
python finetune_multi.py --job-id small-test-job --prepare-only
```

## 🎯 Migration from Legacy

### From Single-Dataset Scripts
1. Place JSONL files in `_data/` directory
2. Create job configuration using templates or `job_config_manager.py`
3. Use `finetune_multi.py` instead of legacy scripts

### From Local to Network
1. Install MCP dependencies: `pip install fastapi uvicorn python-multipart pyyaml psutil`
2. Start MCP server: `python start_mcp_server.py start --daemon`
3. Configure Claude Code client: `./setup_claude_client.sh`

## 🤝 Contributing

This system is modular and extensible:

- **New model types**: Add configurations to `finetune_unified.py`
- **Custom prompt formats**: Extend `PromptAdapter` class
- **Additional MCP tools**: Add to `mcp_server.py`
- **Export formats**: Extend `export_to_ollama.py`

## 📄 License

This project maintains compatibility with the original codebase license terms.

---

**Get started with the MCP server for the best experience - it enables powerful remote management of your entire fine-tuning workflow through Claude Code!** 🚀