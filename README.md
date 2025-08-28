# Fine-Tuning Language Models with LoRA

This repository contains a Jupyter notebook for fine-tuning language models using Parameter-Efficient Fine-Tuning (PEFT) techniques, specifically LoRA (Low-Rank Adaptation). The notebook demonstrates how to fine-tune a DistilGPT-2 model on the WikiText dataset.

## 🚀 Features

- **4-bit Quantization**: Uses BitsAndBytes for memory-efficient model loading
- **LoRA Fine-tuning**: Implements Parameter-Efficient Fine-Tuning to reduce computational costs
- **Quick Training**: Optimized for rapid experimentation with limited data samples
- **Hugging Face Integration**: Built on top of the Transformers library ecosystem

## 📋 Prerequisites

Before running this notebook, ensure you have the following installed:

```bash
pip install transformers accelerate datasets bitsandbytes peft torch
```

## 🏗️ Architecture

The project uses:
- **Base Model**: DistilGPT-2 (a distilled version of GPT-2)
- **Fine-tuning Method**: LoRA (Low-Rank Adaptation)
- **Dataset**: WikiText-2-raw-v1 (limited to 500 samples for quick training)
- **Quantization**: 4-bit quantization for memory efficiency

## 📖 Notebook Structure

### 1. Installation & Setup
- Installs required dependencies
- Sets up the environment

### 2. Model & Tokenizer Loading
- Loads DistilGPT-2 tokenizer and model
- Configures 4-bit quantization for memory efficiency
- Sets up device mapping for GPU acceleration

### 3. Dataset Preparation
- Loads WikiText dataset
- Tokenizes text data with proper padding
- Handles pad token configuration

### 4. LoRA Configuration
- Sets up LoRA parameters:
  - Rank (r): 8
  - Alpha: 32
  - Target modules: attention layers
  - Dropout: 0.1

### 5. Training Setup
- Configures training arguments
- Sets up data collator
- Initializes Trainer with LoRA-adapted model

### 6. Model Training
- Trains the model for 1 epoch
- Uses mixed precision training (fp16)
- Logs training progress

### 7. Inference & Comparison
- Generates text with both baseline and fine-tuned models
- Compares outputs to demonstrate fine-tuning effects

## 🎯 Key Parameters

- **Training Epochs**: 1
- **Batch Size**: 2 (per device)
- **Learning Rate**: 2e-4
- **Max Sequence Length**: 128
- **LoRA Rank**: 8
- **LoRA Alpha**: 32

## 💾 Output

The training process saves results to the `./results` directory and generates:
- Fine-tuned model weights
- Training logs
- Model checkpoints

## 🔧 Customization

You can modify the following parameters for your use case:
- **Model**: Change `model_name` to use different base models
- **Dataset**: Modify the dataset loading section
- **LoRA Config**: Adjust rank, alpha, and target modules
- **Training**: Modify batch size, learning rate, and epochs

## 📊 Performance Notes

- The notebook is optimized for quick experimentation
- Uses only 500 samples from WikiText for faster training
- 4-bit quantization significantly reduces memory usage
- LoRA reduces the number of trainable parameters

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Hugging Face for the Transformers library
- Microsoft for the LoRA technique
- The open-source AI community

---

**Note**: This notebook is designed for educational and research purposes. For production use, consider using larger datasets and more extensive hyperparameter tuning.
