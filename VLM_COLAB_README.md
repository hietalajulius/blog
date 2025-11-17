# Vision Language Model Enhanced Oriented Bounding Box Detection

This Google Colab notebook enhances the Oriented Bounding Box detection with **free Vision Language Models** for advanced image understanding!

## Features

### 1. Oriented Bounding Box Detection
- Detects objects with rotated/oriented bounding boxes using Detectron2
- Works with custom datasets annotated in LabelMe format
- Supports DOTA, COCO, and custom datasets

### 2. Vision Language Understanding (NEW!)
- **Image Captioning**: Automatically generates descriptions of the entire scene
- **Object Descriptions**: Detailed descriptions of each detected object
- **Interactive Q&A**: Ask questions about the image and get AI-powered answers
- **Batch Processing**: Process multiple images with rich annotations

## Free Models Used

All models are **completely free** and run on Google Colab's free GPU:

| Model | Purpose | Size | Speed |
|-------|---------|------|-------|
| **BLIP-2** | Vision-Language Understanding | 2.7B params | Medium |
| **Moondream** (optional) | Lightweight VLM | 1.6B params | Fast |
| **Detectron2** | Oriented Bbox Detection | Varies | Fast-Medium |

## Quick Start

### Option 1: Open in Google Colab

1. Upload the notebook `VLM_Enhanced_OBB_Detection.ipynb` to Google Colab
2. Or click: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HayLahav/Oriented_BoundingBox_Detectron2/blob/main/VLM_Enhanced_OBB_Detection.ipynb)

3. Enable GPU:
   - Click `Runtime` → `Change runtime type`
   - Select `GPU` (T4 or better)
   - Click `Save`

4. Run all cells in order!

### Option 2: Local Setup (Advanced)

```bash
# Clone the repository
git clone https://github.com/HayLahav/Oriented_BoundingBox_Detectron2.git
cd Oriented_BoundingBox_Detectron2

# Install dependencies
pip install torch torchvision
pip install 'git+https://github.com/facebookresearch/detectron2.git'
pip install transformers accelerate pillow opencv-python numpy

# Open the notebook
jupyter notebook VLM_Enhanced_OBB_Detection.ipynb
```

## Usage Examples

### Example 1: Basic Detection with VLM Enhancement

```python
# Initialize VLM
vlm = VisionLanguageModel(model_type="blip2")

# Create detector
detector = VLMEnhancedOBBDetector(
    config_file="detectron2/rotated_bbox_config.yaml",
    weights_file="model_final.pth",
    vlm_model=vlm,
    threshold=0.5
)

# Run detection
result = detector.predict("image.jpg", use_vlm=True)

# Visualize
detector.visualize(result, show_vlm_info=True)
```

**Output:**
- Oriented bounding boxes on detected objects
- Overall image caption
- Detailed description of each detected object
- Confidence scores

### Example 2: Interactive Question Answering

```python
# Ask questions about the image
questions = [
    "What is the main activity in this image?",
    "What time of day is it?",
    "Are there any safety concerns?",
    "How many people are visible?"
]

result = detector.predict(
    "image.jpg",
    use_vlm=True,
    answer_questions=questions
)

# View Q&A results
for q, a in result['qa_results'].items():
    print(f"Q: {q}")
    print(f"A: {a}\n")
```

### Example 3: Batch Processing

```python
# Process an entire directory
results = process_image_directory(
    image_dir="test_images/",
    detector=detector,
    output_dir="results/"
)

# Results saved to:
# - results/image1_result.jpg (visualization)
# - results/image2_result.jpg (visualization)
# - results/results.json (all detections and descriptions)
```

### Example 4: Use Lighter Model (Moondream)

```python
# For faster processing on limited resources
vlm = VisionLanguageModel(model_type="moondream")

detector = VLMEnhancedOBBDetector(
    config_file="detectron2/rotated_bbox_config.yaml",
    weights_file="model_final.pth",
    vlm_model=vlm
)
```

## Training Your Own Model

### 1. Prepare Dataset

Annotate images using [LabelMe](https://github.com/wkentaro/labelme):

```bash
# Install LabelMe
pip install labelme

# Annotate images (creates JSON files with polygon annotations)
labelme image_folder/
```

### 2. Convert to Detectron2 Format

```python
from detectron2.utils import labelme_directory_to_detectron_dataset

# Convert annotations
dataset_dict = labelme_directory_to_detectron_dataset("path/to/labelme/dataset")

# Register dataset
from detectron2.data import DatasetCatalog, MetadataCatalog
DatasetCatalog.register("my_dataset", lambda: dataset_dict)
MetadataCatalog.get("my_dataset").set(thing_classes=["ship", "car", "building"])
```

### 3. Train

See the full training code in the notebook or use the existing training scripts:

```python
# See train_rotated_bbox.py in the repository
# Training is covered in Section 6 of the notebook
```

## Use Cases

### Aerial/Satellite Imagery
- Ship detection in harbors
- Vehicle detection in parking lots
- Building/infrastructure analysis
- Agricultural field monitoring

### Document Analysis
- Text detection at various orientations
- Form field detection
- Table extraction

### Industrial Applications
- Part detection on assembly lines
- Defect detection
- Inventory management

### Robotics
- Object grasping planning
- Scene understanding
- Navigation assistance

## Features Breakdown

| Feature | Traditional OBB | With VLM Enhancement |
|---------|----------------|---------------------|
| Object Detection | ✅ | ✅ |
| Rotated Bounding Boxes | ✅ | ✅ |
| Image Captioning | ❌ | ✅ |
| Object Descriptions | ❌ | ✅ |
| Question Answering | ❌ | ✅ |
| Context Understanding | ❌ | ✅ |
| Natural Language Output | ❌ | ✅ |

## Performance Tips

### For Faster Processing
1. Use Moondream instead of BLIP-2
2. Reduce detection threshold to get fewer detections
3. Disable VLM for real-time applications
4. Use smaller image sizes

### For Better Quality
1. Use BLIP-2 for more detailed descriptions
2. Lower detection threshold for more detections
3. Craft specific questions for targeted information
4. Use high-resolution images

## Troubleshooting

### Out of Memory Error
```python
# Solution 1: Use lighter model
vlm = VisionLanguageModel(model_type="moondream")

# Solution 2: Process images one at a time
# Don't batch too many images

# Solution 3: Restart runtime and clear cache
import torch
torch.cuda.empty_cache()
```

### Slow Performance
```python
# Enable mixed precision
cfg.MODEL.DEVICE = "cuda"
# Use float16 for VLM (already enabled by default)
```

### CUDA Out of Memory
- Restart Colab runtime
- Use smaller batch size
- Process images sequentially
- Reduce image resolution

## Cost Breakdown

| Component | Cost |
|-----------|------|
| Google Colab (free tier) | $0 |
| BLIP-2 Model | $0 (open source) |
| Moondream Model | $0 (open source) |
| Detectron2 | $0 (open source) |
| **TOTAL** | **$0** |

**No API keys, no subscriptions, no hidden costs!**

## Advanced: Extend the Notebook

### Add Custom VLM Prompts

```python
# Modify the generate_caption method
custom_prompt = "Describe this image focusing on safety and security aspects:"
caption = vlm.generate_caption(image, prompt=custom_prompt)
```

### Integrate Other Models

```python
# You can integrate other free VLMs:
# - InstructBLIP
# - LLaVA (requires more setup)
# - CogVLM
# - Qwen-VL

# Example with custom model
from transformers import AutoProcessor, AutoModelForVision2Seq
processor = AutoProcessor.from_pretrained("your-model")
model = AutoModelForVision2Seq.from_pretrained("your-model")
```

### Export to Different Formats

```python
# Export to COCO format
# Export to YOLO format
# Export to CSV
# See the notebook for examples
```

## Citation

If you use this work, please cite:

```bibtex
@software{vlm_enhanced_obb,
  title={Vision Language Model Enhanced Oriented Bounding Box Detection},
  author={Enhanced by AI Assistant},
  year={2025},
  url={https://github.com/HayLahav/Oriented_BoundingBox_Detectron2}
}
```

Original Detectron2 OBB implementation by Julius Hietala.

## License

This project follows the original repository's license. All VLM models have their own licenses:
- BLIP-2: BSD-3-Clause License
- Moondream: Apache 2.0 License
- Detectron2: Apache 2.0 License

## Support

For issues or questions:
1. Check the notebook's troubleshooting section
2. Review Detectron2 documentation
3. Check BLIP-2/Moondream documentation
4. Open an issue in the repository

## What's Next?

- [ ] Add support for LLaVA model
- [ ] Implement object tracking with VLM
- [ ] Add video processing support
- [ ] Create REST API wrapper
- [ ] Fine-tune VLM on specific domains

---

**Happy Detecting! 🚀**

Made with ❤️ using free and open-source AI models
