# An Integrated Machine Learning Model for Accurate Stroke Diagnosis Using CT Neuroimages

This repository contains the official implementation of our final-year major project: a multimodal machine learning framework designed to automate, accelerate, and enhance the accuracy of acute stroke diagnosis using medical imaging and clinical data.

##  Project Overview
Manual interpretation of brain CT scans under emergency conditions is highly time-sensitive and susceptible to inter-observer variability. This project introduces an advanced multimodal deep learning framework that integrates:
1. **CT Neuroimaging Analysis:** Combines **EfficientNet** for capturing fine-grained local anatomical anomalies and **Vision Transformers (ViT)** for learning global structural brain patterns.
2. **Clinical EHR Modeling:** Utilizes **Graph Neural Networks (GNNs)** and **TabTransformers** to analyze clinical variables (e.g., blood pressure, glucose levels, age) and model non-linear interactions.
3. **Biochemical Biomarkers:** Integrates ferroptosis- and inflammation-related indicators to capture molecular-level risk factors.

A **Cross-Modal Attention Fusion Layer** dynamically weights these streams to classify the status into three categories: **Ischemic Stroke, Hemorrhagic Stroke, or Normal**.

---

## Tech Stack
* **Frontend:** HTML, CSS, Bootstrap
* **Backend Framework:** Flask (Python)
* **Machine Learning & Deep Learning Libraries:** PyTorch / TensorFlow, Scikit-Learn, NumPy, Pandas

---

## Model Performance Summary
Our hybrid models achieved outstanding classification accuracy across both image-based and tabular modalities:

* **EfficientNet / Vision Transformer (ViT):** ~97.7% accuracy on CT Neuroimages
* **TabTransformer:** ~94.0% accuracy on structured EHR data
* **Graph Neural Network (GNN):** ~89.0% accuracy on relational clinical data

---

##  Project Team
* **C. Rajya Lakshmi**
* **K. Lekha**
* **K. Lavanya Kumari**
* **M. Sai Tharun**

**Guided By:** Dr. B. Rama Subbaiah (M.Tech, Ph.D.), Department of Computer Science and Engineering, Rajeev Gandhi Memorial College of Engineering & Technology (RGMCET).
