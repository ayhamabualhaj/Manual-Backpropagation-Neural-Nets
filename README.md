# 🧠 Manual Backpropagation & MLP Implementation from Scratch

## 📌 Overview
This repository contains a deep dive into the inner workings of Neural Networks. I built a Multilayer Perceptron (MLP) character-level language model and, most importantly, implemented the **entire backward pass (backpropagation) manually** from scratch. 

Instead of relying on PyTorch's magic `loss.backward()` (Autograd), I mathematically derived and coded the gradients for every single tensor in the computational graph to truly understand how learning happens under the hood.

## 🚀 Key Technical Achievements
* **Manual Gradient Derivation:** Calculated exact analytical derivatives for all operations, including Linear layers, Tanh activations, and character Embeddings.
* **Batch Normalization Backprop:** Successfully routed gradients through the complex computational graph of Batch Normalization, manually calculating `dbnvar`, `dbnmean`, `dbngain`, and `dbnbias`.
* **Cross-Entropy & Softmax Shortcut:** Implemented the mathematical optimization for combining Softmax and Cross-Entropy loss gradients (`dlogits = p - y`).
* **Broadcasting & Matrix Operations:** Mastered PyTorch broadcasting rules, matrix multiplications (`@`), and tensor transpositions to perfectly match native PyTorch gradients.
* **Gradient Verification:** Built custom testing functions (`torch.allclose`) to verify that every manual gradient perfectly matches PyTorch's Autograd values before turning Autograd off completely.

## 🛠️ Tech Stack
* **Language:** Python 3
* **Framework:** PyTorch (Used for tensor operations and mathematical verification, *not* for automated backprop).
* **Environment:** Jupyter Notebook

## 💡 Why This Project?
Writing backpropagation manually is often considered a "rite of passage" for Deep Learning engineers. This project represents a transition from treating Neural Networks as "black boxes" that use high-level APIs, to fundamentally understanding how loss gradients flow, how memory is managed, and how weights are actually updated.

---
*Note: This exercise and architecture are deeply inspired by Andrej Karpathy's excellent "Neural Networks: Zero to Hero" series (makemore).*****
