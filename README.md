Multilingual Cyberbullying Detection using BERT

This project implements a cyberbullying detection system for multilingual social media conversations (English, Hindi, and Hinglish) using BERT (bert-base-multilingual-cased).
It applies Natural Language Processing (NLP) and Deep Learning to classify text into Cyberbullying or Non-Cyberbullying.

🚀 Features

Multilingual support (English, Hindi, Hinglish, and extendable to others).

Uses BERT Transformer model for contextual text classification.

Balanced dataset creation and preprocessing using pandas & scikit-learn.

Training & evaluation pipeline with PyTorch and Hugging Face Transformers.

Evaluation metrics: Accuracy, Precision, Recall, F1-score, and Confusion Matrix.

🛠️ Tech Stack

Programming Language: Python

Libraries & Frameworks:

PyTorch

Hugging Face Transformers

scikit-learn

pandas, numpy

matplotlib, seaborn

📂 Project Structure
Cyberbullying Detection System/
│── Code.py              # Main training & evaluation script
│── requirements.txt     # Dependencies
│── README.md            # Project documentation
│── dataset.csv          # (Optional) Custom dataset if available

⚙️ Installation

Clone this repository or download the code.

Install dependencies:

python -m pip install -r requirements.txt


or install manually:

python -m pip install pandas numpy scikit-learn matplotlib seaborn torch torchvision torchaudio transformers

▶️ Usage

Run the main script:

python Code.py


The model will:

Tokenize multilingual input texts

Train BERT on the dataset

Evaluate performance on test data

Show classification report and confusion matrix

📊 Example Output

Classification Report:

              precision    recall  f1-score   support

Non-Bullying     1.00       1.00      1.00         2
   Bullying      1.00       1.00      1.00         1

    accuracy                          1.00         3
   macro avg      1.00       1.00      1.00         3
weighted avg      1.00       1.00      1.00         3


Confusion Matrix:
(A heatmap will be displayed showing classification results)

🔮 Future Enhancements

Extend dataset with real-world multilingual social media data.

Apply cross-lingual transfer learning for low-resource languages.

Integrate Explainable AI (XAI) for model transparency.

Expand to multimodal data (memes, images, voice, video).

👨‍💻 Authors

Pallawi Hansdak
