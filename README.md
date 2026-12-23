# Resume Screening Using NLP

This project automates resume classification and candidate screening using Natural Language Processing (NLP) and Machine Learning. By cleaning raw resume text, converting text into numerical feature vectors, and training a multi-class **One-vs-Rest K-Nearest Neighbors (`OneVsRestClassifier(KNeighborsClassifier)`)** model, the system accurately categorizes resumes into their corresponding job roles with **98.45% accuracy**.

---

## 📂 Repository Structure

* `Resume_Screening_using_NLP.ipynb` — Main Jupyter Notebook containing data exploration, text cleaning, label encoding, vectorization, model training, and accuracy evaluation.
* `UpdatedResumeDataSet.csv` — Dataset containing candidate resume text and labeled job categories.
* `README.md` — Project documentation.

---

## 📊 About the Dataset

The dataset (`UpdatedResumeDataSet.csv`) consists of labeled resumes across multiple professional domains:

* **`Resume`:** Raw unstructured text extracted from candidate resumes (skills, experience, education, and projects).
* **`Category` (Target):** Job role classification label (e.g., Data Science, HR, Web Designing, Java Developer, Python Developer, Mechanical Engineer, etc.).

---

## ⚙️ Workflow Pipeline

Based on the structure of `Resume_Screening_using_NLP.ipynb`, the NLP classification pipeline follows these stages:

1. **Importing Libraries & Exploring Categories**
   * Setting up Python NLP and data science libraries (`pandas`, `numpy`, `re`, `nltk`, `scikit-learn`, `matplotlib`, `seaborn`).
   * Inspecting job category distributions and dataset structure.
2. **Visualization**
   * Visualizing category frequencies and class distributions across the resume dataset.
3. **Data Cleaning & Preprocessing**
   * Removing URLs, special characters, punctuation, hashtags, mentions, and extra whitespace from the `Resume` text column.
   * Encoding categorical job labels (`Category`) into numerical values (`LabelEncoder`).
4. **Text Vectorization**
   * Transforming cleaned resume text into numerical feature representations (e.g., TF-IDF Vectorization) suitable for distance-based classification.
5. **Train-Test Split & Model Training**
   * Splitting vectorized features and encoded labels into training and testing sets.
   * Wrapping **`KNeighborsClassifier`** inside **`OneVsRestClassifier`** to handle multi-class job category classification.
6. **Model Evaluation**
   * Evaluating classification accuracy on the unseen test split (`accuracy_score(Y_test, y_pred)`).

---

## 📈 Model Performance Summary

| Model Architecture | Classification Strategy | Evaluation Metric | Score |
| :--- | :---: | :---: | :---: |
| **`OneVsRestClassifier(KNeighborsClassifier)`** | Multi-Class (One-vs-Rest) | **Test Accuracy** | **0.9845 (98.45%)** |

### Key Observations

* **High Multi-Class Classification Accuracy (`98.45%`):**
  Combining text vectorization with a One-vs-Rest K-Nearest Neighbors classifier achieves **`0.984456` (`98.45%`)** test accuracy, demonstrating strong capability in matching domain-specific keywords and skill patterns in resumes to their corresponding job categories.

---

## 🚀 How to Run the Project

1. Clone this repository:
   ```bash
   git clone https://github.com/ahmadsahalscholar-hub/Resume-Screening-using-NLP
   ```
2. Install the required Python libraries:
   ```bash
   pip install pandas numpy scikit-learn nltk matplotlib seaborn
   ```
3. Open and run all cells in `Resume_Screening_using_NLP.ipynb` using Jupyter Notebook or Google Colab.

