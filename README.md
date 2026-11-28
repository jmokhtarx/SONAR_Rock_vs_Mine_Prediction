# Sonar Rock vs Mine Prediction

A Machine Learning classification project that predicts whether an object detected through sonar signals is a **Rock (R)** or a **Mine (M)** using Logistic Regression.

## Project Overview

This project uses sonar signal measurements to classify underwater objects into two categories:

- **Rock (R):** A natural rock formation.
- **Mine (M):** A metallic object such as an underwater mine.

The model learns patterns from the sonar measurements and predicts the class of a new observation.

## Dataset

The project uses the Sonar dataset.

- Each observation contains **60 numerical features** representing sonar signal measurements.
- The target column is the 61st column (index `60`):
  - `R` represents Rock.
  - `M` represents Mine.
- The dataset is loaded from a CSV file without a header.

> The dataset CSV is not included in this repository. Place it in the project directory and update the loading path in the script.

## Technologies & Libraries

- Python
- Pandas — data loading and exploration
- NumPy — numerical operations and input preparation
- Scikit-learn — data splitting, Logistic Regression, and model evaluation

## Project Workflow

1. **Load the dataset** using Pandas.
2. **Explore the data** with basic inspection, descriptive statistics, class counts, and grouped means.
3. **Separate features and labels**:
   - `X`: the 60 sonar measurements.
   - `y`: the target class (`R` or `M`).
4. **Split the dataset** into training and testing sets:
   - Test size: 10%
   - Random state: 1
   - Stratified split to preserve class proportions.
5. **Train the model** using Scikit-learn's `LogisticRegression`.
6. **Evaluate the model** using accuracy on both training and test data.
7. **Make a prediction** for a single sonar observation.

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd <repository-folder>
```

Install the required libraries:

```bash
pip install pandas numpy scikit-learn
```

## Dataset Setup

Download the Sonar dataset CSV and place it in the project directory.

Update the CSV path in `sonar_rock_vs_mine_prediction.py`:

```python
sonar_data = pd.read_csv("sonar data.csv", header=None)
```

Make sure the CSV contains the 60 feature columns followed by the target label column.

## Run the Project

```bash
python sonar_rock_vs_mine_prediction.py
```

The script trains the Logistic Regression model, prints training and testing accuracy, and runs a sample prediction.

## Sample Prediction

The script includes an example input containing 60 sonar measurements. The trained model predicts one of the following:

- `The object is Rock`
- `The object is Mine`

You can replace the example values with another set of 60 sonar measurements to test a different observation.

## Model Evaluation

The project calculates accuracy on:

- **Training data** — to measure performance on the data used to fit the model.
- **Testing data** — to measure performance on held-out data.

The script prints the measured accuracy when it runs. No fixed accuracy result is stated here because it depends on the dataset and execution environment.

## Future Improvements

- Add a confusion matrix and classification report.
- Compare Logistic Regression with other classification algorithms.
- Add input validation for the 60 sonar features.
- Save the trained model and load it for predictions without retraining.
- Build a simple web interface or API for interactive predictions.

## Project Structure

```text
.
├── sonar_rock_vs_mine_prediction.py
├── sonar data.csv
└── README.md
```

## License

This project is intended for educational and portfolio purposes. Add a license file if you plan to distribute or reuse the project under specific terms.
