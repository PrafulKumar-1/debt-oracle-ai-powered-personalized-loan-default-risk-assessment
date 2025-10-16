```markdown
# Debt Oracle: AI-Powered Personalized Loan Default Risk Assessment

## Overview

Debt Oracle is a loan default prediction project that assesses the risk of a borrower defaulting on a loan.  It utilizes a machine learning model to predict individual borrower default probability. The model incorporates traditional financial metrics alongside novel financial behavioral features extracted from transaction data to provide a more personalized and accurate risk assessment.

## How to Run

1.  **Clone the repository:**

    ```bash
    git clone <repository_url>
    cd <repository_directory>
    ```

2.  **Install Dependencies:**

    Install all necessary packages using `pip`:

    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the main script:**

    Execute the `main.py` file:

    ```bash
    python main.py
    ```

## Example Output

The `main.py` script will output a predicted default probability for each borrower processed. The output will typically be in a structured format, such as a CSV file or printed to the console, showing the borrower ID and their corresponding default probability score (a value between 0 and 1, representing the likelihood of default). For example:

```
Borrower ID | Default Probability
-------------|---------------------
12345       | 0.15
67890       | 0.82
13579       | 0.05
...         | ...
```

A higher default probability indicates a greater risk of the borrower defaulting on the loan.