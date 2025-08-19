# Multisensory Integration Parameter Fitting

This repository contains code and notebooks for fitting and testing computational models of audiovisual integration in neurotypical (NT) and autism spectrum disorder (ASD) data. The workflows involve testing parameter combinations, optimization via differential evolution, and strategy-based processing.

---

## Repository Structure

- **data/**  
  Folder containing data files used for model fitting and evaluation.

- **ASD_combi_tests.ipynb**  
  Jupyter notebook for testing ASD data using combinations of different model parameters.

- **ASD_params_Test.ipynb**  
  Notebook for fitting ASD data to the model and evaluating parameter effects.

- **NT_best_test.ipynb**  
  Notebook containing the best-fit parameters for NT data and their evaluation.

- **nt_optimization.py**  
  Python script that performs optimization of model parameters using a differential evolution algorithm to identify optimal parameter combinations.

- **utils_common.py**  
  Utility functions and processing strategies used across the notebooks and optimization scripts.

- **requirements.txt**  
  List of Python dependencies required to run the project.

---