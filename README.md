# Remaining Useful Life Prediction for Turbofan Engines (LSTM Ensemble)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cardinal24-mesh/rul-prediction-lstm-cmapss/blob/main/FD001.ipynb)

Predicting useful life for turbojet engines using NASA's C-MAPSS FD001 data and a stacked-LSTM ensemble. Initially built for an end-semester project for an AI Course, which I've tried to work on again after developing interest in models and their developments

## Dataset
NASA C-MAPSS turbofan engine degradation dataset, subset FD001.
Download: (https://www.kaggle.com/datasets/behrad3d/nasa-cmaps). The data is not stored in this repo.

## Approach
1. **Labels:** RUL = last cycle of the engine minus the current cycle, capped at 125.
2. **Features:** removed 7 columns that never change, leaving 17.
3. **Scaling:** MinMax, fit on training data only.
4. **Windows:** 30-cycle sliding windows; each test engine uses its final 30 cycles.
5. **Model:** two stacked LSTM layers (64 and 32 units) with dropout, then a dense head.
6. **Ensemble:** 5 identical LSTMs trained with different seeds, each validated on 10 held-out engines (split by engine, not by window). Final prediction is the average.

The RUL was capped at 125 as the dataset suggests no measurable degradation for an engine in it's early life. The window is set at 30 cycles as it is the largest the dataset can accommodate without requiring padding. A larger window cycle also helps in determining sensor drift, if any.  

## Results
Results for ensemble 

**RMSE** : 13.81
**MAE** : 10.04
**R^2** : 0.881
**S-Score** : 349.2

The S-score is NASA's asymmetric score: lower is better, and late predictions are penalised more than early ones.

![True vs predicted RUL](results/True_vs_Pred.png)

The predicted curves does not match the peaks of engines(expected as RUL is capped at 125), however mid-life engine predictions are concerns as the model predicts remaining life for engines that degrade considerably early. This is also penalized more by the S-Score

Note: individual models vary noticeably with the random seed, so the ensemble is the figure to report. The test set is only 100 engines, so scores can move by tens of points between runs.

## How to run
1. Download the C-MAPSS dataset (link above).
2. Click the Colab badge at the top, or upload the notebook to Google Colab.
3. Run all cells and upload the dataset zip when Cell 2 asks for it.

Requirements are listed in `requirements.txt` (Colab already has most of them).

## Limitations and next steps
- There is no baseline model to compare the performance metrics against
- Expanding to further datasets (FD002,FD004) requires adjusting operating parameters due to difference in data stored
- The TensorFlow "retracing" warning in the training output is harmless. It appears because a new model is built for each ensemble member and does not affect results.

## Credits
- Dataset: A. Saxena, K. Goebel et al., NASA Prognostics Center of Excellence, C-MAPSS.
- Approach inspired by the Kaggle notebook "RUL prediction using LSTM for Aircraft Engine" by yahyamomtaz.

## License
MIT. See `LICENSE`.
