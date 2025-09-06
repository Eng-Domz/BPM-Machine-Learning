# BPM Machine Learning - Beats Per Minute Prediction

A comprehensive machine learning project for predicting Beats Per Minute (BPM) from audio features using advanced regression techniques and hyperparameter optimization.

## Project Overview

This project implements baseline machine learning models to predict the Beats Per Minute (BPM) of audio tracks based on various audio features. The implementation includes data preprocessing, feature engineering, model optimization using Optuna, and comprehensive evaluation metrics.

## Dataset

The dataset contains 524,164 audio samples with the following structure:
- **11 columns total**: 1 ID column, 9 feature columns, 1 target column
- **Target variable**: BeatsPerMinute (range: 46.72 - 206.04 BPM)
- **Features**: Audio characteristics including rhythm, loudness, vocal content, acoustic quality, and more

### Feature Columns
- `RhythmScore`: Rhythmic complexity measure
- `AudioLoudness`: Audio loudness in decibels
- `VocalContent`: Vocal presence indicator
- `AcousticQuality`: Acoustic quality metric
- `InstrumentalScore`: Instrumental content score
- `LivePerformanceLikelihood`: Live performance probability
- `MoodScore`: Musical mood indicator
- `TrackDurationMs`: Track duration in milliseconds
- `Energy`: Audio energy level

## Data Preprocessing

### Stratified Data Splitting
- **Training Set**: 60% (314,498 samples)
- **Evaluation Set**: 20% (104,833 samples)
- **Test Set**: 20% (104,833 samples)

The stratified splitting ensures balanced distribution of the target variable across all splits using quantile-based binning.

### Data Format Optimization
All datasets are converted to Parquet format for:
- 3-5x faster loading times compared to CSV
- Better compression and storage efficiency
- Preserved data types and schema

## Machine Learning Models

### Baseline Models Implemented
1. **Random Forest Regressor**
2. **XGBoost Regressor**

### Hyperparameter Optimization
- **Framework**: Optuna for Bayesian optimization
- **Optimization Strategy**: 100 trials or 5 minutes maximum per model
- **Evaluation Metric**: Mean Squared Error (MSE)
- **Cross-Validation**: 5-fold stratified cross-validation

### Random Forest Parameters Optimized
- `n_estimators`: 50-300
- `max_depth`: 5-30
- `min_samples_split`: 2-20
- `min_samples_leaf`: 1-10
- `max_features`: ['sqrt', 'log2', None]

### XGBoost Parameters Optimized
- `n_estimators`: 50-300
- `max_depth`: 3-15
- `learning_rate`: 0.01-0.3
- `subsample`: 0.6-1.0
- `colsample_bytree`: 0.6-1.0
- `reg_alpha`: 0-10
- `reg_lambda`: 0-10

## Evaluation Metrics

### Primary Metrics
- **Mean Squared Error (MSE)**: Primary optimization target
- **Root Mean Squared Error (RMSE)**: Interpretable error metric
- **R-squared (R²)**: Coefficient of determination

### Validation Strategy
- **Cross-Validation**: 5-fold on training data
- **Holdout Evaluation**: Independent evaluation set
- **Feature Importance**: Analysis for model interpretability

## Repository Structure

```
BPM-Machine-Learning/
├── README.md
├── .gitignore
├── requirements.txt
├── data_preprocessing.ipynb
├── baseline_models.ipynb
├── models/
│   ├── random_forest_best.joblib
│   ├── xgboost_best.joblib
│   ├── baseline_comparison.csv
│   ├── rf_optuna_study.joblib
│   └── xgb_optuna_study.joblib
└── data/
    └── splits/
        ├── train_features.parquet
        ├── train_target.parquet
        ├── eval_features.parquet
        ├── eval_target.parquet
        ├── test_features.parquet
        └── test_target.parquet
```

## Getting Started

### Prerequisites
```bash
pip install pandas numpy scikit-learn xgboost optuna matplotlib seaborn pyarrow joblib
```

### Usage

1. **Data Preprocessing**
   ```bash
   jupyter notebook data_preprocessing.ipynb
   ```
   - Loads raw CSV data
   - Performs stratified train/test/eval splits
   - Converts to optimized Parquet format

2. **Baseline Model Training**
   ```bash
   jupyter notebook baseline_models.ipynb
   ```
   - Loads preprocessed data
   - Optimizes hyperparameters using Optuna
   - Trains final models and evaluates performance
   - Generates comprehensive comparison reports

### Expected Runtime
- Data preprocessing: 2-5 minutes
- Model optimization: 10-15 minutes (with 5-minute timeout per model)
- Total pipeline: 15-20 minutes

## Results

The project generates:
- Optimized model parameters for both Random Forest and XGBoost
- Cross-validation performance metrics
- Holdout evaluation results
- Feature importance rankings
- Model comparison visualizations
- Saved models ready for deployment

## Model Persistence

All trained models and optimization studies are saved using joblib:
- Best performing models for immediate use
- Complete Optuna studies for further analysis
- Comparison metrics in CSV format

## Technical Implementation

### Key Features
- **Efficient Data Handling**: Parquet format for optimal I/O performance
- **Robust Validation**: Stratified cross-validation ensures reliable estimates
- **Automated Optimization**: Optuna handles complex hyperparameter spaces
- **Comprehensive Logging**: Detailed progress tracking and results reporting
- **Model Interpretability**: Feature importance analysis for both models

### Performance Considerations
- Multi-core processing enabled (`n_jobs=-1`)
- Memory-efficient data loading
- Time-bounded optimization to prevent excessive runtime
- Progress bars for long-running operations

## Future Enhancements

Potential improvements include:
- Advanced feature engineering techniques
- Ensemble methods combining multiple algorithms
- Deep learning approaches for complex pattern recognition
- Real-time prediction API development
- Extended hyperparameter search spaces

## Contributing

This project follows standard machine learning best practices:
- Reproducible results with fixed random seeds
- Comprehensive documentation and comments
- Modular code structure for easy extension
- Professional logging and error handling

## License

This project is available for educational and research purposes.
