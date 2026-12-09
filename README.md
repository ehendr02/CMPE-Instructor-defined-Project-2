# CMPE 401 – Instructor-Defined Project 2

## 1. Introduction

This project explores two deep learning approaches to time-series modelling: time-series classification using a Transformer model and time-series forecasting using a Long Short-Term Memory (LSTM) model.

Two baseline models provided by Keras are reproduced and evaluated. Three modifications are then made to the LSTM weather forecasting model to investigate how different model and training parameters affect forecasting performance.

## 2. Models

| Property | Transformer | LSTM |
|---|---|---|
| Dataset | FordA | Jena Climate |
| Data type | Engine sensor measurements | Weather measurements |
| Input | Sequence of measurements | Historical weather variables |
| Output | Engine classification | Future temperature |

### 2.1 Transformer Classifier

This model is provided with time-series data consisting of engine noise recorded by an engine sensor. Using this data, the model aims to classify engines as functional or faulty. 

The model accepts input data of dimensions (500, 1), followed by four consecutive Transformer encoder blocks, each maintaining the output dimensions of (500, 1). A global average pooling layer reduces the output dimensions to (1,), followed by a dense layer with 128 units and a dropout layer. The final output layer consists of two units, corresponding to the two classification categories.

### 2.2 LSTM Forecaster

This model is provided with time-series data consisting of historical weather measurements recorded at a weather station. Using this data, the model aims to predict future temperatures rather than classify the data.

The model accepts input data of dimensions (120, 7), corresponding to 120 time steps and seven weather-related variables. The input is passed through an LSTM layer consisting of 32 units, which learns temporal relationships between the historical weather measurements and produces an output of dimensions (32,). The final dense output layer consists of a single unit, corresponding to the predicted future temperature.

## 3. Baseline Results

### 3.1 Transformer Classifier

| Evaluation Metric | Result |
|---|---:|
| Test loss | 0.6927 |
| Test accuracy | 51.59% |

**Training and validation loss:**

![Transformer Baseline Loss Curve](Transformer_Baseline/loss_curve.png)

### 3.2 LSTM Forecaster

| Evaluation Metric | Result |
|---|---:|
| MSE (°C²) | 9.8408 |
| RMSE (°C) | 3.1370 |
| MAE (°C) | 2.4587 |
| Best validation loss | 0.131979 |
| Final training loss | 0.099040 |
| Final validation loss | 0.131979 |
| Best epoch | 10 |
| Epochs completed | 10 |
| Trainable parameters | 5,153 |
| Validation samples | 118,352 |

**Actual vs. predicted temperature:**

![LSTM Actual vs. Predicted Temperature](LSTM_Baseline/predicted_vs_actual.png)

## 4. Experiments

These experiments aim to investigate how the number of LSTM units, learning rate, and batch size affect model performance in weather forecasting. Each parameter is modified independently while all other parameters remain constant to isolate its effect.

| Parameter | Baseline | Exp. 1 | Exp. 2 | Exp. 3 |
|---|---:|---:|---:|---:|
| LSTM units | 32 | **64** | 32 | 32 |
| Learning rate | 0.001 | 0.001 | **0.0001** | 0.001 |
| Batch size | 256 | 256 | 256 | **128** |
| Maximum epochs | 10 | 10 | 10 | 10 |
| Early stopping patience | 5 | 5 | 5 | 5 |

The parameter modified in each experiment is indicated in bold.

## 5. Experimental Results

All four LSTM models were evaluated using the same validation dataset consisting of 118,352 samples. The lowest value for each error metric is indicated in bold.

| Evaluation Metric | Baseline | Exp. 1 (Units) | Exp. 2 (LR) | Exp. 3 (Batch) |
|---|---:|---:|---:|---:|
| MSE (°C²) | 9.8408 | 11.6567 | **8.0828** | 9.7469 |
| RMSE (°C) | 3.1370 | 3.4142 | **2.8430** | 3.1220 |
| MAE (°C) | 2.4587 | 2.6568 | **2.2121** | 2.4602 |
| Best validation loss | 0.131979 | 0.156333 | **0.108402** | 0.130719 |
| Final training loss | **0.099040** | 0.105334 | 0.111690 | 0.099765 |
| Best epoch | 10 | 1 | 10 | 10 |
| Epochs completed | 10 | 6 | 10 | 10 |
| Trainable parameters | 5,153 | 18,497 | 5,153 | 5,153 |

Of the three experiments, decreasing the learning rate seemed to have the most positive effect on the model's ability to predict temperature. Increasing the number of LSTM units actually made the predictions worse, which was somewhat unexpected. Decreasing the batch size made very little difference, with results almost identical to those of the baseline.

## 6. Summary

### Which model did you find easier to understand and why?

I found the LSTM model easier to understand since I could somewhat relate it to linear modelling. Mathematically, it feels a bit more intuitive to me that relationships between data points can be learned and used to predict future values. It also makes sense to me that, given a large set of numerical data, the model is asked to predict another value to some degree of accuracy. I find the idea of measuring how close a prediction is to the actual value easier to understand than classifying data into one of two categories, as the Transformer does.

### What improvements did you try, and what did you learn?

The adjustments I made were increasing the number of LSTM units, decreasing the learning rate, and decreasing the batch size. These adjustments demonstrated to me that a more complicated model does not necessarily perform better. I also found it interesting how adjusting the learning rate had a much greater effect on the model's performance than changing its architecture.

## 7. References

- [Keras – Time Series Classification with a Transformer Model](https://keras.io/examples/timeseries/timeseries_classification_transformer/)
- [Keras – Timeseries Forecasting for Weather Prediction](https://keras.io/examples/timeseries/timeseries_weather_forecasting/)