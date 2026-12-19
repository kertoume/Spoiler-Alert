# 🎬 Spoiler Alert — Movie Review Spoiler Detection

## Project Overview

Spoiler Alert predicts whether an IMDb movie review contains spoilers. It helps readers decide whether to read a review before watching the movie.

The project demonstrates an end-to-end MLOps workflow covering data preparation, model training, deployment, automated testing, and monitoring.

## 1. Setup

The project uses Python, Google Colab, pandas, scikit-learn, FastAPI, Docker, and GitHub Actions.

## 2. Dataset

The [IMDb Spoiler Dataset](https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset) contains movie reviews labeled as spoiler or non-spoiler.

The final model uses a balanced sample of 2,000 reviews:

- 1,000 spoiler reviews
- 1,000 non-spoiler reviews

During model optimization, the dataset was divided into:

| Dataset | Percentage | Reviews |
| --- | ---: | ---: |
| Training | 60% | 1,200 |
| Validation | 15% | 300 |
| Testing | 25% | 500 |

After selecting the model settings, the final model was retrained using all 1,500 training and validation reviews.

## 3. Model Training and Evaluation

The model is a scikit-learn pipeline consisting of:

1. **TF-IDF:** Converts review text into numerical features.
2. **Support Vector Regression (SVR):** Produces a numerical prediction score.

A score of **0.55 or higher** flags the review as a spoiler.

### Final Model Configuration

| Parameter | Value |
| --- | --- |
| Model | Support Vector Regression |
| Kernel | Linear |
| C | 0.5 |
| Epsilon | 0.1 |
| Maximum TF-IDF features | 10,000 |
| Decision threshold | 0.55 |

### Model Performance Comparison

| Model | Reported test accuracy |
| --- | ---: |
| Logistic Regression (earlier baseline) | 70.8% |
| Original SVR | 64.2% |
| Optimized SVR (final model) | 69.6% |

Different SVR parameters, thresholds, and dataset sizes were investigated during optimization.

The optimized SVR model improved test accuracy by 5.4 percentage points compared with the original SVR model. Results are compared using the existing test benchmark.

### Final Evaluation

- Correct predictions: 348 out of 500
- Spoiler precision: 73%
- Spoiler recall: 62%
- Spoiler F1-score: 0.67

### Confusion Matrix

| Actual Class | Predicted Non-Spoiler | Predicted Spoiler |
| --- | ---: | ---: |
| Non-Spoiler | 193 | 57 |
| Spoiler | 95 | 155 |

The optimized model improves overall accuracy and precision but has lower spoiler recall than the original SVR.

The API returns a raw SVR score, not a probability.

Training and evaluation are documented in `Spoiler_Alert_Project.ipynb`. The trained pipeline is saved in `spoiler_model.pkl`.

The project uses scikit-learn version 1.6.1 for model compatibility.

## 4. Deployment

The trained pipeline is served through FastAPI.

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Checks whether the API is running |
| `POST /predict` | Predicts whether a movie review contains spoilers |
| `GET /stats` | Returns prediction and error counts |

### Run with Docker

```bash
docker build -t spoiler-alert .
docker run -d --name spoiler-api -p 8000:8000 spoiler-alert
```

Open the [interactive API documentation](http://localhost:8000/docs).

Select **POST /predict**, click **Try it out**, and enter a movie review:

```json
{
  "text": "The acting was amazing."
}
```

The API returns the review, spoiler decision, and numerical score.

## 5. Continuous Integration

GitHub Actions automatically runs the workflow on pushes and pull requests.

The workflow:

1. Sets up Python.
2. Installs project dependencies.
3. Checks that the API loads the saved model.
4. Runs automated API tests.
5. Builds the Docker image.

The automated tests cover the homepage, prediction endpoint, updated 0.55 decision threshold, and monitoring endpoint.

All three automated API tests passed, and the updated GitHub Actions workflow completed successfully.

## 6. Monitoring

The `/stats` endpoint tracks:

- Total prediction requests
- Spoiler predictions
- Non-spoiler predictions
- Prediction errors

The application also logs prediction events and errors.

Monitoring counters are stored in memory and reset when the application restarts.

## 7. Project Files

| File | Purpose |
| --- | --- |
| `Spoiler_Alert_Project.ipynb` | Dataset preparation, training, experimentation, and evaluation |
| `spoiler_model.pkl` | Optimized TF-IDF and SVR pipeline |
| `app.py` | FastAPI endpoints and monitoring |
| `test_app.py` | Automated API tests |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Container configuration |
| `.github/workflows/ci.yml` | GitHub Actions workflow |

## 8. Limitations and Future Improvements

- Improve the detection of subtle spoilers.
- Experiment with more representative training data.
- Evaluate the model on a new independent test dataset.
- Group reviews by movie to reduce possible data overlap.
- Improve the balance between accuracy and spoiler recall.
- Develop persistent monitoring and collect verified prediction labels.

## Conclusion

Spoiler Alert demonstrates a complete academic MLOps pipeline, from data preparation and model experimentation to deployment, automated testing, and monitoring.

Through hyperparameter and threshold optimization, the SVR model achieved a reported test accuracy of 69.6%, improving on its previous accuracy of 64.2%.
