# 🎬 Spoiler Alert — Movie Review Spoiler Detection

## Project Overview

Spoiler Alert predicts whether an IMDb movie review contains spoilers. It helps readers decide whether to read a review before watching the movie.

The project demonstrates an end-to-end MLOps workflow covering data preparation, model training, API deployment, automated testing, and monitoring.

## 1. Setup

The project uses Python, Google Colab, pandas, scikit-learn, FastAPI, Docker, and GitHub Actions.

## 2. Dataset

The [IMDb Spoiler Dataset](https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset) contains movie reviews labeled as spoiler or non-spoiler.

The notebook uses a balanced sample of 2,000 reviews:

- 1,000 spoiler reviews
- 1,000 non-spoiler reviews

The notebook downloads and prepares the dataset in Google Colab.

## 3. Model Training and Evaluation

The model is a scikit-learn pipeline with two steps:

1. **TF-IDF** converts review text into numerical features.
2. **Support Vector Regression (SVR)** produces a numerical score. A score of **0.50 or higher** flags the review as a spoiler.

The SVR model was trained on **1,500 reviews** and evaluated on **500 test reviews**.

| Model | Reported test accuracy |
| --- | ---: |
| Logistic Regression (earlier baseline) | 70.8% |
| Support Vector Regression (current model) | 64.2% |

The current SVR model caught approximately **68% of spoiler reviews** in the test set. The API returns the raw SVR score, which can fall outside the 0–1 range.

Training and evaluation are documented in `Spoiler_Alert_Project.ipynb`. The fitted TF-IDF and SVR pipeline is saved in `spoiler_model.pkl`. The project pins scikit-learn to **1.6.1**, the version used to save the pipeline.

## 4. Deployment

The trained pipeline is served through a FastAPI application.

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Checks whether the API is running |
| `POST /predict` | Accepts review text and returns the review, the `is_spoiler` decision, and the raw `score` |
| `GET /stats` | Returns prediction and error counts |

### Run with Docker

From the repository folder, run:

```bash
docker build -t spoiler-alert .
docker run -d --name spoiler-api -p 8000:8000 spoiler-alert
```

Open the [interactive API documentation](http://localhost:8000/docs). Select **POST /predict**, click **Try it out**, and submit a request such as:

```json
{
  "text": "The acting was amazing."
}
```

## 5. Continuous Integration

The workflow in `.github/workflows/ci.yml` runs on pushes and pull requests. It performs the following steps:

1. Checks out the repository and sets up Python 3.11.
2. Installs the project and test dependencies.
3. Checks that the API loads the saved model.
4. Runs the automated API tests.
5. Builds the Docker image.

The tests cover the health endpoint, the prediction response and its 0.50 cutoff, and the monitoring endpoint.

## 6. Monitoring

The `/stats` endpoint reports the total number of prediction requests, how many were flagged as spoilers, how many were classified as non-spoilers, and how many failed.

The application logs prediction events and errors. Counters are stored in memory and reset when the app restarts.

## 7. Project Files

| File | Purpose |
| --- | --- |
| `Spoiler_Alert_Project.ipynb` | Dataset preparation, model training, and evaluation |
| `spoiler_model.pkl` | Trained TF-IDF and SVR pipeline |
| `app.py` | FastAPI endpoints and prediction monitoring |
| `test_app.py` | Automated API tests |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Container configuration |
| `.github/workflows/ci.yml` | GitHub Actions workflow |

## 8. Limitations and Future Improvements

- The model was trained on a relatively small sample of IMDb reviews.
- A future evaluation could group reviews by movie so reviews for the same film stay together in one split.
- A larger set of labeled reviews could help evaluate how the model handles subtle spoilers and varied writing styles.
- Monitoring currently records prediction counts. Measuring production accuracy would require collecting verified labels for new reviews.
