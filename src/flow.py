"""Task 4: Prefect workflow automating preprocessing -> training -> evaluation -> registration."""
from prefect import flow, task

from src import features, generate_data, train


@task(name="generate-data-versions")
def generate_task():
    generate_data.main()


@task(name="preprocess-and-feature-store")
def feature_task():
    features.build_feature_store()


@task(name="load-split-data")
def load_task():
    return train.load_data()


@task(name="train-models")
def train_task(data):
    train_v1, train_v2, val, holdout = data
    baseline = train.train_baseline(train_v1)
    rf, rf_params = train.train_v2_model(train_v2, val)
    return baseline, rf, rf_params


@task(name="evaluate-models")
def evaluate_task(models, data):
    baseline, rf, _ = models
    _, _, val, holdout = data
    return {"base_val": train.full_report(baseline, val), "base_hold": train.full_report(baseline, holdout),
            "rf_val": train.full_report(rf, val), "rf_hold": train.full_report(rf, holdout)}


@task(name="register-and-select-model")
def register_task():
    # registers both versions in MLflow, sets 'production' alias by validation F1, saves model artifacts
    return train.run_training()


@flow(name="return-prediction-mlops-pipeline", log_prints=True)
def mlops_pipeline():
    generate_task()
    feature_task()
    data = load_task()
    models = train_task(data)
    scores = evaluate_task(models, data)
    print("Baseline holdout F1:", round(scores["base_hold"]["overall"]["f1"], 3),
          "| RF holdout F1:", round(scores["rf_hold"]["overall"]["f1"], 3))
    summary = register_task()
    print("Registry:", summary["registry"])
    return summary


if __name__ == "__main__":
    mlops_pipeline()
