import logging

from src.ingest import ensure_dataset, load_params, load_raw_data
from src.feature_selection import (
    load_prepared_data,
    prepare_model_data,
    validate_raw_data,
)
from src.model_evaluation import (
    choose_champion,
    create_audit_frame,
    create_forecast_frame,
    evaluate_predictions,
    write_outputs,
)
from src.model_training import (
    predict_next_month,
    train_candidates,
)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logger = logging.getLogger(__name__)
    logger.info("pipeline started")
    params = load_params("params.yaml")

    logger.info("stage=ingest")
    raw_paths = ensure_dataset(params)
    raw_data = load_raw_data(raw_paths)
    validate_raw_data(raw_data)

    logger.info("stage=feature_preparation")
    prepare_model_data(raw_data, params)
    prepared_data = load_prepared_data(params)
    training_frame = prepared_data["training_frame"]

    logger.info("stage=training")
    candidates, validation_frame = train_candidates(prepared_data, params)

    logger.info("stage=evaluation")
    evaluation = evaluate_predictions(validation_frame, candidates)
    champion = choose_champion(candidates, evaluation)

    logger.info("stage=forecast")
    scored_frame = predict_next_month(prepared_data, champion)
    forecast_frame = create_forecast_frame(scored_frame, params)
    audit_frame = create_audit_frame(scored_frame, forecast_frame, evaluation, champion)
    write_outputs(params, raw_data, training_frame, forecast_frame, audit_frame, evaluation, champion)
    logger.info("pipeline finished | champion=%s", champion.name)


if __name__ == "__main__":
    main()
