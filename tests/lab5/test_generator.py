import pandas as pd
import pytest

from scripts.lab5.config import load_config
from scripts.lab5.generator import generate_synthetic_data


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def reference(config):
    return pd.read_csv(config.dataset_path)


def test_similar_generation_shape(config, reference):
    generated = generate_synthetic_data(reference, config)

    assert generated.shape == (config.generator.n_samples, 8)


def test_output_columns_match_schema(config, reference):
    generated = generate_synthetic_data(reference, config)

    schema = config.output.data_schema
    expected = (
        schema.numeric_features + schema.categorical_features + [schema.target_column]
    )

    assert generated.columns.tolist() == expected


@pytest.mark.parametrize("mode", ["similar", "random"])
def test_generation_is_reproducible(config, reference, mode):
    generator_config = config.generator.model_copy(update={"mode": mode})
    test_config = config.model_copy(update={"generator": generator_config})

    first = generate_synthetic_data(reference, test_config)
    second = generate_synthetic_data(reference, test_config)

    first_bytes = first.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.10g",
    ).encode("utf-8")

    second_bytes = second.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.10g",
    ).encode("utf-8")

    assert first_bytes == second_bytes


def test_numeric_ranges(config, reference):
    generated = generate_synthetic_data(reference, config)

    for column in config.output.data_schema.numeric_features:
        assert (
            generated[column]
            .dropna()
            .between(
                reference[column].min(),
                reference[column].max(),
            )
            .all()
        )


def test_categorical_values(config, reference):
    generated = generate_synthetic_data(reference, config)

    for column in config.output.data_schema.categorical_features:
        allowed = set(reference[column].dropna().unique())
        actual = set(generated[column].dropna().unique())

        assert actual.issubset(allowed)


def test_target_is_binary(config, reference):
    generated = generate_synthetic_data(reference, config)

    assert set(generated["Survived"].unique()).issubset({0, 1})


def test_missing_columns_rejected(config, reference):
    reference = reference.drop(columns=["Age"])

    with pytest.raises(ValueError, match="отсутствуют столбцы"):
        generate_synthetic_data(reference, config)


def test_empty_reference_rejected(config, reference):
    reference = reference.iloc[0:0]

    with pytest.raises(ValueError, match="пуст"):
        generate_synthetic_data(reference, config)


def test_different_seeds_produce_different_data(config, reference):
    first = generate_synthetic_data(reference, config)

    generator_config = config.generator.model_copy(
        update={"random_state": config.generator.random_state + 1}
    )
    test_config = config.model_copy(update={"generator": generator_config})

    second = generate_synthetic_data(reference, test_config)

    assert not first.equals(second)


def test_generation_modes_produce_different_data(config, reference):
    similar_config = config.model_copy(
        update={"generator": config.generator.model_copy(update={"mode": "similar"})}
    )
    random_config = config.model_copy(
        update={"generator": config.generator.model_copy(update={"mode": "random"})}
    )

    similar = generate_synthetic_data(reference, similar_config)
    random = generate_synthetic_data(reference, random_config)

    assert not similar.equals(random)
