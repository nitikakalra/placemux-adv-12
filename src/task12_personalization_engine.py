import os
import json
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer


warnings.filterwarnings("ignore")


PROJECT_NAME = "PLACEMUX TASK 12"

MODEL_NAME = "placemux_personalization_hybrid"
MODEL_VERSION = "v3.0.0"

TOP_K = 10
RETRIEVAL_POOL_SIZE = 250
LATENCY_SLO_MS = 150.0

RANDOM_STATE = 42

SIMILARITY_WEIGHT = 0.88
CATEGORY_WEIGHT = 0.12

EXPLORATION_SLOTS = 1
EXPLORATION_SCORE_RATIO = 0.55

EVALUATION_CANDIDATES = 300
RELEVANCE_TOP_K = 20


np.random.seed(RANDOM_STATE)


def print_header(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def ensure_directories():
    directories = [
        "data",
        "data/processed",
        "models",
        "models/vectorizer",
        "models/recommender",
        "models/fallback",
        "models/registry",
        "outputs",
        "reports",
        "monitoring",
        "src",
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def find_column(columns, candidates):
    normalized_columns = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in columns
    }

    for candidate in candidates:
        normalized_candidate = (
            str(candidate)
            .strip()
            .lower()
            .replace(" ", "_")
        )

        if normalized_candidate in normalized_columns:
            return normalized_columns[normalized_candidate]

    for candidate in candidates:
        candidate_text = str(candidate).strip().lower()

        for column in columns:
            column_text = str(column).strip().lower()

            if candidate_text in column_text:
                return column

    return None


def clean_text(value):
    if pd.isna(value):
        return ""

    return " ".join(
        str(value)
        .replace("\n", " ")
        .replace("\r", " ")
        .split()
    )


def normalize_category(value):
    value = clean_text(value)

    value = (
        value.lower()
        .replace("_", " ")
        .replace("-", " ")
    )

    mappings = {
        "human resources": "hr",
        "human resource": "hr",
        "hr": "hr",
        "information technology": "information technology",
        "data science": "data science",
    }

    return mappings.get(value, value)


def prepare_candidate_data(resume_df):
    columns = list(resume_df.columns)

    id_column = find_column(
        columns,
        [
            "candidate_id",
            "resume_id",
            "id",
        ],
    )

    category_column = find_column(
        columns,
        [
            "category",
            "resume_category",
            "domain",
        ],
    )

    text_column = find_column(
        columns,
        [
            "resume_str",
            "resume_text",
            "resume",
        ],
    )

    print("Detected candidate ID column      :", id_column)
    print("Detected candidate category column:", category_column)
    print("Detected candidate text column    :", text_column)

    data = pd.DataFrame()

    if id_column is not None:
        data["candidate_id"] = (
            resume_df[id_column]
            .fillna("")
            .astype(str)
        )
    else:
        data["candidate_id"] = [
            f"candidate_{index}"
            for index in range(len(resume_df))
        ]

    if category_column is not None:
        data["category"] = (
            resume_df[category_column]
            .fillna("unknown")
            .astype(str)
        )
    else:
        data["category"] = "unknown"

    if text_column is not None:
        profile_text = (
            resume_df[text_column]
            .fillna("")
            .astype(str)
        )
    else:
        profile_text = pd.Series(
            [""] * len(resume_df)
        )

    data["profile_text"] = (
        profile_text
        + " "
        + data["category"]
    ).apply(clean_text)

    data["category_normalized"] = (
        data["category"]
        .apply(normalize_category)
    )

    return data.reset_index(drop=True)


def prepare_job_data(job_df):
    columns = list(job_df.columns)

    id_column = find_column(
        columns,
        [
            "job_id",
            "id",
        ],
    )

    title_column = find_column(
        columns,
        [
            "job_title",
            "title",
            "position",
        ],
    )

    category_column = find_column(
        columns,
        [
            "category",
            "job_category",
            "domain",
        ],
    )

    text_column = find_column(
        columns,
        [
            "job_description",
            "description",
            "job_desc",
        ],
    )

    print("Detected job ID column      :", id_column)
    print("Detected job title column   :", title_column)
    print("Detected job category column:", category_column)
    print("Detected job text column    :", text_column)

    data = pd.DataFrame()

    if id_column is not None:
        data["job_id"] = (
            job_df[id_column]
            .fillna("")
            .astype(str)
        )
    else:
        data["job_id"] = [
            f"job_{index}"
            for index in range(len(job_df))
        ]

    if title_column is not None:
        data["job_title"] = (
            job_df[title_column]
            .fillna("Unknown Job")
            .astype(str)
        )
    else:
        data["job_title"] = [
            f"Job {index}"
            for index in range(len(job_df))
        ]

    if category_column is not None:
        data["category"] = (
            job_df[category_column]
            .fillna("unknown")
            .astype(str)
        )
    else:
        data["category"] = "unknown"

    if text_column is not None:
        description = (
            job_df[text_column]
            .fillna("")
            .astype(str)
        )
    else:
        description = pd.Series(
            [""] * len(job_df)
        )

    data["job_text"] = (
        data["job_title"]
        + " "
        + description
        + " "
        + data["category"]
    ).apply(clean_text)

    data["category_normalized"] = (
        data["category"]
        .apply(normalize_category)
    )

    return data.reset_index(drop=True)


def build_vectorizer(candidate_data, job_data):
    print_header("BUILDING SHARED FEATURE REPRESENTATION")

    all_text = pd.concat(
        [
            candidate_data["profile_text"],
            job_data["job_text"],
        ],
        ignore_index=True,
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=20000,
        ngram_range=(1, 2),
        dtype=np.float32,
    )

    combined_matrix = vectorizer.fit_transform(
        all_text
    )

    candidate_count = len(candidate_data)

    candidate_matrix = combined_matrix[
        :candidate_count
    ]

    job_matrix = combined_matrix[
        candidate_count:
    ]

    feature_names = np.array(
        vectorizer.get_feature_names_out()
    )

    print(
        "TF-IDF vocabulary size:",
        len(feature_names),
    )

    print(
        "Candidate vector shape :",
        candidate_matrix.shape,
    )

    print(
        "Job vector shape       :",
        job_matrix.shape,
    )

    return (
        vectorizer,
        candidate_matrix,
        job_matrix,
        feature_names,
    )


def fast_similarity_scores(
    source_vector,
    target_matrix,
):
    scores = (
        source_vector
        .dot(target_matrix.T)
        .toarray()
        .ravel()
    )

    return scores.astype(
        np.float32,
        copy=False,
    )


def get_ranked_pool(
    scores,
    pool_size,
):
    pool_size = min(
        int(pool_size),
        len(scores),
    )

    if pool_size <= 0:
        return np.array([], dtype=int)

    if pool_size == len(scores):
        return np.argsort(scores)[::-1]

    partial_indices = np.argpartition(
        scores,
        -pool_size,
    )[-pool_size:]

    return partial_indices[
        np.argsort(
            scores[partial_indices]
        )[::-1]
    ]


def get_top_terms_from_vector(
    vector,
    feature_names,
    top_n=12,
):
    if vector.nnz == 0:
        return []

    positions = np.argsort(
        vector.data
    )[::-1][:top_n]

    return [
        feature_names[
            vector.indices[position]
        ]
        for position in positions
    ]


def generate_reason(
    source_vector,
    target_vector,
    source_category,
    target_category,
    feature_names,
):
    source_terms = set(
        get_top_terms_from_vector(
            source_vector,
            feature_names,
        )
    )

    target_terms = set(
        get_top_terms_from_vector(
            target_vector,
            feature_names,
        )
    )

    overlap = sorted(
        source_terms.intersection(
            target_terms
        )
    )

    if overlap:
        return (
            "Matched because of shared profile signals: "
            + ", ".join(overlap[:3])
            + "."
        )

    if (
        normalize_category(source_category)
        == normalize_category(target_category)
    ):
        return (
            "Matched because the profile and opportunity "
            "belong to the same career domain."
        )

    return (
        "Matched using overall profile similarity and "
        "personalization signals."
    )


def calculate_job_scores(
    candidate_index,
    candidate_data,
    job_data,
    candidate_matrix,
    job_matrix,
    use_personalization=True,
):
    similarity_scores = fast_similarity_scores(
        candidate_matrix[candidate_index],
        job_matrix,
    )

    if not use_personalization:
        return similarity_scores

    candidate_category = (
        candidate_data
        .iloc[candidate_index]
        ["category_normalized"]
    )

    exact_category_match = (
        job_data["category_normalized"]
        .values
        == candidate_category
    ).astype(np.float32)

    personalized_scores = (
        SIMILARITY_WEIGHT
        * similarity_scores
        + CATEGORY_WEIGHT
        * exact_category_match
    )

    return personalized_scores


def calculate_candidate_scores(
    job_index,
    candidate_data,
    job_data,
    candidate_matrix,
    job_matrix,
    use_personalization=True,
):
    similarity_scores = fast_similarity_scores(
        job_matrix[job_index],
        candidate_matrix,
    )

    if not use_personalization:
        return similarity_scores

    job_category = (
        job_data
        .iloc[job_index]
        ["category_normalized"]
    )

    exact_category_match = (
        candidate_data["category_normalized"]
        .values
        == job_category
    ).astype(np.float32)

    personalized_scores = (
        SIMILARITY_WEIGHT
        * similarity_scores
        + CATEGORY_WEIGHT
        * exact_category_match
    )

    return personalized_scores


def controlled_diversification(
    ranked_indices,
    categories,
    scores,
    top_k=TOP_K,
):
    ranked_indices = [
        int(index)
        for index in ranked_indices
    ]

    if len(ranked_indices) == 0:
        return []

    if len(ranked_indices) <= top_k:
        return ranked_indices[:top_k]

    relevance_slots = max(
        1,
        top_k - EXPLORATION_SLOTS,
    )

    selected = ranked_indices[
        :relevance_slots
    ]

    selected_set = set(selected)

    selected_categories = {
        str(categories.iloc[index])
        for index in selected
    }

    minimum_acceptable_score = (
        float(scores[selected[-1]])
        * EXPLORATION_SCORE_RATIO
        if selected
        else 0.0
    )

    exploration_candidate = None

    for index in ranked_indices[
        relevance_slots:
    ]:
        category = str(
            categories.iloc[index]
        )

        score = float(scores[index])

        if (
            index not in selected_set
            and category not in selected_categories
            and score >= minimum_acceptable_score
        ):
            exploration_candidate = index
            break

    if exploration_candidate is None:
        for index in ranked_indices[
            relevance_slots:
        ]:
            if index not in selected_set:
                exploration_candidate = index
                break

    if exploration_candidate is not None:
        selected.append(
            exploration_candidate
        )

    return selected[:top_k]


def recommend_jobs_for_candidate(
    candidate_index,
    candidate_data,
    job_data,
    candidate_matrix,
    job_matrix,
    feature_names,
    top_k=TOP_K,
    with_explanations=True,
):
    scores = calculate_job_scores(
        candidate_index,
        candidate_data,
        job_data,
        candidate_matrix,
        job_matrix,
        use_personalization=True,
    )

    ranked_pool = get_ranked_pool(
        scores,
        RETRIEVAL_POOL_SIZE,
    )

    selected_indices = (
        controlled_diversification(
            ranked_pool,
            job_data[
                "category_normalized"
            ],
            scores,
            top_k,
        )
    )

    candidate = candidate_data.iloc[
        candidate_index
    ]

    candidate_vector = candidate_matrix[
        candidate_index
    ]

    recommendations = []

    for rank, job_index in enumerate(
        selected_indices,
        start=1,
    ):
        job = job_data.iloc[
            job_index
        ]

        if with_explanations:
            reason = generate_reason(
                candidate_vector,
                job_matrix[job_index],
                candidate[
                    "category_normalized"
                ],
                job[
                    "category_normalized"
                ],
                feature_names,
            )
        else:
            reason = None

        recommendations.append(
            {
                "rank": rank,
                "candidate_id": candidate[
                    "candidate_id"
                ],
                "job_id": job["job_id"],
                "job_title": job[
                    "job_title"
                ],
                "job_category": job[
                    "category"
                ],
                "score": float(
                    scores[job_index]
                ),
                "reason": reason,
            }
        )

    return recommendations


def recommend_candidates_for_job(
    job_index,
    candidate_data,
    job_data,
    candidate_matrix,
    job_matrix,
    feature_names,
    top_k=TOP_K,
):
    scores = calculate_candidate_scores(
        job_index,
        candidate_data,
        job_data,
        candidate_matrix,
        job_matrix,
        use_personalization=True,
    )

    ranked_pool = get_ranked_pool(
        scores,
        RETRIEVAL_POOL_SIZE,
    )

    selected_indices = (
        controlled_diversification(
            ranked_pool,
            candidate_data[
                "category_normalized"
            ],
            scores,
            top_k,
        )
    )

    job = job_data.iloc[
        job_index
    ]

    recommendations = []

    for rank, candidate_index in enumerate(
        selected_indices,
        start=1,
    ):
        candidate = candidate_data.iloc[
            candidate_index
        ]

        reason = generate_reason(
            candidate_matrix[candidate_index],
            job_matrix[job_index],
            candidate[
                "category_normalized"
            ],
            job[
                "category_normalized"
            ],
            feature_names,
        )

        recommendations.append(
            {
                "rank": rank,
                "job_id": job["job_id"],
                "job_title": job[
                    "job_title"
                ],
                "candidate_id": candidate[
                    "candidate_id"
                ],
                "candidate_category": candidate[
                    "category"
                ],
                "score": float(
                    scores[candidate_index]
                ),
                "reason": reason,
            }
        )

    return recommendations


def build_relevance_set(
    candidate_index,
    candidate_data,
    job_data,
    candidate_matrix,
    job_matrix,
):
    candidate_category = (
        candidate_data
        .iloc[candidate_index]
        ["category_normalized"]
    )

    similarity_scores = fast_similarity_scores(
        candidate_matrix[candidate_index],
        job_matrix,
    )

    category_mask = (
        job_data["category_normalized"]
        .values
        == candidate_category
    )

    relevant_indices = np.where(
        category_mask
    )[0]

    if len(relevant_indices) == 0:
        ranked_indices = get_ranked_pool(
            similarity_scores,
            RELEVANCE_TOP_K,
        )

        return [
            int(index)
            for index in ranked_indices
        ]

    ranked_relevant = relevant_indices[
        np.argsort(
            similarity_scores[
                relevant_indices
            ]
        )[::-1]
    ]

    return [
        int(index)
        for index in ranked_relevant[
            :RELEVANCE_TOP_K
        ]
    ]


def calculate_precision_at_k(
    recommended_indices,
    relevant_indices,
    k=TOP_K,
):
    if k <= 0:
        return 0.0

    recommended_set = set(
        recommended_indices[:k]
    )

    relevant_set = set(
        relevant_indices
    )

    hits = len(
        recommended_set.intersection(
            relevant_set
        )
    )

    return hits / float(k)


def calculate_list_diversity(
    categories,
):
    categories = list(categories)

    if len(categories) <= 1:
        return 0.0

    unique_categories = len(
        set(categories)
    )

    return (
        unique_categories
        / float(len(categories))
    )


def evaluate_recommenders(
    candidate_data,
    job_data,
    candidate_matrix,
    job_matrix,
):
    print_header(
        "OFFLINE EVALUATION: BASELINE VS PERSONALIZED"
    )

    evaluation_candidates = min(
        EVALUATION_CANDIDATES,
        len(candidate_data),
    )

    baseline_precision_values = []
    personalized_precision_values = []

    baseline_diversity_values = []
    personalized_diversity_values = []

    baseline_unique_jobs = set()
    personalized_unique_jobs = set()

    for candidate_index in range(
        evaluation_candidates
    ):
        baseline_scores = (
            calculate_job_scores(
                candidate_index,
                candidate_data,
                job_data,
                candidate_matrix,
                job_matrix,
                use_personalization=False,
            )
        )

        personalized_scores = (
            calculate_job_scores(
                candidate_index,
                candidate_data,
                job_data,
                candidate_matrix,
                job_matrix,
                use_personalization=True,
            )
        )

        relevant_indices = build_relevance_set(
            candidate_index,
            candidate_data,
            job_data,
            candidate_matrix,
            job_matrix,
        )

        baseline_indices = get_ranked_pool(
            baseline_scores,
            TOP_K,
        ).tolist()

        personalized_pool = get_ranked_pool(
            personalized_scores,
            RETRIEVAL_POOL_SIZE,
        )

        personalized_indices = (
            controlled_diversification(
                personalized_pool,
                job_data[
                    "category_normalized"
                ],
                personalized_scores,
                TOP_K,
            )
        )

        baseline_precision_values.append(
            calculate_precision_at_k(
                baseline_indices,
                relevant_indices,
                TOP_K,
            )
        )

        personalized_precision_values.append(
            calculate_precision_at_k(
                personalized_indices,
                relevant_indices,
                TOP_K,
            )
        )

        baseline_categories = (
            job_data
            .iloc[baseline_indices]
            ["category_normalized"]
            .tolist()
        )

        personalized_categories = (
            job_data
            .iloc[
                personalized_indices
            ]
            ["category_normalized"]
            .tolist()
        )

        baseline_diversity_values.append(
            calculate_list_diversity(
                baseline_categories
            )
        )

        personalized_diversity_values.append(
            calculate_list_diversity(
                personalized_categories
            )
        )

        baseline_unique_jobs.update(
            baseline_indices
        )

        personalized_unique_jobs.update(
            personalized_indices
        )

    baseline_coverage = (
        len(baseline_unique_jobs)
        / float(len(job_data))
    )

    personalized_coverage = (
        len(personalized_unique_jobs)
        / float(len(job_data))
    )

    results = {
        "evaluation_candidates": int(
            evaluation_candidates
        ),
        "baseline": {
            "precision_at_10": float(
                np.mean(
                    baseline_precision_values
                )
            ),
            "coverage": float(
                baseline_coverage
            ),
            "diversity": float(
                np.mean(
                    baseline_diversity_values
                )
            ),
        },
        "personalized": {
            "precision_at_10": float(
                np.mean(
                    personalized_precision_values
                )
            ),
            "coverage": float(
                personalized_coverage
            ),
            "diversity": float(
                np.mean(
                    personalized_diversity_values
                )
            ),
        },
    }

    results["improvement"] = {
        "precision_at_10": float(
            results["personalized"][
                "precision_at_10"
            ]
            - results["baseline"][
                "precision_at_10"
            ]
        ),
        "coverage": float(
            results["personalized"][
                "coverage"
            ]
            - results["baseline"][
                "coverage"
            ]
        ),
        "diversity": float(
            results["personalized"][
                "diversity"
            ]
            - results["baseline"][
                "diversity"
            ]
        ),
    }

    return results


def generate_candidate_recommendations(
    candidate_data,
    job_data,
    candidate_matrix,
    job_matrix,
    feature_names,
):
    print_header(
        "GENERATING CANDIDATE -> JOB RECOMMENDATIONS"
    )

    all_recommendations = []

    generation_candidates = min(
        500,
        len(candidate_data),
    )

    for candidate_index in range(
        generation_candidates
    ):
        recommendations = (
            recommend_jobs_for_candidate(
                candidate_index,
                candidate_data,
                job_data,
                candidate_matrix,
                job_matrix,
                feature_names,
            )
        )

        all_recommendations.extend(
            recommendations
        )

        processed = candidate_index + 1

        if (
            processed % 100 == 0
            or processed
            == generation_candidates
        ):
            print(
                f"Candidates processed: "
                f"{processed}/{generation_candidates}"
            )

    output = pd.DataFrame(
        all_recommendations
    )

    output.to_csv(
        "outputs/candidate_recommendations.csv",
        index=False,
    )

    print(
        "Candidate recommendation rows:",
        len(output),
    )

    return output


def generate_company_recommendations(
    candidate_data,
    job_data,
    candidate_matrix,
    job_matrix,
    feature_names,
):
    print_header(
        "GENERATING COMPANY/JOB -> CANDIDATE RECOMMENDATIONS"
    )

    all_recommendations = []

    generation_jobs = min(
        300,
        len(job_data),
    )

    for job_index in range(
        generation_jobs
    ):
        recommendations = (
            recommend_candidates_for_job(
                job_index,
                candidate_data,
                job_data,
                candidate_matrix,
                job_matrix,
                feature_names,
            )
        )

        all_recommendations.extend(
            recommendations
        )

        processed = job_index + 1

        if (
            processed % 50 == 0
            or processed == generation_jobs
        ):
            print(
                f"Jobs processed: "
                f"{processed}/{generation_jobs}"
            )

    output = pd.DataFrame(
        all_recommendations
    )

    output.to_csv(
        "outputs/company_recommendations.csv",
        index=False,
    )

    print(
        "Company recommendation rows:",
        len(output),
    )

    return output


def benchmark_latency(
    candidate_data,
    job_data,
    candidate_matrix,
    job_matrix,
    feature_names,
):
    print_header(
        "RECOMMENDATION SERVING LATENCY TEST"
    )

    latencies = []

    request_count = min(
        100,
        len(candidate_data),
    )

    for candidate_index in range(
        request_count
    ):
        start_time = time.perf_counter()

        recommend_jobs_for_candidate(
            candidate_index,
            candidate_data,
            job_data,
            candidate_matrix,
            job_matrix,
            feature_names,
            with_explanations=False,
        )

        latency_ms = (
            time.perf_counter()
            - start_time
        ) * 1000

        latencies.append(latency_ms)

    p95_latency = float(
        np.percentile(
            latencies,
            95,
        )
    )

    return {
        "requests": int(
            request_count
        ),
        "mean_latency_ms": float(
            np.mean(latencies)
        ),
        "p50_latency_ms": float(
            np.percentile(
                latencies,
                50,
            )
        ),
        "p95_latency_ms": p95_latency,
        "max_latency_ms": float(
            np.max(latencies)
        ),
        "latency_slo_ms": LATENCY_SLO_MS,
        "status": (
            "PASS"
            if p95_latency
            <= LATENCY_SLO_MS
            else "FAIL"
        ),
    }


def fallback_recommendation(
    candidate_index,
    candidate_data,
    job_data,
    top_k=TOP_K,
):
    candidate_category = (
        candidate_data
        .iloc[candidate_index]
        ["category_normalized"]
    )

    category_matches = job_data[
        job_data["category_normalized"]
        == candidate_category
    ]

    if len(category_matches) < top_k:
        remaining_jobs = job_data[
            ~job_data.index.isin(
                category_matches.index
            )
        ]

        category_matches = pd.concat(
            [
                category_matches,
                remaining_jobs,
            ],
            ignore_index=False,
        )

    selected_jobs = category_matches.head(
        top_k
    )

    recommendations = []

    for rank, (_, job) in enumerate(
        selected_jobs.iterrows(),
        start=1,
    ):
        recommendations.append(
            {
                "rank": rank,
                "candidate_id": candidate_data
                .iloc[candidate_index]
                ["candidate_id"],
                "job_id": job["job_id"],
                "job_title": job[
                    "job_title"
                ],
                "score": None,
                "reason": (
                    "Fallback recommendation based on "
                    "career category because the primary "
                    "recommendation model is unavailable."
                ),
            }
        )

    return recommendations


def test_failure_fallback(
    candidate_data,
    job_data,
):
    print_header(
        "FAILURE TEST: PRIMARY MODEL UNAVAILABLE"
    )

    try:
        raise RuntimeError(
            "Simulated primary recommendation model failure"
        )

    except Exception as error:
        recommendations = (
            fallback_recommendation(
                0,
                candidate_data,
                job_data,
            )
        )

        return {
            "primary_model_status": "UNAVAILABLE",
            "serving_status": "DEGRADED",
            "recommendation_source": "FALLBACK",
            "fallback_reason": str(error),
            "fallback_recommendations_returned": len(
                recommendations
            ),
            "status": (
                "PASS"
                if len(recommendations)
                == TOP_K
                else "FAIL"
            ),
        }


def save_model_artifacts(
    vectorizer,
    candidate_data,
    job_data,
):
    vectorizer_path = (
        "models/vectorizer/"
        "task12_tfidf_vectorizer.pkl"
    )

    joblib.dump(
        vectorizer,
        vectorizer_path,
    )

    metadata = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "model_type": (
            "two_sided_hybrid_content_recommendation"
        ),
        "candidate_count": int(
            len(candidate_data)
        ),
        "job_count": int(
            len(job_data)
        ),
        "top_k": TOP_K,
        "latency_slo_ms": LATENCY_SLO_MS,
        "created_at": datetime.now().isoformat(),
    }

    with open(
        "models/registry/model_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    return metadata


def create_worked_examples(
    candidate_recommendations,
    company_recommendations,
):
    candidate_example = {}

    company_example = {}

    if not candidate_recommendations.empty:
        candidate_example = (
            candidate_recommendations
            .iloc[0]
            .to_dict()
        )

    if not company_recommendations.empty:
        company_example = (
            company_recommendations
            .iloc[0]
            .to_dict()
        )

    examples = {
        "candidate_to_job_example": (
            candidate_example
        ),
        "company_to_candidate_example": (
            company_example
        ),
    }

    with open(
        "outputs/recommendation_examples.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            examples,
            file,
            indent=4,
            default=str,
        )

    return examples


def save_reports(
    evaluation_results,
    latency_results,
    fallback_results,
    metadata,
):
    with open(
        "outputs/evaluation_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            evaluation_results,
            file,
            indent=4,
        )

    evaluation_dataframe = pd.DataFrame(
        [
            {
                "model": "baseline",
                **evaluation_results[
                    "baseline"
                ],
            },
            {
                "model": "personalized",
                **evaluation_results[
                    "personalized"
                ],
            },
        ]
    )

    evaluation_dataframe.to_csv(
        "reports/recommendation_evaluation.csv",
        index=False,
    )

    with open(
        "reports/latency_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            latency_results,
            file,
            indent=4,
        )

    with open(
        "monitoring/latency_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            latency_results,
            file,
            indent=4,
        )

    with open(
        "monitoring/failure_events.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            fallback_results,
            file,
            indent=4,
        )

    experiment_log = {
        "task": (
            "Task 12 Personalization & "
            "Recommendation Engine"
        ),
        "timestamp": datetime.now().isoformat(),
        "model": metadata,
        "evaluation": evaluation_results,
        "latency": latency_results,
        "failure_test": fallback_results,
        "random_state": RANDOM_STATE,
    }

    with open(
        "reports/experiment_log.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            experiment_log,
            file,
            indent=4,
        )


def main():
    print_header(PROJECT_NAME)

    print(
        "PERSONALIZATION & RECOMMENDATION ENGINE"
    )

    print(
        "Phase 3 | Sprint C - Intelligence Layer"
    )

    ensure_directories()

    resume_path = "data/Resume.csv"
    jobs_path = "data/jobs.csv"

    print_header("LOADING REAL DATA")

    resume_df = pd.read_csv(
        resume_path,
        low_memory=False,
    )

    job_df = pd.read_csv(
        jobs_path,
        low_memory=False,
    )

    print(
        "Resume dataset shape:",
        resume_df.shape,
    )

    print(
        "Job dataset shape   :",
        job_df.shape,
    )

    print_header(
        "PREPARING CANDIDATE DATA"
    )

    candidate_data = prepare_candidate_data(
        resume_df
    )

    print(
        "Candidates prepared:",
        len(candidate_data),
    )

    print_header(
        "PREPARING JOB DATA"
    )

    job_data = prepare_job_data(
        job_df
    )

    print(
        "Jobs prepared:",
        len(job_data),
    )

    (
        vectorizer,
        candidate_matrix,
        job_matrix,
        feature_names,
    ) = build_vectorizer(
        candidate_data,
        job_data,
    )

    print_header(
        "SAVING MODEL ARTIFACTS"
    )

    metadata = save_model_artifacts(
        vectorizer,
        candidate_data,
        job_data,
    )

    print(
        "Model:",
        metadata["model_name"],
    )

    print(
        "Version:",
        metadata["model_version"],
    )

    candidate_recommendations = (
        generate_candidate_recommendations(
            candidate_data,
            job_data,
            candidate_matrix,
            job_matrix,
            feature_names,
        )
    )

    company_recommendations = (
        generate_company_recommendations(
            candidate_data,
            job_data,
            candidate_matrix,
            job_matrix,
            feature_names,
        )
    )

    evaluation_results = (
        evaluate_recommenders(
            candidate_data,
            job_data,
            candidate_matrix,
            job_matrix,
        )
    )

    latency_results = benchmark_latency(
        candidate_data,
        job_data,
        candidate_matrix,
        job_matrix,
        feature_names,
    )

    fallback_results = test_failure_fallback(
        candidate_data,
        job_data,
    )

    examples = create_worked_examples(
        candidate_recommendations,
        company_recommendations,
    )

    save_reports(
        evaluation_results,
        latency_results,
        fallback_results,
        metadata,
    )

    print_header(
        "TASK 12 FINAL RESULTS"
    )

    print()
    print("OFFLINE EVALUATION")

    for model_name in [
        "baseline",
        "personalized",
    ]:
        metrics = evaluation_results[
            model_name
        ]

        print()
        print(model_name.upper())

        print(
            "Precision@10:",
            f"{metrics['precision_at_10']:.4f}",
        )

        print(
            "Coverage:",
            f"{metrics['coverage']:.4f}",
        )

        print(
            "Diversity:",
            f"{metrics['diversity']:.4f}",
        )

    print()
    print("IMPROVEMENT")

    for metric, value in (
        evaluation_results[
            "improvement"
        ].items()
    ):
        print(
            f"{metric}: {value:.4f}"
        )

    print()
    print("SERVING LATENCY")

    print(
        "Mean latency:",
        f"{latency_results['mean_latency_ms']:.4f} ms",
    )

    print(
        "P50 latency:",
        f"{latency_results['p50_latency_ms']:.4f} ms",
    )

    print(
        "P95 latency:",
        f"{latency_results['p95_latency_ms']:.4f} ms",
    )

    print(
        "Latency SLO:",
        f"{LATENCY_SLO_MS:.2f} ms",
    )

    print(
        "Latency status:",
        latency_results["status"],
    )

    print()
    print("FAILURE TEST")

    for key, value in fallback_results.items():
        print(
            f"{key}: {value}"
        )

    print()
    print("WORKED EXAMPLES")

    print(
        "Candidate -> Job example:",
        examples[
            "candidate_to_job_example"
        ],
    )

    print(
        "Company -> Candidate example:",
        examples[
            "company_to_candidate_example"
        ],
    )

    print_header(
        "TASK 12 EXECUTION COMPLETE"
    )

    print(
        "Generated artifacts:"
    )

    print(
        "outputs/candidate_recommendations.csv"
    )

    print(
        "outputs/company_recommendations.csv"
    )

    print(
        "outputs/recommendation_examples.json"
    )

    print(
        "outputs/evaluation_results.json"
    )

    print(
        "reports/recommendation_evaluation.csv"
    )

    print(
        "reports/latency_report.json"
    )

    print(
        "reports/experiment_log.json"
    )

    print(
        "models/registry/model_metadata.json"
    )

    print(
        "monitoring/failure_events.json"
    )

    print()
    print(
        "TASK 12 STATUS: COMPLETE"
    )


if __name__ == "__main__":
    main()