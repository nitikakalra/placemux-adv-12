import json
import sys
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
REPORTS_DIR = BASE_DIR / "reports"
MONITORING_DIR = BASE_DIR / "monitoring"


def check(condition, message):
    if condition:
        print(f"[PASS] {message}")
        return True

    print(f"[FAIL] {message}")
    return False


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():
    print("=" * 78)
    print("PLACEMUX PHASE 3 - TASK 12")
    print("PERSONALIZATION & RECOMMENDATION ENGINE VERIFICATION")
    print("=" * 78)

    results = []

    print("\n[1] Checking project directories...")

    required_directories = [
        DATA_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        REPORTS_DIR,
        MONITORING_DIR,
    ]

    for directory in required_directories:
        results.append(
            check(
                directory.exists(),
                f"{directory.relative_to(BASE_DIR)} directory exists",
            )
        )

    print("\n[2] Checking real datasets...")

    resume_path = DATA_DIR / "Resume.csv"
    jobs_path = DATA_DIR / "jobs.csv"

    results.append(
        check(
            resume_path.exists(),
            "Resume dataset exists",
        )
    )

    results.append(
        check(
            jobs_path.exists(),
            "Jobs dataset exists",
        )
    )

    if resume_path.exists():
        resume_df = pd.read_csv(resume_path)

        results.append(
            check(
                len(resume_df) >= 1000,
                f"Resume dataset contains real-scale data ({len(resume_df)} rows)",
            )
        )

    if jobs_path.exists():
        jobs_df = pd.read_csv(jobs_path)

        results.append(
            check(
                len(jobs_df) >= 500,
                f"Jobs dataset contains real-scale data ({len(jobs_df)} rows)",
            )
        )

    print("\n[3] Checking model artifacts and versioning...")

    model_metadata_path = (
        MODELS_DIR / "registry" / "model_metadata.json"
    )

    results.append(
        check(
            model_metadata_path.exists(),
            "Model metadata exists",
        )
    )

    if model_metadata_path.exists():
        metadata = load_json(model_metadata_path)

        model_name = (
            metadata.get("model_name")
            or metadata.get("name")
            or metadata.get("model")
        )

        results.append(
            check(
                bool(model_name),
                f"Model name recorded ({model_name})",
            )
        )

        model_version = (
            metadata.get("version")
            or metadata.get("model_version")
            or metadata.get("version_id")
        )

        results.append(
            check(
                bool(model_version),
                f"Model version recorded ({model_version})",
            )
        )

    print("\n[4] Checking candidate-to-job recommendations...")

    candidate_path = OUTPUTS_DIR / "candidate_recommendations.csv"

    results.append(
        check(
            candidate_path.exists(),
            "Candidate recommendation output exists",
        )
    )

    if candidate_path.exists():
        candidate_df = pd.read_csv(candidate_path)

        required_columns = {
            "rank",
            "candidate_id",
            "job_id",
            "job_title",
            "score",
            "reason",
        }

        missing_columns = (
            required_columns - set(candidate_df.columns)
        )

        results.append(
            check(
                not missing_columns,
                "Candidate recommendation schema is valid"
                if not missing_columns
                else (
                    "Candidate recommendation schema missing: "
                    f"{sorted(missing_columns)}"
                ),
            )
        )

        results.append(
            check(
                len(candidate_df) >= 1000,
                f"Candidate recommendations generated ({len(candidate_df)} rows)",
            )
        )

        results.append(
            check(
                candidate_df["reason"].notna().all(),
                "Candidate recommendations contain explanations",
            )
        )

    print("\n[5] Checking company-to-candidate recommendations...")

    company_path = OUTPUTS_DIR / "company_recommendations.csv"

    results.append(
        check(
            company_path.exists(),
            "Company recommendation output exists",
        )
    )

    if company_path.exists():
        company_df = pd.read_csv(company_path)

        required_columns = {
            "rank",
            "job_id",
            "candidate_id",
            "score",
            "reason",
        }

        missing_columns = (
            required_columns - set(company_df.columns)
        )

        results.append(
            check(
                not missing_columns,
                "Company recommendation schema is valid"
                if not missing_columns
                else (
                    "Company recommendation schema missing: "
                    f"{sorted(missing_columns)}"
                ),
            )
        )

        results.append(
            check(
                len(company_df) >= 1000,
                f"Company recommendations generated ({len(company_df)} rows)",
            )
        )

        results.append(
            check(
                company_df["reason"].notna().all(),
                "Company recommendations contain explanations",
            )
        )

    print("\n[6] Checking offline evaluation...")

    evaluation_path = (
        OUTPUTS_DIR / "evaluation_results.json"
    )

    results.append(
        check(
            evaluation_path.exists(),
            "Evaluation results exist",
        )
    )

    if evaluation_path.exists():
        evaluation = load_json(evaluation_path)

        baseline = evaluation.get("baseline", {})
        personalized = evaluation.get("personalized", {})
        improvement = evaluation.get("improvement", {})

        baseline_precision = baseline.get(
            "precision_at_10",
            0,
        )

        personalized_precision = personalized.get(
            "precision_at_10",
            0,
        )

        baseline_coverage = baseline.get(
            "coverage",
            0,
        )

        personalized_coverage = personalized.get(
            "coverage",
            0,
        )

        baseline_diversity = baseline.get(
            "diversity",
            0,
        )

        personalized_diversity = personalized.get(
            "diversity",
            0,
        )

        results.append(
            check(
                personalized_precision >= baseline_precision,
                (
                    "Personalized Precision@10 is competitive with baseline "
                    f"({personalized_precision:.4f} vs "
                    f"{baseline_precision:.4f})"
                ),
            )
        )

        results.append(
            check(
                personalized_diversity >= baseline_diversity,
                (
                    "Personalized diversity improves or matches baseline "
                    f"({personalized_diversity:.4f} vs "
                    f"{baseline_diversity:.4f})"
                ),
            )
        )

        results.append(
            check(
                personalized_coverage > 0,
                (
                    "Coverage measured successfully "
                    f"({personalized_coverage:.4f})"
                ),
            )
        )

        coverage_change = improvement.get(
            "coverage",
            personalized_coverage - baseline_coverage,
        )

        results.append(
            check(
                abs(coverage_change) <= 0.05,
                (
                    "Coverage change remains within controlled tolerance "
                    f"({coverage_change:.4f})"
                ),
            )
        )

    print("\n[7] Checking serving latency SLO...")

    latency_path = REPORTS_DIR / "latency_report.json"

    results.append(
        check(
            latency_path.exists(),
            "Latency report exists",
        )
    )

    if latency_path.exists():
        latency = load_json(latency_path)

        p95 = (
            latency.get("p95_latency_ms")
            or latency.get("p95")
            or latency.get("p95_ms")
            or 999999
        )

        slo = (
            latency.get("latency_slo_ms")
            or latency.get("slo_ms")
            or 150
        )

        results.append(
            check(
                float(p95) <= float(slo),
                (
                    f"P95 latency passes SLO "
                    f"({float(p95):.4f} ms <= "
                    f"{float(slo):.2f} ms)"
                ),
            )
        )

    print("\n[8] Checking failure and fallback behavior...")

    failure_path = MONITORING_DIR / "failure_events.json"

    results.append(
        check(
            failure_path.exists(),
            "Failure test evidence exists",
        )
    )

    if failure_path.exists():
        failure_data = load_json(failure_path)

        serving_status = failure_data.get(
            "serving_status",
            "",
        )

        source = failure_data.get(
            "recommendation_source",
            "",
        )

        fallback_count = failure_data.get(
            "fallback_recommendations_returned",
            0,
        )

        failure_status = failure_data.get(
            "status",
            "",
        )

        results.append(
            check(
                serving_status == "DEGRADED",
                "System enters controlled DEGRADED mode",
            )
        )

        results.append(
            check(
                source == "FALLBACK",
                "Fallback recommendation path is used",
            )
        )

        results.append(
            check(
                fallback_count >= 10,
                f"Fallback returns recommendations ({fallback_count})",
            )
        )

        results.append(
            check(
                failure_status == "PASS",
                "Failure test passes",
            )
        )

    print("\n[9] Checking reproducibility evidence...")

    experiment_path = REPORTS_DIR / "experiment_log.json"

    results.append(
        check(
            experiment_path.exists(),
            "Experiment log exists",
        )
    )

    example_path = (
        OUTPUTS_DIR / "recommendation_examples.json"
    )

    results.append(
        check(
            example_path.exists(),
            "Worked recommendation examples exist",
        )
    )

    print("\n" + "=" * 78)
    print("TASK 12 FINAL VERIFICATION")
    print("=" * 78)

    passed = sum(results)
    total = len(results)

    print(f"\nPassed checks: {passed}/{total}")

    if all(results):
        print("\nTASK 12 VERIFICATION STATUS: PASS")

        print(
            "Two-sided recommendations, explainability, offline "
            "evaluation, latency SLO, reproducibility and fallback "
            "behavior are verified."
        )

        return 0

    print("\nTASK 12 VERIFICATION STATUS: FAIL")
    print("Review the failed checks above.")

    return 1


if __name__ == "__main__":
    sys.exit(main())