# PlaceMux Task 12 - Personalization & Recommendation Engine

## Overview

This project implements a two-sided AI/ML personalization and recommendation engine for the PlaceMux platform.

The system supports:

- Candidate to Job recommendations
- Company/Job to Candidate recommendations
- Explainable recommendation reasons
- Offline evaluation against a baseline
- Precision@10 measurement
- Coverage measurement
- Diversity measurement
- Recommendation serving latency evaluation
- Safe fallback behavior when the primary model is unavailable
- Model versioning and reproducibility evidence

The implementation uses real PlaceMux candidate and job datasets.

## Task Objective

The objective of Task 12 is to build a recommendation engine that is:

- Relevant
- Diverse
- Explainable
- Measurable against a baseline
- Fast enough to meet the serving latency SLO
- Safe when the primary recommendation model is unavailable

## Project Structure

```text
placmux adv task 12/
│
├── data/
│   ├── Resume.csv
│   └── jobs.csv
│
├── models/
│   └── registry/
│       └── model_metadata.json
│
├── monitoring/
│   └── failure_events.json
│
├── outputs/
│   ├── candidate_recommendations.csv
│   ├── company_recommendations.csv
│   ├── evaluation_results.json
│   └── recommendation_examples.json
│
├── reports/
│   ├── experiment_log.json
│   ├── latency_report.json
│   └── recommendation_evaluation.csv
│
├── src/
│   ├── task12_personalization_engine.py
│   └── verify_task12.py
│
├── README.md
└── .gitignore